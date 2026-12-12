//! HTTP download of one large file: streamed to `<dest>.part`, renamed once
//! complete, so an interruption never leaves a truncated checkpoint that
//! looks whole. No token, no authentication header: the catalogue only names
//! public repositories, which also keeps an expired Hugging Face token from
//! failing a public download the way `huggingface_hub` does. HTTPS only,
//! with the TLS the configuration's `tls` says (see [`crate::tls`]).

use crate::progress::{Event, Progress};
use crate::tls::Tls;
use crate::{Error, Result};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

const BLOCK: usize = 1 << 20;

/// Fetch `url` into `dest`, reporting bytes as they land.
pub fn fetch(url: &str, dest: &Path, tls: &Tls, progress: Progress) -> Result<()> {
    let agent = tls.agent(std::time::Duration::from_secs(60 * 60 * 6))?;
    fetch_with(&agent, url, dest, progress)
}

/// [`fetch`] through `agent`.
pub(crate) fn fetch_with(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    progress: Progress,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
    }
    let part = dest.with_extension(match dest.extension().and_then(|e| e.to_str()) {
        Some(ext) => format!("{ext}.part"),
        None => "part".to_string(),
    });
    let result = stream(agent, url, dest, &part, progress);
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

/// Redirects followed before giving up, as ureq 2 did.
const MAX_REDIRECTS: usize = 10;

/// GET `url`: the response that carries the file, checked to be sent as
/// is. The redirects are followed here, not by the agent: each Location is
/// resolved against the URL that sent it with [`url::Url::join`], as ureq
/// 2 did, so a query-only one (`?download=1`) keeps the file name. Every
/// hop goes through the agent, so HTTPS only.
pub(crate) fn open(agent: &ureq::Agent, url: &str) -> Result<ureq::http::Response<ureq::Body>> {
    let failed = |detail: String| Error::Download {
        url: url.to_string(),
        detail,
    };
    // Through a URL parser first, as the old client did: a space in a
    // catalogue's file name becomes `%20`, existing escapes and the query
    // stay as they are.
    let mut current = url::Url::parse(url).map_err(|e| failed(e.to_string()))?;
    for _ in 0..=MAX_REDIRECTS {
        let response = agent.get(current.as_str()).call().map_err(|e| {
            failed(match e {
                ureq::Error::StatusCode(code) => format!("HTTP {code}"),
                e => e.to_string(),
            })
        })?;
        let status = response.status().as_u16();
        if !(300..400).contains(&status) {
            // A whole file, not an error body, an empty 204 or a 206 piece:
            // the agent only turns 4xx and 5xx into errors.
            if status != 200 {
                return Err(failed(format!("HTTP {status}")));
            }
            check_encoding(&response).map_err(failed)?;
            return Ok(response);
        }
        // Any 3xx with somewhere to go is followed, 300 Multiple Choices
        // included (its Location is the server's pick), as ureq 2 did; one
        // without (a 304, a bare 300) is not the file and is refused rather
        // than written.
        let location = response
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .filter(|_| status != 304)
            .ok_or_else(|| failed(format!("HTTP {status} without a Location")))?;
        current = current
            .join(location)
            .map_err(|e| failed(format!("redirect to `{location}`: {e}")))?;
    }
    Err(failed(format!("more than {MAX_REDIRECTS} redirects")))
}

/// The agent asks for `identity` and decodes nothing, so an encoded body
/// would land on disk still encoded, with a Content-Length that matches,
/// and look whole: refuse any coding but identity, in every
/// Content-Encoding field and every item of each.
fn check_encoding(response: &ureq::http::Response<ureq::Body>) -> std::result::Result<(), String> {
    for field in response.headers().get_all("content-encoding") {
        let field = field.to_str().unwrap_or("?");
        if field
            .split(',')
            .map(str::trim)
            .any(|coding| !coding.is_empty() && !coding.eq_ignore_ascii_case("identity"))
        {
            return Err(format!("unsupported Content-Encoding `{field}`"));
        }
    }
    Ok(())
}

fn stream(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    part: &Path,
    progress: Progress,
) -> Result<()> {
    let response = open(agent, url)?;
    let total = response.body().content_length();
    let what = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("download")
        .to_string();
    let mut reader = response.into_body().into_reader();
    let mut out = File::create(part).map_err(|e| Error::io(part, e))?;
    let mut buffer = vec![0u8; BLOCK];
    let mut done = 0u64;
    progress(Event::bytes(what.clone(), done, total));
    loop {
        let read = reader.read(&mut buffer).map_err(|e| Error::Download {
            url: url.to_string(),
            detail: e.to_string(),
        })?;
        if read == 0 {
            break;
        }
        out.write_all(&buffer[..read])
            .map_err(|e| Error::io(part, e))?;
        done += read as u64;
        progress(Event::bytes(what.clone(), done, total));
    }
    out.flush().map_err(|e| Error::io(part, e))?;
    drop(out);
    if let Some(total) = total
        && total != done
    {
        return Err(Error::Download {
            url: url.to_string(),
            detail: format!("{done} bytes received, {total} announced"),
        });
    }
    fs::rename(part, dest).map_err(|e| Error::io(dest, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::time::Duration;

    /// A plain HTTP server on loopback that answers one request with
    /// `head` and `body`, and hands back the request's lines, the request
    /// line first.
    fn http_once(head: String, body: Vec<u8>) -> (u16, std::thread::JoinHandle<Vec<String>>) {
        let (port, handle) = http_serve(vec![(head, body)]);
        (
            port,
            std::thread::spawn(move || handle.join().unwrap().remove(0)),
        )
    }

    /// The same for one request per answer, in turn, each on a connection
    /// of its own (`Connection: close` is added to each head); the request
    /// lines it got, in order.
    fn http_serve(
        answers: Vec<(String, Vec<u8>)>,
    ) -> (u16, std::thread::JoinHandle<Vec<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for (head, body) in answers {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut lines = Vec::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    lines.push(line.trim_end().to_string());
                }
                let head = head.replacen("\r\n", "\r\nConnection: close\r\n", 1);
                socket.write_all(head.as_bytes()).unwrap();
                socket.write_all(&body).unwrap();
                requests.push(lines);
            }
            requests
        });
        (port, handle)
    }

    /// The download agent, allowed plain HTTP for the loopback server.
    fn agent() -> ureq::Agent {
        ureq::Agent::new_with_config(
            Tls::default()
                .agent_config(Duration::from_secs(10), ureq::tls::RootCerts::WebPki)
                .unwrap()
                .https_only(false)
                .build(),
        )
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("omnifrog-download-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    const YAML: &[u8] = b"audio:\n  chunk_size: 485100\n  num_channels: 2\n";

    #[test]
    fn identity_is_asked_for_and_lands_as_sent() {
        let (port, server) = http_once(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Encoding: identity\r\nContent-Length: {}\r\n\r\n",
                YAML.len()
            ),
            YAML.to_vec(),
        );
        let dir = scratch("identity");
        let dest = dir.join("config.yaml");
        fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/config.yaml"),
            &dest,
            &|_| {},
        )
        .unwrap();
        let request = server.join().unwrap();
        assert!(
            request
                .iter()
                .any(|l| l.eq_ignore_ascii_case("accept-encoding: identity")),
            "{request:#?}"
        );
        assert_eq!(fs::read(&dest).unwrap(), YAML);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_encoded_body_is_refused_whatever_its_fields_say() {
        for fields in [
            "Content-Encoding: gzip\r\n",
            "Content-Encoding: br\r\n",
            // Origin and intermediary each adding gzip, in separate fields.
            "Content-Encoding: gzip\r\nContent-Encoding: gzip\r\n",
            "Content-Encoding: identity\r\nContent-Encoding: gzip\r\n",
            "Content-Encoding: identity, gzip\r\n",
        ] {
            let (port, server) = http_once(
                format!(
                    "HTTP/1.1 200 OK\r\n{fields}Content-Length: {}\r\n\r\n",
                    YAML.len()
                ),
                YAML.to_vec(),
            );
            let dir = scratch("encoded");
            let dest = dir.join("config.yaml");
            let err = fetch_with(
                &agent(),
                &format!("http://127.0.0.1:{port}/config.yaml"),
                &dest,
                &|_| {},
            )
            .unwrap_err();
            server.join().unwrap();
            assert!(
                err.to_string().contains("Content-Encoding"),
                "{fields}: {err}"
            );
            assert!(!dest.exists(), "{fields}");
            assert!(!dir.join("config.yaml.part").exists(), "{fields}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_space_in_a_catalogue_url_is_escaped_and_escapes_are_kept() {
        let (port, server) = http_once(
            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", YAML.len()),
            YAML.to_vec(),
        );
        let dir = scratch("space");
        let dest = dir.join("config.yaml");
        fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/my model/v1%2B2.yaml?download=1"),
            &dest,
            &|_| {},
        )
        .unwrap();
        assert_eq!(
            server.join().unwrap()[0],
            "GET /my%20model/v1%2B2.yaml?download=1 HTTP/1.1"
        );
        assert_eq!(fs::read(&dest).unwrap(), YAML);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_real_fetch_refuses_plain_http() {
        let dir = scratch("plain");
        let err = fetch(
            "http://127.0.0.1:9/model.ckpt",
            &dir.join("model.ckpt"),
            &Tls::default(),
            &|_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("https only"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_query_only_redirect_keeps_the_file_name() {
        let (port, server) = http_serve(vec![
            (
                "HTTP/1.1 302 Found\r\nLocation: ?download=1\r\nContent-Length: 0\r\n\r\n".into(),
                Vec::new(),
            ),
            (
                "HTTP/1.1 301 Moved\r\nLocation: /cdn/file.yaml?sig=a%2Bb\r\nContent-Length: 0\r\n\r\n"
                    .into(),
                Vec::new(),
            ),
            (
                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", YAML.len()),
                YAML.to_vec(),
            ),
        ]);
        let dir = scratch("redirect");
        let dest = dir.join("file.yaml");
        fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/models/file.yaml"),
            &dest,
            &|_| {},
        )
        .unwrap();
        let firsts: Vec<String> = server
            .join()
            .unwrap()
            .into_iter()
            .map(|lines| lines[0].clone())
            .collect();
        assert_eq!(
            firsts,
            [
                "GET /models/file.yaml HTTP/1.1",
                "GET /models/file.yaml?download=1 HTTP/1.1",
                "GET /cdn/file.yaml?sig=a%2Bb HTTP/1.1",
            ]
        );
        assert_eq!(fs::read(&dest).unwrap(), YAML);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_redirect_loop_gives_up() {
        let answers = (0..=MAX_REDIRECTS)
            .map(|_| {
                (
                    "HTTP/1.1 302 Found\r\nLocation: /again\r\nContent-Length: 0\r\n\r\n".into(),
                    Vec::new(),
                )
            })
            .collect();
        let (port, server) = http_serve(answers);
        let dir = scratch("loop");
        let dest = dir.join("file.yaml");
        let err = fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/again"),
            &dest,
            &|_| {},
        )
        .unwrap_err();
        server.join().unwrap();
        assert!(err.to_string().contains("redirects"), "{err}");
        assert!(!dest.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiple_choices_follow_the_server_s_pick_and_a_bare_3xx_is_refused() {
        let (port, server) = http_serve(vec![
            (
                "HTTP/1.1 300 Multiple Choices\r\nLocation: /file.yaml\r\nContent-Length: 7\r\n\r\n"
                    .into(),
                b"choices".to_vec(),
            ),
            (
                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", YAML.len()),
                YAML.to_vec(),
            ),
        ]);
        let dir = scratch("choices");
        let dest = dir.join("file.yaml");
        fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/menu"),
            &dest,
            &|_| {},
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), YAML);
        let _ = fs::remove_dir_all(&dir);

        for head in [
            "HTTP/1.1 300 Multiple Choices\r\nContent-Length: 7\r\n\r\n",
            "HTTP/1.1 304 Not Modified\r\nLocation: /file.yaml\r\nContent-Length: 7\r\n\r\n",
        ] {
            let (port, server) = http_once(head.to_string(), b"choices".to_vec());
            let dir = scratch("bare3xx");
            let dest = dir.join("file.yaml");
            let err = fetch_with(
                &agent(),
                &format!("http://127.0.0.1:{port}/menu"),
                &dest,
                &|_| {},
            )
            .unwrap_err();
            server.join().unwrap();
            assert!(
                err.to_string().contains("without a Location"),
                "{head}: {err}"
            );
            assert!(!dest.exists(), "{head}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn only_a_whole_200_lands() {
        for head in [
            "HTTP/1.1 600 Weird\r\nContent-Length: 7\r\n\r\n",
            "HTTP/1.1 204 No Content\r\n\r\n",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-6/10\r\nContent-Length: 7\r\n\r\n",
        ] {
            let body = if head.contains("204") {
                Vec::new()
            } else {
                b"partial".to_vec()
            };
            let (port, server) = http_once(head.to_string(), body);
            let dir = scratch("status");
            let dest = dir.join("file.yaml");
            let err = fetch_with(
                &agent(),
                &format!("http://127.0.0.1:{port}/file.yaml"),
                &dest,
                &|_| {},
            )
            .unwrap_err();
            server.join().unwrap();
            assert!(err.to_string().contains("HTTP"), "{head}: {err}");
            assert!(!dest.exists(), "{head}");
            assert!(!dir.join("file.yaml.part").exists(), "{head}");
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
