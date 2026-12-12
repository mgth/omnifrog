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
/// hop goes through the agent, so HTTPS only, within what is left of the
/// agent's overall timeout: one deadline for the whole chain.
pub(crate) fn open(agent: &ureq::Agent, url: &str) -> Result<ureq::http::Response<ureq::Body>> {
    let failed = |detail: String| Error::Download {
        url: url.to_string(),
        detail,
    };
    // Through a URL parser first, as the old client did: a space in a
    // catalogue's file name becomes `%20`, existing escapes and the query
    // stay as they are.
    let mut current = url::Url::parse(url).map_err(|e| failed(e.to_string()))?;
    let deadline = agent
        .config()
        .timeouts()
        .global
        .map(|budget| std::time::Instant::now() + budget);
    for _ in 0..=MAX_REDIRECTS {
        let mut request = agent.get(current.as_str());
        if let Some(deadline) = deadline {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(failed("timed out following the redirects".into()));
            }
            request = request.config().timeout_global(Some(left)).build();
        }
        let response = request.call().map_err(|e| {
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
            check_coding(&response).map_err(failed)?;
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

/// The body lands on disk as the reader hands it over, and must be whole:
/// - The agent asks for `identity` and decodes nothing, so an encoded body
///   would land still encoded, with a Content-Length that matches: any
///   content coding but identity is refused, in every Content-Encoding
///   field and every item of each.
/// - The reader takes off one layer of chunked framing, on HTTP/1.1 only,
///   and nothing else: a transfer coding is accepted only as exactly one
///   `chunked` across every field of an HTTP/1.1 response (not `gzip,
///   chunked`, not `chunked, chunked`, not on HTTP/1.0).
/// - A body with neither a Content-Length nor that framing ends when the
///   connection does, so one cut short would look whole: refused.
fn check_coding(response: &ureq::http::Response<ureq::Body>) -> std::result::Result<(), String> {
    let codings = |name: &str| -> Vec<String> {
        response
            .headers()
            .get_all(name)
            .iter()
            .flat_map(|field| {
                field
                    .to_str()
                    .unwrap_or("?")
                    .split(',')
                    .map(|c| c.trim().to_ascii_lowercase())
                    .collect::<Vec<_>>()
            })
            .filter(|c| !c.is_empty())
            .collect()
    };
    if let Some(coding) = codings("content-encoding")
        .iter()
        .find(|c| *c != "identity")
    {
        return Err(format!("unsupported Content-Encoding `{coding}`"));
    }
    let transfer = codings("transfer-encoding");
    if !transfer.is_empty()
        && (transfer != ["chunked"] || response.version() != ureq::http::Version::HTTP_11)
    {
        return Err(format!(
            "unsupported Transfer-Encoding `{}` on {:?}",
            transfer.join(", "),
            response.version()
        ));
    }
    if transfer.is_empty() && !response.headers().contains_key("content-length") {
        return Err(
            "neither a Content-Length nor chunked framing: a download cut short could not be \
             told from a whole one"
                .into(),
        );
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
        http_serve_after(Duration::ZERO, answers)
    }

    /// The same, each answer `delay` after its request.
    fn http_serve_after(
        delay: Duration,
        answers: Vec<(String, Vec<u8>)>,
    ) -> (u16, std::thread::JoinHandle<Vec<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::new();
            listener.set_nonblocking(true).unwrap();
            for (head, body) in answers {
                // A client that stopped early never comes back: give up
                // after a while rather than hang the suite.
                let waited = std::time::Instant::now();
                let accepted = loop {
                    match listener.accept() {
                        Ok((socket, _)) => break Some(socket),
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            if waited.elapsed() > Duration::from_secs(10) {
                                break None;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => panic!("{e}"),
                    }
                };
                let Some(mut socket) = accepted else {
                    break;
                };
                socket.set_nonblocking(false).unwrap();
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
                std::thread::sleep(delay);
                let head = head.replacen("\r\n", "\r\nConnection: close\r\n", 1);
                // A client that gave up has closed its end: nothing to tell.
                let _ = socket.write_all(head.as_bytes());
                let _ = socket.write_all(&body);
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

    /// Fetch `url` from the loopback server through `agent`: the error, if
    /// any, and whether nothing was left behind.
    fn try_fetch(agent: &ureq::Agent, port: u16, name: &str) -> (Result<Vec<u8>>, bool) {
        let dir = scratch(name);
        let dest = dir.join("file.yaml");
        let result = fetch_with(
            agent,
            &format!("http://127.0.0.1:{port}/file.yaml"),
            &dest,
            &|_| {},
        )
        .map(|()| fs::read(&dest).unwrap());
        let clean = result.is_ok() || (!dest.exists() && !dir.join("file.yaml.part").exists());
        let _ = fs::remove_dir_all(&dir);
        (result, clean)
    }

    #[test]
    fn a_transfer_coding_other_than_chunked_is_refused() {
        for (version, fields) in [
            ("1.1", "Transfer-Encoding: gzip, chunked\r\n"),
            (
                "1.1",
                "Transfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n",
            ),
            ("1.1", "Transfer-Encoding: gzip\r\n"),
            // One layer is taken off; the inner framing would land.
            ("1.1", "Transfer-Encoding: chunked, chunked\r\n"),
            (
                "1.1",
                "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n",
            ),
            // HTTP/1.0 has no chunks: the reader reads to the close.
            ("1.0", "Transfer-Encoding: chunked\r\n"),
        ] {
            let (port, server) = http_once(
                format!("HTTP/{version} 200 OK\r\n{fields}\r\n"),
                b"3\r\nabc\r\n".to_vec(),
            );
            let (result, clean) = try_fetch(&agent(), port, "transfer");
            server.join().unwrap();
            let err = result.unwrap_err();
            assert!(
                err.to_string().contains("Transfer-Encoding"),
                "{version} {fields}: {err}"
            );
            assert!(clean, "{version} {fields}");
        }
        // Chunked alone is framing the reader checks: it lands.
        let (port, server) = http_once(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".into(),
            b"7\r\npartial\r\n0\r\n\r\n".to_vec(),
        );
        let (result, _) = try_fetch(&agent(), port, "chunked");
        server.join().unwrap();
        assert_eq!(result.unwrap(), b"partial");
    }

    #[test]
    fn a_body_with_no_length_and_no_chunks_is_refused() {
        // Close-delimited: three bytes, then the connection goes.
        let (port, server) = http_once("HTTP/1.1 200 OK\r\n\r\n".into(), b"abc".to_vec());
        let (result, clean) = try_fetch(&agent(), port, "close");
        server.join().unwrap();
        let err = result.unwrap_err();
        assert!(err.to_string().contains("Content-Length"), "{err}");
        assert!(clean);
    }

    #[test]
    fn one_deadline_covers_the_whole_redirect_chain() {
        let agent = ureq::Agent::new_with_config(
            Tls::default()
                .agent_config(Duration::from_millis(1000), ureq::tls::RootCerts::WebPki)
                .unwrap()
                .https_only(false)
                .build(),
        );
        // Each hop alone fits in the budget; the two together do not.
        let (port, server) = http_serve_after(
            Duration::from_millis(600),
            vec![
                (
                    "HTTP/1.1 302 Found\r\nLocation: /file.yaml?b\r\nContent-Length: 0\r\n\r\n"
                        .into(),
                    Vec::new(),
                ),
                (
                    format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", YAML.len()),
                    YAML.to_vec(),
                ),
            ],
        );
        let (result, clean) = try_fetch(&agent, port, "deadline");
        let requests = server.join().unwrap();
        // Both hops were asked: it is the chain that ran out, not one hop.
        assert_eq!(requests.len(), 2, "{requests:?}");
        assert!(result.is_err());
        assert!(clean);
    }
}
