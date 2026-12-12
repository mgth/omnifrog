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
fn fetch_with(agent: &ureq::Agent, url: &str, dest: &Path, progress: Progress) -> Result<()> {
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

fn stream(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    part: &Path,
    progress: Progress,
) -> Result<()> {
    let failed = |detail: String| Error::Download {
        url: url.to_string(),
        detail,
    };
    // Through a URL parser first, as the old client did: a space in a
    // catalogue's file name becomes `%20`, existing escapes and the query
    // stay as they are.
    let parsed = url::Url::parse(url).map_err(|e| failed(e.to_string()))?;
    let response = agent.get(parsed.as_str()).call().map_err(|e| {
        failed(match e {
            ureq::Error::StatusCode(code) => format!("HTTP {code}"),
            e => e.to_string(),
        })
    })?;
    // A gzip body comes out decoded, its Content-Encoding and Content-Length
    // gone. Any other encoding would land on disk still encoded and look
    // whole: refuse it.
    if let Some(encoding) = response.headers().get("content-encoding") {
        let encoding = encoding.to_str().unwrap_or("?");
        if !encoding.eq_ignore_ascii_case("identity") {
            return Err(failed(format!("unsupported Content-Encoding `{encoding}`")));
        }
    }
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
    /// `head` and `body`, and hands back the request line it got.
    fn http_once(head: String, body: Vec<u8>) -> (u16, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut first = String::new();
            reader.read_line(&mut first).unwrap();
            let mut line = String::new();
            while line != "\r\n" {
                line.clear();
                reader.read_line(&mut line).unwrap();
            }
            socket.write_all(head.as_bytes()).unwrap();
            socket.write_all(&body).unwrap();
            first.trim_end().to_string()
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
    fn a_gzip_body_lands_decoded() {
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(YAML).unwrap();
        let gz = gz.finish().unwrap();
        let (port, server) = http_once(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\n\r\n",
                gz.len()
            ),
            gz,
        );
        let dir = scratch("gzip");
        let dest = dir.join("config.yaml");
        fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/config.yaml"),
            &dest,
            &|_| {},
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), YAML);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_body_in_an_encoding_not_decoded_is_refused() {
        let (port, server) = http_once(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Encoding: br\r\nContent-Length: {}\r\n\r\n",
                YAML.len()
            ),
            YAML.to_vec(),
        );
        let dir = scratch("br");
        let dest = dir.join("config.yaml");
        let err = fetch_with(
            &agent(),
            &format!("http://127.0.0.1:{port}/config.yaml"),
            &dest,
            &|_| {},
        )
        .unwrap_err();
        server.join().unwrap();
        assert!(err.to_string().contains("Content-Encoding"), "{err}");
        assert!(!dest.exists());
        assert!(!dir.join("config.yaml.part").exists());
        let _ = fs::remove_dir_all(&dir);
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
            server.join().unwrap(),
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
}
