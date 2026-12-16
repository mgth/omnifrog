//! A private child for a series of jobs. Never retry a submitted request:
//! the encoder might already have written the file or refused the overlay.
use crate::run::{self, Stream};
use crate::{Error, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};

#[derive(Default)]
pub(crate) struct Batch {
    program: PathBuf,
    supported: bool,
    mono: bool,
    worker: Option<Worker>,
}

impl Batch {
    fn probe(&mut self, path: &Path) {
        if self.program != path {
            self.worker = None;
            self.program = path.to_owned();
            self.mono = super::reads_mono(path);
            self.supported = run::command(path)
                .args(["encode-batch", "--help"])
                .stdin(Stdio::null())
                .output()
                .is_ok_and(|o| {
                    o.status.success() && String::from_utf8_lossy(&o.stdout).contains("HZB1")
                });
        }
    }

    pub(super) fn reads_mono(&mut self, path: &Path) -> bool {
        self.probe(path);
        self.mono
    }

    pub(super) fn lines(
        &mut self,
        command: Command,
        mut line: impl FnMut(Stream, &str),
    ) -> Result<()> {
        let path = Path::new(command.get_program());
        self.probe(path);
        let Some(request) = request(&command).filter(|_| self.supported) else {
            return run::lines(command, line);
        };
        if let Some(worker) = &mut self.worker
            && worker
                .child
                .try_wait()
                .map_err(|e| Error::io(path, e))?
                .is_some()
        {
            self.worker = None;
        }
        if self.worker.is_none() {
            self.worker = Some(Worker::new(path)?);
        }
        let worker = self.worker.as_mut().unwrap();
        let result = worker.run(&request, &mut line);
        if result.is_err() {
            let _ = worker.child.kill();
            self.worker = None;
        }
        result
    }
}

// A native path which cannot be represented in JSON still works through
// the ordinary command. Keep the line within the peer's 1 MiB limit.
fn request(command: &Command) -> Option<Vec<u8>> {
    let args: Vec<_> = command
        .get_args()
        .map(|arg| arg.to_str())
        .collect::<Option<_>>()?;
    let mut data = serde_json::to_vec(&args).ok()?;
    data.push(b'\n');
    (data.len() <= 1024 * 1024).then_some(data)
}

struct Worker {
    child: Child,
    lines: Receiver<(Stream, String)>,
}

fn read(pipe: impl Read + Send + 'static, stream: Stream, tx: Sender<(Stream, String)>) {
    std::thread::spawn(move || {
        for text in BufReader::new(pipe).lines() {
            let Ok(text) = text else { break };
            if tx.send((stream, text)).is_err() {
                return;
            }
        }
        // Losing either pipe before its terminator invalidates the session.
        let _ = tx.send((stream, "\0EOF".into()));
    });
}

impl Worker {
    fn new(path: &Path) -> Result<Self> {
        let mut child = run::command(path)
            .arg("encode-batch")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| Error::io(path, e))?;
        let (tx, lines) = mpsc::channel();
        read(child.stdout.take().unwrap(), Stream::Stdout, tx.clone());
        read(child.stderr.take().unwrap(), Stream::Stderr, tx);
        Ok(Self { child, lines })
    }

    fn run(&mut self, request: &[u8], line: &mut impl FnMut(Stream, &str)) -> Result<()> {
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(request)
            .map_err(|e| Error::msg(format!("writing to harlettizer failed: {e}")))?;
        let mut done = [false; 2];
        let mut success = true;
        while !done.iter().all(|v| *v) {
            let (stream, text) = self
                .lines
                .recv()
                .map_err(|_| Error::msg("harlettizer stopped mid-encode"))?;
            let index = usize::from(stream == Stream::Stderr);
            if done[index] {
                return Err(Error::msg("unexpected data after the encoder response"));
            }
            match text.as_str() {
                "\0HZB1 OK" | "\0HZB1 ERROR" => {
                    done[index] = true;
                    success &= text.ends_with(" OK");
                }
                s if s.starts_with('\0') => {
                    return Err(Error::msg("incomplete harlettizer batch response"));
                }
                _ => line(stream, &text),
            }
        }
        if success {
            Ok(())
        } else {
            Err(Error::msg("harlettizer failed to encode the current file"))
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_round_trip_as_one_record() {
        let mut cmd = run::command("encoder");
        cmd.args(["encode", "a b\nc", "--out", "\"quoted\""]);
        let data = request(&cmd).unwrap();
        assert_eq!(data.iter().filter(|&&b| b == b'\n').count(), 1);
        assert_eq!(
            serde_json::from_slice::<Vec<String>>(&data).unwrap(),
            ["encode", "a b\nc", "--out", "\"quoted\""]
        );
        cmd.arg("x".repeat(1024 * 1024));
        assert!(request(&cmd).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn legacy_program_uses_ordinary_command() {
        let mut cmd = run::command("sh");
        cmd.args(["-c", "echo ordinary"]);
        let mut batch = Batch::default();
        let mut lines = Vec::new();
        batch.lines(cmd, |_, s| lines.push(s.to_owned())).unwrap();
        assert_eq!(lines, ["ordinary"]);
        assert!(batch.worker.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn failed_jobs_are_not_replayed_and_release_the_worker() {
        use std::os::unix::fs::PermissionsExt;
        let script = std::env::temp_dir().join(format!("batch-{}.sh", std::process::id()));
        std::fs::write(
            &script,
            r#"#!/bin/sh
if [ "$2" = "--help" ]; then echo HZB1; exit; fi
if [ "$1" != "encode-batch" ]; then echo replay; exit; fi
read -r request
printf 'progress 1%%\n\000HZB1 OK\n' >&2
printf 'first\n\000HZB1 OK\n'
read -r request
printf '\000HZB1 ERROR\n'
printf 'error: overlay: refused\n\000HZB1 ERROR\n' >&2
"#,
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut batch = Batch::default();
        let mut first = Vec::new();
        batch
            .lines(run::command(&script), |_, s| first.push(s.to_owned()))
            .unwrap();
        first.sort();
        assert_eq!(first, ["first", "progress 1%"]);
        let mut second = Vec::new();
        assert!(
            batch
                .lines(run::command(&script), |_, s| second.push(s.to_owned()))
                .is_err()
        );
        assert_eq!(second, ["error: overlay: refused"]);
        assert!(batch.worker.is_none());
        std::fs::remove_file(script).unwrap();
    }
}
