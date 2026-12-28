//! A private child for a series of jobs. Never retry a submitted request:
//! the encoder might already have written the file or refused the overlay.
//!
//! The child holds the GPU for as long as it lives, idle or not, and the
//! separation wants the GPU to itself ([`crate::worker`]): whoever owns a
//! [`Batch`] closes it ([`Batch::release`]) before anything but an encode.
use super::Ended;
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
    takes: super::Takes,
    worker: Option<Worker>,
}

impl Batch {
    /// Close the child, if there is one, and wait until it is gone: only
    /// then is the GPU free. The next encode starts another.
    pub(crate) fn release(&mut self) {
        self.worker = None;
    }

    fn probe(&mut self, path: &Path) {
        if self.program != path {
            self.worker = None;
            self.program = path.to_owned();
            self.takes = super::Takes::of(path);
            self.supported = run::command(path)
                .args(["encode-batch", "--help"])
                .stdin(Stdio::null())
                .output()
                .is_ok_and(|o| {
                    o.status.success() && String::from_utf8_lossy(&o.stdout).contains("HZB1")
                });
        }
    }

    pub(super) fn takes(&mut self, path: &Path) -> super::Takes {
        self.probe(path);
        self.takes
    }

    pub(super) fn lines(&mut self, command: Command, line: impl FnMut(Stream, &str)) -> Ended {
        self.probe(Path::new(command.get_program()));
        match request(&command).filter(|_| self.supported) {
            Some(request) => self
                .submit(&command, &request, line)
                .unwrap_or_else(Ended::Cut),
            None => super::alone(command, line),
        }
    }

    /// Hand the job to the child, one that was over between two jobs
    /// replaced first. An error for a child that gave no answer.
    fn submit(
        &mut self,
        command: &Command,
        request: &[u8],
        mut line: impl FnMut(Stream, &str),
    ) -> Result<Ended> {
        let path = Path::new(command.get_program());
        if let Some(worker) = &mut self.worker
            && worker.over().map_err(|e| Error::io(path, e))?
        {
            self.worker = None;
        }
        if self.worker.is_none() {
            self.worker = Some(Worker::new(path)?);
        }
        let worker = self.worker.as_mut().unwrap();
        let result = worker.run(request, &mut line);
        let well = matches!(result, Ok(Ended::Well));
        if !well {
            let _ = worker.child.kill();
        }
        if !well || worker.ended {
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

/// What a reader sends once its pipe is closed.
const EOF: &str = "\0EOF";

struct Worker {
    child: Child,
    lines: Receiver<(Stream, String)>,
    /// A pipe closed after its answer: no job can follow.
    ended: bool,
}

fn read(pipe: impl Read + Send + 'static, stream: Stream, tx: Sender<(Stream, String)>) {
    std::thread::spawn(move || {
        for text in BufReader::new(pipe).lines() {
            let Ok(text) = text else { break };
            if tx.send((stream, text)).is_err() {
                return;
            }
        }
        // Losing either pipe before its answer fails the job.
        let _ = tx.send((stream, EOF.into()));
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
        Ok(Self {
            child,
            lines,
            ended: false,
        })
    }

    /// Whether the session is over between two jobs: the child is gone, or
    /// it said something, if only that a pipe closed, that no job asked for.
    fn over(&mut self) -> std::io::Result<bool> {
        Ok(self.child.try_wait()?.is_some() || self.lines.try_recv().is_ok())
    }

    /// How the job ended by the child's own answer; an error without one.
    fn run(&mut self, request: &[u8], line: &mut impl FnMut(Stream, &str)) -> Result<Ended> {
        let written = self.child.stdin.as_mut().unwrap().write_all(request);
        if written.is_err() {
            // It is of no more use, and has perhaps said why.
            let _ = self.child.kill();
        }
        let mut done = [false; 2];
        let mut success = true;
        let mut answered = true;
        while !done.iter().all(|v| *v) {
            let (stream, text) = self
                .lines
                .recv()
                .map_err(|_| Error::msg("harlettizer stopped mid-encode"))?;
            let index = usize::from(stream == Stream::Stderr);
            // The two pipes are read apart: a child that ends, whether it
            // answered or died, can have one closed before the other's last
            // lines, the ones that say why, are in. So the other is read on.
            if text == EOF {
                self.ended = true;
                answered &= done[index];
                done[index] = true;
                continue;
            }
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
        written.map_err(|e| Error::msg(format!("writing to harlettizer failed: {e}")))?;
        if !answered {
            return Err(Error::msg("harlettizer stopped mid-encode"));
        }
        Ok(if success {
            Ended::Well
        } else {
            Ended::Failed(Error::msg("harlettizer failed to encode the current file"))
        })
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
        let ended = batch.lines(cmd, |_, s| lines.push(s.to_owned()));
        assert!(matches!(ended, Ended::Well), "{ended:?}");
        assert_eq!(lines, ["ordinary"]);
        assert!(batch.worker.is_none());
    }

    /// What the encoder below says of its first job and of its second, and
    /// how the second ends.
    #[cfg(unix)]
    fn two_jobs(name: &str, second: &str) -> (Vec<String>, Vec<String>, Ended, Batch) {
        let tools = crate::fake::Tools::new(name);
        let encoder = tools.script(
            "encoder",
            &format!(
                r#"if [ "$2" = "--help" ]; then echo HZB1; exit; fi
if [ "$1" != "encode-batch" ]; then echo replay; exit; fi
read -r request
printf 'progress 1%%\n\000HZB1 OK\n' >&2
printf 'first\n\000HZB1 OK\n'
read -r request
{second}"#
            ),
        );
        let mut batch = Batch::default();
        let mut first = Vec::new();
        let ended = batch.lines(run::command(&encoder), |_, s| first.push(s.to_owned()));
        assert!(matches!(ended, Ended::Well), "{ended:?}");
        first.sort();
        let mut second = Vec::new();
        let ended = batch.lines(run::command(&encoder), |_, s| second.push(s.to_owned()));
        (first, second, ended, batch)
    }

    #[cfg(unix)]
    #[test]
    fn failed_jobs_are_not_replayed_and_release_the_worker() {
        let (first, second, ended, batch) = two_jobs(
            "batch-refused",
            r"printf '\000HZB1 ERROR\n'
printf 'error: overlay: refused\n\000HZB1 ERROR\n' >&2",
        );
        assert!(matches!(ended, Ended::Failed(_)), "{ended:?}");
        assert_eq!(first, ["first", "progress 1%"]);
        assert_eq!(second, ["error: overlay: refused"]);
        assert!(batch.worker.is_none());
    }

    /// The encoder ends with its refusal and its standard output closes well
    /// before the reason is out: the reason is still the job's.
    #[cfg(unix)]
    #[test]
    fn a_pipe_closed_after_its_answer_loses_nothing_of_the_other() {
        let (_, second, ended, batch) = two_jobs(
            "batch-closed",
            r"printf '\000HZB1 ERROR\n'
exec 1>&-
sleep 0.3
printf 'error: overlay: refused\n\000HZB1 ERROR\n' >&2",
        );
        assert!(matches!(ended, Ended::Failed(_)), "{ended:?}");
        assert_eq!(second, ["error: overlay: refused"]);
        assert!(batch.worker.is_none());
    }

    /// Closed before its answer, it is an encoder that died, whatever the
    /// other says; and why it died is read to the end.
    #[cfg(unix)]
    #[test]
    fn an_encoder_that_dies_fails_its_job_and_its_reason_is_kept() {
        for last in ["", r"printf '\000HZB1 OK\n' >&2"] {
            let (_, second, ended, batch) = two_jobs(
                "batch-died",
                &format!("exec 1>&-\nsleep 0.3\necho 'error: no memory left' >&2\n{last}"),
            );
            assert!(matches!(ended, Ended::Cut(_)), "{ended:?}");
            assert_eq!(second, ["error: no memory left"]);
            assert!(batch.worker.is_none());
        }
    }

    /// One that does not even read its job is heard too.
    #[cfg(unix)]
    #[test]
    fn an_encoder_that_reads_nothing_is_heard_when_the_job_cannot_be_written() {
        let tools = crate::fake::Tools::new("batch-deaf");
        let encoder = tools.script(
            "encoder",
            r#"if [ "$2" = "--help" ]; then echo HZB1; exit; fi
if [ "$1" != "encode-batch" ]; then echo replay; exit; fi
echo 'error: no device' >&2"#,
        );
        // More than a pipe holds, so that the write cannot succeed.
        let mut command = run::command(&encoder);
        command.arg("x".repeat(512 * 1024));
        let mut said = Vec::new();
        let Ended::Cut(why) = Batch::default().lines(command, |_, s| said.push(s.to_owned()))
        else {
            panic!("an encoder that gave no answer")
        };
        assert_eq!(said, ["error: no device"]);
        assert!(why.to_string().contains("writing to harlettizer"), "{why}");
    }
}
