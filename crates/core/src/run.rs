//! Running an external program and reading its output line by line.
//!
//! Every tool this crate drives — ffmpeg, harletty, mkvmerge, pip, the
//! inference worker — talks in lines on its standard streams, and every
//! caller wants the same two things: each line as it arrives, and a clean
//! error carrying the last of them when the program fails.

use crate::{Error, Result};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// A flag one thread raises to have the programs another one runs under it
/// stopped: whoever waits for such a program looks at it as it waits
/// ([`watch`]). Clones share the flag.
#[derive(Debug, Clone, Default)]
pub struct Stop(Arc<AtomicBool>);

impl Stop {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn raise(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn lower(&self) {
        self.0.store(false, Ordering::SeqCst);
    }

    pub fn raised(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// When something last moved: bytes of a transfer, a worker further into
/// what it was asked. It says that a machine is alive, not how far it is: a
/// pass begun again goes back in what it made, and moves all the same.
/// Clones share it.
#[derive(Debug, Clone, Default)]
pub struct Pulse(Arc<Mutex<Option<Instant>>>);

impl Pulse {
    pub fn beat(&self) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
    }

    /// `None` when nothing moved yet.
    pub fn last(&self) -> Option<Instant> {
        *self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// Why [`watch`] killed a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    /// Its [`Stop`] was raised.
    Stopped,
    /// It ran past its time.
    TimedOut,
    /// What it moves did not move for the time it is allowed to stall.
    Stalled,
}

impl Cut {
    pub fn describe(self) -> &'static str {
        match self {
            Cut::Stopped => "stopped",
            Cut::TimedOut => "timed out",
            Cut::Stalled => "stalled",
        }
    }
}

/// How often a program under [`watch`] is looked at.
const TICK: Duration = Duration::from_millis(100);

/// Wait for `child`, killing and reaping it when `stop` is raised, when
/// `within` has passed, or when `moved` — a count of what it moved so far —
/// stays the same for its duration. `Ok(Err(cut))` is a program killed for
/// that reason.
pub fn watch(
    child: &mut Child,
    stop: Option<&Stop>,
    within: Option<Duration>,
    moved: Option<(&dyn Fn() -> u64, Duration)>,
) -> std::io::Result<std::result::Result<ExitStatus, Cut>> {
    let start = Instant::now();
    let mut last = moved.map(|(count, _)| count());
    let mut since = start;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Ok(status));
        }
        let cut = if stop.is_some_and(Stop::raised) {
            Some(Cut::Stopped)
        } else if within.is_some_and(|limit| start.elapsed() >= limit) {
            Some(Cut::TimedOut)
        } else if let Some((count, quiet)) = moved {
            let now = count();
            if last != Some(now) {
                last = Some(now);
                since = Instant::now();
                None
            } else {
                (since.elapsed() >= quiet).then_some(Cut::Stalled)
            }
        } else {
            None
        };
        if let Some(cut) = cut {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(Err(cut));
        }
        thread::sleep(TICK);
    }
}

/// How a program that was asked something ended, and what it said.
pub struct Answer {
    pub status: ExitStatus,
    pub stdout: String,
    pub stderr: String,
}

/// The leader of the process group a question is asked in, which stops that
/// group once nobody holds its input any more: told to, or because this
/// process is gone, however it went. A worker the window stops takes its own
/// group with it, and what it asked is not in that one.
#[cfg(unix)]
struct Keeper(Child);

#[cfg(unix)]
impl Keeper {
    fn new() -> std::io::Result<Self> {
        use std::os::unix::process::CommandExt;
        Command::new("/bin/sh")
            .args(["-c", "read -r _; kill -s KILL 0"])
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map(Self)
    }

    /// Its group's number, nobody else's for as long as it is there.
    fn group(&self) -> i32 {
        self.0.id() as i32
    }

    /// Stop its group, itself included.
    fn stop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.wait();
    }
}

#[cfg(unix)]
impl Drop for Keeper {
    /// Nothing left to keep: it goes alone.
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A program that was asked something, and whatever it started in turn, to
/// be stopped together, by this process or by its end: a process group of
/// its own, or a job on Windows.
struct Asked {
    child: Child,
    #[cfg(unix)]
    keeper: Keeper,
    /// `None`: Windows made none, and only the program is stopped.
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
}

impl Asked {
    fn spawn(command: &mut Command) -> std::io::Result<Self> {
        #[cfg(unix)]
        let keeper = Keeper::new()?;
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(keeper.group());
        }
        // Begun only once it is in its job: what it starts is in it too,
        // however soon.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::{CREATE_NO_WINDOW, CREATE_SUSPENDED};
            command.creation_flags(CREATE_NO_WINDOW | CREATE_SUSPENDED);
        }
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut child = command.spawn()?;
        #[cfg(all(windows, test))]
        thread::sleep(tests::BEFORE_THE_JOB.get());
        #[cfg(windows)]
        let job = Self::job_of(&child);
        #[cfg(windows)]
        if let Err(why) = Self::resume(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(why);
        }
        Ok(Self {
            child,
            #[cfg(unix)]
            keeper,
            #[cfg(windows)]
            job,
        })
    }

    /// Let `child`, created suspended, begin. The library keeps no handle on
    /// its thread, which is found by the process it belongs to.
    #[cfg(windows)]
    fn resume(child: &Child) -> std::io::Result<()> {
        use std::io::Error;
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
        };
        use windows_sys::Win32::System::Threading::{
            OpenThread, ResumeThread, THREAD_SUSPEND_RESUME,
        };
        // SAFETY: plain Win32 calls; each handle is owned from the moment it
        // is known to be one, and the entry says its own size.
        unsafe {
            let threads = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if threads == INVALID_HANDLE_VALUE {
                return Err(Error::last_os_error());
            }
            let threads = OwnedHandle::from_raw_handle(threads);
            let mut entry: THREADENTRY32 = std::mem::zeroed();
            entry.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut more = Thread32First(threads.as_raw_handle(), &mut entry);
            while more != 0 {
                if entry.th32OwnerProcessID == child.id() {
                    let thread = OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID);
                    if thread.is_null() {
                        return Err(Error::last_os_error());
                    }
                    let thread = OwnedHandle::from_raw_handle(thread);
                    // How many times it was suspended: not at all for a
                    // thread something else put there.
                    match ResumeThread(thread.as_raw_handle()) {
                        u32::MAX => return Err(Error::last_os_error()),
                        0 => {}
                        _ => return Ok(()),
                    }
                }
                more = Thread32Next(threads.as_raw_handle(), &mut entry);
            }
        }
        Err(Error::other("its first thread was not found"))
    }

    /// Whether what is in `job` is stopped once its last handle closes:
    /// this one, dropped or gone with this process.
    #[cfg(windows)]
    fn ends_with_us(job: &std::os::windows::io::OwnedHandle, it_does: bool) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::{
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JobObjectExtendedLimitInformation, SetInformationJobObject,
        };
        // SAFETY: a plain Win32 call on a job the caller owns, with a zeroed
        // structure of the size it is said to have.
        unsafe {
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            if it_does {
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            }
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
        }
    }

    /// A job with `child` in it. What a program starts is in its job too.
    #[cfg(windows)]
    fn job_of(child: &Child) -> Option<std::os::windows::io::OwnedHandle> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows_sys::Win32::System::JobObjects::{AssignProcessToJobObject, CreateJobObjectW};
        // SAFETY: plain Win32 calls; the job's handle is owned from the
        // moment it is known to be one, and the child's outlives the call.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let job = OwnedHandle::from_raw_handle(job);
            Self::ends_with_us(&job, true);
            (AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) != 0)
                .then_some(job)
        }
    }

    /// Its status, if it ends before `until`. What it left running without
    /// its outputs is then nobody's business here.
    fn ended(&mut self, until: Instant) -> std::io::Result<Option<ExitStatus>> {
        loop {
            if let Some(status) = self.child.try_wait()? {
                #[cfg(windows)]
                if let Some(job) = &self.job {
                    Self::ends_with_us(job, false);
                }
                return Ok(Some(status));
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            thread::sleep(left.min(Duration::from_millis(10)));
        }
    }

    /// Stop it and what it started.
    fn stop(mut self) {
        #[cfg(unix)]
        self.keeper.stop();
        #[cfg(windows)]
        if let Some(job) = &self.job {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::System::JobObjects::TerminateJobObject;
            // SAFETY: a plain Win32 call on a job this owns.
            unsafe { TerminateJobObject(job.as_raw_handle(), 1) };
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Run `command`, which is only asked something, and hand over its answer:
/// an error when it does not start, and when it, or what it started and
/// left with its outputs, is not done `within` this time. All of it is
/// stopped then.
pub fn answer(mut command: Command, within: Duration) -> Result<Answer> {
    let program = std::path::PathBuf::from(command.get_program());
    let until = Instant::now() + within;
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut asked = Asked::spawn(&mut command)
        .map_err(|e| Error::msg(format!("{}: {}", program.display(), start_error(&e))))?;
    // Read apart: a read cannot be given up, but whoever waits for it can.
    // It ends once nobody holds the other end any more.
    fn all(mut from: impl std::io::Read + Send + 'static) -> mpsc::Receiver<String> {
        let (read, there) = mpsc::channel();
        thread::spawn(move || {
            let mut said = Vec::new();
            let _ = from.read_to_end(&mut said);
            let _ = read.send(String::from_utf8_lossy(&said).into_owned());
        });
        there
    }
    let stdout = all(asked.child.stdout.take().expect("piped"));
    let stderr = all(asked.child.stderr.take().expect("piped"));
    let left = || until.saturating_duration_since(Instant::now());
    let said = stdout
        .recv_timeout(left())
        .and_then(|stdout| Ok((stdout, stderr.recv_timeout(left())?)));
    if let Ok((stdout, stderr)) = said
        && let Some(status) = asked.ended(until).map_err(|e| Error::io(&program, e))?
    {
        return Ok(Answer {
            status,
            stdout,
            stderr,
        });
    }
    asked.stop();
    Err(Error::msg(format!(
        "{}: no answer within {} s",
        program.display(),
        within.as_secs_f64()
    )))
}

/// A command for `program`, as every program this crate starts is made.
///
/// On Windows a console program started by one without a console — the
/// egui client, or its worker — opens a window of its own; every tool here
/// is read through pipes, so none of them needs one.
pub fn command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// Why a program could not be started, in words for the person who chose
/// the file, with the system's own code.
///
/// Windows says only "%1 is not a valid Win32 application" when the file
/// is a library, an archive or a program built for another system.
pub fn start_error(e: &std::io::Error) -> String {
    let what = match e.raw_os_error() {
        // ERROR_BAD_EXE_FORMAT, or ERROR_EXE_MACHINE_TYPE_MISMATCH, which
        // Windows also answers for a file that is not a program at all.
        Some(193 | 216) if cfg!(windows) => {
            "not a Windows program for this machine — a library, an archive, or a program for \
             another system or processor"
        }
        // ENOEXEC
        Some(8) if cfg!(unix) => "not a program for this system",
        _ if e.kind() == std::io::ErrorKind::PermissionDenied => {
            "not allowed to run it — is it a program, and executable?"
        }
        _ => return e.to_string(),
    };
    match e.raw_os_error() {
        Some(code) => format!("{what} (os error {code})"),
        None => what.to_string(),
    }
}

/// How many trailing lines an error report keeps.
const TAIL: usize = 40;

/// Which stream a line came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    Stdout,
    Stderr,
}

/// Run `command`, feeding every line of both streams to `on_line` as it
/// arrives, and fail with the last lines when the status is not success.
pub fn lines(command: Command, mut on_line: impl FnMut(Stream, &str)) -> Result<()> {
    lines_until(command, |stream, line| {
        on_line(stream, line);
        true
    })
    .map(|_| ())
}

/// [`lines`], for a caller that may have to stop the program: `on_line`
/// returns `false` to have it killed. Returns `Ok(false)` when it was
/// stopped that way — a program told to stop has no status worth failing
/// on — and `Ok(true)` when it ran to a successful end.
///
/// For a program that can hang rather than fail: Dee under Wine, after an
/// access violation, stops making progress and never exits, and the only
/// sign of it is the line it printed on the way.
pub fn lines_until(command: Command, on_line: impl FnMut(Stream, &str) -> bool) -> Result<bool> {
    let ran = drive(command, on_line)?;
    if ran.stopped {
        Ok(false)
    } else if ran.status.success() {
        Ok(true)
    } else {
        Err(Error::Command {
            program: ran.program,
            status: ran.status.to_string(),
            detail: ran.tail.join("\n"),
        })
    }
}

/// [`lines`], for a program whose exit code means more than pass or fail:
/// mkvmerge exits 1 when it only warned and the file is written. Returns the
/// status and the last lines, and leaves the reading of them to the caller.
pub fn lines_status(
    command: Command,
    mut on_line: impl FnMut(Stream, &str),
) -> Result<(ExitStatus, Vec<String>)> {
    let ran = drive(command, |stream, line| {
        on_line(stream, line);
        true
    })?;
    Ok((ran.status, ran.tail))
}

/// How a program ended.
struct Ran {
    program: String,
    status: ExitStatus,
    /// `on_line` asked for it to be killed.
    stopped: bool,
    /// Its last [`TAIL`] lines, both streams together.
    tail: Vec<String>,
}

fn drive(mut command: Command, mut on_line: impl FnMut(Stream, &str) -> bool) -> Result<Ran> {
    let program = command.get_program().to_string_lossy().into_owned();
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|e| Error::Command {
        program: program.clone(),
        status: "could not start".into(),
        detail: start_error(&e),
    })?;
    let (tx, rx) = mpsc::channel::<(Stream, String)>();
    let mut pumps = Vec::new();
    if let Some(out) = child.stdout.take() {
        let tx = tx.clone();
        pumps.push(thread::spawn(move || pump(out, Stream::Stdout, tx)));
    }
    if let Some(err) = child.stderr.take() {
        let tx = tx.clone();
        pumps.push(thread::spawn(move || pump(err, Stream::Stderr, tx)));
    }
    drop(tx);
    let mut tail = VecDeque::with_capacity(TAIL);
    let mut stopped = false;
    for (stream, line) in rx {
        if !stopped && !on_line(stream, &line) {
            stopped = true;
            // The pumps end when the pipes close, which is when it dies.
            let _ = child.kill();
        }
        if tail.len() == TAIL {
            tail.pop_front();
        }
        tail.push_back(line);
    }
    for pump in pumps {
        let _ = pump.join();
    }
    let status = child.wait().map_err(|e| Error::Command {
        program: program.clone(),
        status: "could not wait".into(),
        detail: e.to_string(),
    })?;
    Ok(Ran {
        program,
        status,
        stopped,
        tail: tail.into(),
    })
}

/// Run `command` and return its standard output, trimmed, failing with its
/// standard error when the status is not success.
pub fn output(mut command: Command) -> Result<String> {
    let program = command.get_program().to_string_lossy().into_owned();
    let out = command
        .stdin(Stdio::null())
        .output()
        .map_err(|e| Error::Command {
            program: program.clone(),
            status: "could not start".into(),
            detail: start_error(&e),
        })?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(Error::Command {
            program,
            status: out.status.to_string(),
            detail: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        })
    }
}

/// Read one of a child's streams to its end on a thread of its own,
/// keeping the last [`TAIL`] lines.
///
/// Every process this crate drives has to have its standard error drained:
/// a pipe nobody reads fills up, and the child then blocks forever on its
/// next warning. Keeping only the tail bounds what a very chatty one costs
/// — the raw TrueHD muxer writes a line per packet, about 1.4 million of
/// them over a film — while keeping the line that says what went wrong.
pub fn tail(reader: impl std::io::Read + Send + 'static) -> thread::JoinHandle<Vec<String>> {
    thread::spawn(move || {
        let mut lines = VecDeque::with_capacity(TAIL);
        for line in BufReader::new(reader).split(b'\n') {
            let Ok(mut bytes) = line else { break };
            if bytes.last() == Some(&b'\r') {
                bytes.pop();
            }
            let text = String::from_utf8_lossy(&bytes);
            let text = text.rsplit('\r').next().unwrap_or("").trim().to_string();
            if text.is_empty() {
                continue;
            }
            if lines.len() == TAIL {
                lines.pop_front();
            }
            lines.push_back(text);
        }
        lines.into()
    })
}

fn pump(reader: impl std::io::Read, stream: Stream, tx: mpsc::Sender<(Stream, String)>) {
    let reader = BufReader::new(reader);
    for line in reader.split(b'\n') {
        let Ok(mut bytes) = line else { break };
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
        // A progress bar rewrites its line with `\r`; keep its last state.
        let text = String::from_utf8_lossy(&bytes);
        let text = text.rsplit('\r').next().unwrap_or("").to_string();
        if tx.send((stream, text)).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program that runs for half a minute unless killed.
    fn long() -> Child {
        let mut command = if cfg!(windows) {
            let mut ping = super::command("ping");
            ping.args(["-n", "30", "127.0.0.1"]);
            ping
        } else {
            let mut sleep = super::command("sleep");
            sleep.arg("30");
            sleep
        };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }

    #[cfg(windows)]
    thread_local! {
        /// How long a program waits, created, for its job: a machine so busy
        /// that it would have started others meanwhile.
        pub(super) static BEFORE_THE_JOB: std::cell::Cell<Duration> =
            const { std::cell::Cell::new(Duration::ZERO) };
    }

    #[test]
    fn a_program_that_ends_is_its_status() {
        let mut command = if cfg!(windows) {
            let mut cmd = super::command("cmd");
            cmd.args(["/C", "exit 0"]);
            cmd
        } else {
            super::command("true")
        };
        let mut child = command.spawn().unwrap();
        let ended = watch(&mut child, None, Some(Duration::from_secs(20)), None).unwrap();
        assert!(ended.unwrap().success());
    }

    #[test]
    fn a_program_past_its_time_is_killed() {
        let started = Instant::now();
        let mut child = long();
        let ended = watch(&mut child, None, Some(Duration::from_millis(300)), None).unwrap();
        assert_eq!(ended, Err(Cut::TimedOut));
        assert!(started.elapsed() < Duration::from_secs(10));
        // Reaped: nothing left to wait for.
        assert!(child.try_wait().unwrap().is_some());
    }

    #[test]
    fn a_raised_stop_kills_it_from_another_thread() {
        let stop = Stop::new();
        let mut child = long();
        let started = Instant::now();
        let ended = thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(200));
                stop.raise();
            });
            watch(&mut child, Some(&stop), None, None).unwrap()
        });
        assert_eq!(ended, Err(Cut::Stopped));
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn a_program_that_moves_nothing_is_stalled_and_one_that_moves_is_not() {
        let mut child = long();
        let nothing = || 0;
        let ended = watch(
            &mut child,
            None,
            None,
            Some((&nothing, Duration::from_millis(300))),
        )
        .unwrap();
        assert_eq!(ended, Err(Cut::Stalled));

        // Moving all the time, it runs until its time is up instead.
        let mut child = long();
        let counter = std::sync::atomic::AtomicU64::new(0);
        let moving = || counter.fetch_add(1, Ordering::Relaxed);
        let ended = watch(
            &mut child,
            None,
            Some(Duration::from_millis(800)),
            Some((&moving, Duration::from_millis(300))),
        )
        .unwrap();
        assert_eq!(ended, Err(Cut::TimedOut));
    }

    /// **Nothing a question started outlives it.** Asked, this test starts
    /// itself again and ends; that second one keeps the outputs and writes to
    /// a file for as long as it lives. It is stopped with the question, and a
    /// program started apart is not. On Windows the job comes late: the
    /// program must not have begun without it.
    #[test]
    fn what_a_question_started_is_stopped_with_it() {
        const ROLE: &str = "OMNIFROG_TEST_ASKED";
        const BEATS: &str = "OMNIFROG_TEST_BEATS";
        let again = |role: &str, beats: &std::path::Path| {
            let mut command = super::command(std::env::current_exe().unwrap());
            command
                .args(["run::tests::what_a_question_started_is_stopped_with_it"])
                .args(["--exact", "--nocapture"])
                .env(ROLE, role)
                .env(BEATS, beats);
            command
        };
        if let Ok(role) = std::env::var(ROLE) {
            let beats = std::path::PathBuf::from(std::env::var_os(BEATS).unwrap());
            match &*role {
                "asked" => {
                    again("left", &beats).spawn().unwrap();
                    std::process::exit(0);
                }
                "asks" => {
                    let _ = answer(again("asked", &beats), Duration::from_secs(60));
                    std::process::exit(0);
                }
                _ => {}
            }
            for beat in 0..600 {
                std::fs::write(&beats, beat.to_string()).unwrap();
                thread::sleep(Duration::from_millis(50));
            }
            std::process::exit(0);
        }
        // Of this run alone: Wine gives the next one the same number, and
        // what a failed run left would pass for its own.
        let now = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("omnifrog-asked-{now}"));
        std::fs::create_dir_all(&dir).unwrap();
        let (left, apart) = (dir.join("left"), dir.join("apart"));
        let mut other = again("left", &apart)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        #[cfg(windows)]
        BEFORE_THE_JOB.set(Duration::from_secs(2));
        let why = answer(again("asked", &left), Duration::from_secs(5)).err();
        let why = why.unwrap().to_string();
        assert!(why.ends_with("no answer within 5 s"), "{why}");
        let last = std::fs::read_to_string(&left).expect("it was started");
        thread::sleep(Duration::from_millis(500));
        assert_eq!(std::fs::read_to_string(&left).unwrap(), last);
        assert!(other.try_wait().unwrap().is_none());
        // Nor does it outlive the program that asked, killed meanwhile.
        let orphan = dir.join("orphan");
        let mut asks = again("asks", &orphan)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(30);
        while !orphan.exists() && Instant::now() < until {
            thread::sleep(Duration::from_millis(20));
        }
        asks.kill().unwrap();
        asks.wait().unwrap();
        thread::sleep(Duration::from_millis(500));
        let last = std::fs::read_to_string(&orphan).expect("it was started");
        thread::sleep(Duration::from_millis(500));
        assert_eq!(std::fs::read_to_string(&orphan).unwrap(), last);
        assert!(other.try_wait().unwrap().is_none());
        other.kill().unwrap();
        other.wait().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn an_answer_is_not_waited_for_past_its_time() {
        let ask = |script: &str, within: f64| {
            let mut sh = super::command("sh");
            sh.args(["-c", script]);
            let started = Instant::now();
            let said = answer(sh, Duration::from_secs_f64(within));
            assert!(started.elapsed() < Duration::from_secs(10), "{script}");
            said
        };
        let said = ask("echo out; echo err >&2; exit 3", 60.0).unwrap();
        assert_eq!((&*said.stdout, &*said.stderr), ("out\n", "err\n"));
        assert_eq!(said.status.code(), Some(3));
        // More than a pipe holds, on both.
        let long = "head -c 300000 /dev/zero >&2; head -c 300000 /dev/zero";
        let said = ask(long, 60.0).unwrap();
        assert_eq!((said.stdout.len(), said.stderr.len()), (300_000, 300_000));
        for silent in [
            "sleep 30",
            // Its outputs closed, and what it left holding them.
            "exec >&- 2>&-; sleep 30",
            "sleep 30 & echo out",
        ] {
            let why = ask(silent, 0.3).err().unwrap().to_string();
            assert_eq!(why, "sh: no answer within 0.3 s", "{silent}");
        }
        let none = answer(super::command("no-such-program"), Duration::from_secs(1));
        assert!(none.is_err_and(|why| why.to_string().starts_with("no-such-program: ")));
    }
}
