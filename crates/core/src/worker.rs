//! The inference worker: `separer_msst.py`, driven from Rust.
//!
//! The script is compiled into the binary and written where the venv can
//! find it, so a bundle is one executable plus the tools. It is started
//! once per step in its persistent mode and fed one element at a time:
//!
//! ```text
//! PRET                                  torch, the device and the checkpoint are up
//! SEP\t<out dir>\t<wav>[\t<wav>…]       ← a request, on standard input
//! GLOB <0..1>                           how far through the request it is
//! OK <base>                             one input done
//! FIN                                   the request is done
//! ERR <why>                             the request failed; the worker lives on
//! QUIT                                  ← shut down, releasing the device
//! ```
//!
//! Under pymss, an element can also be separated while the extraction is
//! still writing it ([`crate::separate`]'s follower), one block at a time:
//!
//! ```text
//! GRID\t<rate>                          ← how an input labelled <rate> is cut
//! GRID <step> <ahead>                   block k can be made at (k+1)·step + ahead frames
//! PRIME <frames>                        optional early start advertised by GRID
//! PRIME\t<base>\t<rate>\t<frames>\t<wav>  ← cache a prefix of block zero
//! BLK\t<out>\t<base>\t<rate>\t<frames>\t<whole>\t<wav>[\t<wav>]
//!                                       ← the next block of <base>, its inputs
//!                                         holding <frames> (whole: and no more)
//! BLK <base> <from> <to>                <out>/<base>.voix.wav and .sansvoix.wav
//!                                         hold frames [from, to) of the stems
//! OK <base>                             that was the last block
//! DROP\t<base>                          ← forget it
//! ```
//!
//! Each of them ends with `FIN` or `ERR` like a separation.
//!
//! Under pymss, an element that runs out of device memory goes through MSST
//! alone, loaded then and kept: the same stems and `OK` come out, and the
//! worker says so on standard error, which is passed on to the log.
//!
//! Why persistent: a film is a dozen elements and as many channels, each
//! separated on its own so that the temporaries stay small. A process per
//! element would re-import torch and re-map gigabytes of ROCm or CUDA
//! libraries every time, which freezes the machine when memory is tight,
//! and reload the checkpoint on top.
//!
//! One run separates at a time on this machine: [`Lock`] is taken in the
//! working directory before its first worker starts. Two separations
//! sharing a GPU is how a driver panic is arranged: the two workers a run
//! has during the extraction, one per model, share the lock and are driven
//! one request at a time (see `separate`'s follower). Nor does one start
//! under a ROCm override the card cannot run (see [`crate::rocm`] and
//! [`command`]), which is how a GPU reset is.
//!
//! A worker's temporary files — the kernels ROCm compiles, among others —
//! go to its lock's directory in the working directory ([`Lock::scratch`]),
//! never to the system's, which can be a small tmpfs that other programs
//! fill.
//!
//! A worker can also run on another machine, through `ssh` and that
//! machine's omnifrog ([`Worker::start_remote`], [`crate::remote`]): the
//! same words, two more before `PRET` (`BUSY`, `DIR`), and the files carried
//! there and back around each request. Under pymss a return can overlap
//! the next request, during extraction and for a whole element
//! ([`Worker::begin_in_blocks`]).

use crate::config::{Config, Engine, Inference, Remote};
use crate::models::{Local, Model};
use crate::progress::{Event, Progress};
use crate::remote::{self, Seat, Ssh};
use crate::run::{Pulse, Stop};
use crate::{Error, Result, wav};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The worker's source.
pub const SOURCE: &str = include_str!("../../../py/separer_msst.py");
pub const FILE_NAME: &str = "separer_msst.py";

/// The suffixes the worker writes beside each input.
pub const VOICE_SUFFIX: &str = ".voix.wav";
pub const REST_SUFFIX: &str = ".sansvoix.wav";

/// How long the loading of a checkpoint may take before it is called dead.
const READY_TIMEOUT: Duration = Duration::from_secs(20 * 60);
/// How long a request may go without a word from the worker.
const QUIET_TIMEOUT: Duration = Duration::from_secs(60 * 60);
/// How long `QUIT` is given before the process is killed.
const QUIT_TIMEOUT: Duration = Duration::from_secs(10);
/// How often a worker that can be stopped looks at its [`Stop`] while it
/// waits for a word.
const TICK: Duration = Duration::from_millis(100);
/// What a worker told to stop says it was.
const STOPPED: &str = "stopped: the pass was made elsewhere first, or the step is over";
/// Lines of standard error kept for a failure report.
const TAIL: usize = 60;
/// How the worker's standard error starts the line saying an element ran
/// out of device memory under pymss and went through MSST instead.
const FALLBACK: &str = "pymss : VRAM insuffisante";

/// Where the worker is on disk, writing it when absent or out of date.
pub fn ensure() -> Result<PathBuf> {
    let dir = Config::data_dir().join("worker");
    fs::create_dir_all(&dir).map_err(|e| Error::io(&dir, e))?;
    let path = dir.join(FILE_NAME);
    let current = fs::read_to_string(&path).ok();
    if current.as_deref() != Some(SOURCE) {
        fs::write(&path, SOURCE).map_err(|e| Error::io(&path, e))?;
    }
    Ok(path)
}

/// The reason in a worker's "MOTEUR MSST (<why>)" line, without the
/// parentheses; `None` for any other engine.
pub fn msst_reason(engine: &str) -> Option<&str> {
    let rest = engine.strip_prefix("MSST")?.trim();
    Some(
        rest.strip_prefix('(')
            .and_then(|r| r.strip_suffix(')'))
            .unwrap_or(rest),
    )
}

/// What the worker said, one line at a time.
enum Word {
    Ready,
    /// How far through the request, from 0 to 1.
    Fraction(f64),
    /// One input is done. The worker names it, but the caller sent the
    /// batch and already knows what it holds.
    Done,
    /// The request is done.
    Finished,
    /// The request failed, with the reason; the worker is still alive.
    Failed(String),
    /// A line of standard error worth the log: an element pymss ran out of
    /// device memory on, separated through MSST instead, or what a remote's
    /// omnifrog said (a model it fetched).
    Note(String),
    /// A remote's GPU is someone else's for now; nothing was loaded.
    Busy(String),
    /// Where a remote wants the inputs, and leaves the stems.
    Dir(String),
    /// How the worker cuts a followed element into blocks.
    Grid(Grid),
    /// The frames of a followed element one block's stems hold.
    Block {
        from: u64,
        to: u64,
    },
    /// Anything else the worker or MSST printed.
    Other(String),
}

/// How the worker cuts an element it follows: blocks of `step` frames, and
/// block k — unless it is the last — can be made once the input holds
/// `(k + 1) · step + ahead` frames. The last runs from `k · step` to the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub step: u64,
    pub ahead: u64,
}

impl Grid {
    /// What the input has to hold before block `k` can be asked for, unless
    /// it is the last.
    pub fn ready_at(self, k: u64) -> u64 {
        (k + 1) * self.step + self.ahead
    }

    /// How many blocks an input holding `held` frames can be cut into
    /// before its last one: those that can be made now.
    pub fn ready(self, held: u64) -> u64 {
        held.saturating_sub(self.ahead) / self.step.max(1)
    }

    /// How many blocks an element of `frames` frames is cut into: the plan
    /// the worker follows, said here only to count.
    pub fn blocks(self, frames: u64) -> u64 {
        self.ready(frames) + 1
    }
}

/// One block of a followed element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// The frames of the element its stems hold: `from == to` when the
    /// input did not hold enough for one.
    pub from: u64,
    pub to: u64,
    /// The element is done.
    pub last: bool,
    /// How long it took.
    pub took: Took,
}

/// How long a block took, by what it waited on: a local worker's is all
/// the request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Took {
    /// Carrying a remote what its inputs gained.
    pub send: Duration,
    /// The worker's answer, from the request to its end.
    pub run: Duration,
    /// A remote's stems coming back, and going from there.
    pub back: Duration,
}

/// A completed block, owned by the receiver until its stems are fetched.
/// Consecutive requests use different directories on the remote.
pub(crate) struct ReturnBlock {
    ssh: Ssh,
    there: String,
    inputs: Option<String>,
}

impl ReturnBlock {
    pub(crate) fn fetch(self, base: &str, here: &Path, need_rest: bool) -> Result<Duration> {
        let start = Instant::now();
        for suffix in [VOICE_SUFFIX, REST_SUFFIX] {
            if need_rest || suffix == VOICE_SUFFIX {
                let name = format!("{base}{suffix}");
                self.ssh
                    .download(&format!("{}/{name}", self.there), &here.join(name))?;
            }
        }
        let gone = std::iter::once(self.there)
            .chain(self.inputs)
            .map(|path| remote::quote(&path))
            .collect::<Vec<_>>();
        self.ssh.run(
            &format!("rm -rf -- {}", gone.join(" ")),
            remote::QUICK_TIMEOUT,
        )?;
        Ok(start.elapsed())
    }
}

/// What a block is asked of.
#[derive(Debug, Clone, Copy)]
pub struct Ask<'a> {
    /// The element's name: the stems are `<base>.voix.wav` and
    /// `<base>.sansvoix.wav` in `out_dir`.
    pub base: &'a str,
    pub out_dir: &'a Path,
    /// The rate the model is handed its samples at (the no-resample trick).
    pub rate: u32,
    /// Frames every input holds.
    pub held: u64,
    /// The inputs are whole: `held` is their length.
    pub whole: bool,
    /// One mono input, or two side by side.
    pub inputs: &'a [PathBuf],
}

/// A loaded model, fed one element at a time.
pub struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    words: Receiver<Word>,
    errors: Arc<Mutex<VecDeque<String>>>,
    pumps: Vec<JoinHandle<()>>,
    /// Optional amount of a growing input the worker can use early.
    prime_at: Option<u64>,
    /// The most device memory torch reserved during a request, in GiB.
    peak: Option<f64>,
    /// What standard error said during the requests that is worth the log,
    /// until [`Worker::take_notes`].
    notes: Vec<String>,
    /// Held for as long as the worker is: one separation at a time, and
    /// the scratch its temporary files are in. A remote's is taken on its
    /// own machine.
    _lock: Option<Lock>,
    /// What the messages call the process.
    program: String,
    /// What the worker said runs the model when pymss was asked: pymss, or
    /// MSST and why. `None` when it said nothing (MSST asked).
    engine: Option<String>,
    /// Set for a worker on another machine.
    remote: Option<Far>,
    /// Raised, the worker is killed wherever it is: another device made its
    /// pass first, or the step is over.
    stop: Option<Stop>,
    /// Beats as it advances: its connection's, for one on another machine.
    pulse: Pulse,
    /// The process was killed rather than left to end. Its streams may then
    /// stay open for a while — held by what it started, or by ssh's master
    /// connection — so the threads reading them are not waited for.
    killed: bool,
}

/// Why no word came.
enum Silence {
    /// Nothing for the time allowed.
    Quiet,
    /// The worker's output closed: it is gone.
    Gone,
    /// Its [`Stop`] was raised.
    Stopped,
}

/// A worker on another machine: how to reach it, and the directory there
/// the inputs go to and the stems come out of.
struct Far {
    ssh: Ssh,
    host: String,
    /// Which of the machine's two seats it has.
    seat: Seat,
    dir: Option<String>,
    /// The inputs of the elements it follows, as far as they were sent.
    sent: Vec<Sent>,
}

/// An input of a followed element, carried to the remote a block at a time.
struct Sent {
    /// Its path there.
    path: String,
    /// The bytes of it there.
    bytes: u64,
    /// Where its samples start: a header written again otherwise is sent
    /// again from the beginning.
    data_offset: u64,
}

impl Far {
    fn dir(&self) -> &str {
        self.dir.as_deref().unwrap_or_default()
    }

    /// Where the inputs of the followed element `base` are there. Named by
    /// their rank, not their name, which the extraction changes once it is
    /// done: the same file goes on growing there.
    fn inputs_of(&self, base: &str) -> String {
        format!("{}/in/{base}", self.dir())
    }

    /// Carry there what it does not have yet of `ask`'s inputs — their
    /// header, and up to the frames they are said to hold — and return
    /// their paths there.
    fn carry(&mut self, ask: &Ask) -> Result<Vec<String>> {
        let dir = self.inputs_of(ask.base);
        let mut there = Vec::with_capacity(ask.inputs.len());
        for (rank, input) in ask.inputs.iter().enumerate() {
            let to = format!("{dir}/{rank}.wav");
            let format = wav::read_header(input)?;
            let want = format.data_offset + ask.held * format.bytes_per_frame();
            // Taken out while it is sent: a transfer cut short leaves a file
            // there of an unknown length, sent again whole next time.
            let had = self
                .sent
                .iter()
                .position(|sent| sent.path == to)
                .map(|at| self.sent.swap_remove(at))
                .filter(|sent| sent.data_offset == format.data_offset)
                .map_or(0, |sent| sent.bytes);
            if want > had {
                self.ssh.send(input, had, want - had, &to)?;
            }
            self.sent.push(Sent {
                path: to.clone(),
                bytes: want.max(had),
                data_offset: format.data_offset,
            });
            there.push(to);
        }
        Ok(there)
    }

    /// Where block `k` of the whole element `base` leaves its stems there:
    /// one directory for the even blocks and one for the odd, so that a
    /// block's stems are fetched while the next one is written beside them.
    fn out_of(&self, base: &str, k: u64) -> String {
        format!("{}/out/{base}.{}", self.dir(), k % 2)
    }

    /// Nothing of the inputs of `base` is counted as there any more: they
    /// go, or are sent again from the beginning.
    fn unsend(&mut self, base: &str) {
        let inside = format!("{}/", self.inputs_of(base));
        self.sent.retain(|sent| !sent.path.starts_with(&inside));
    }

    /// The inputs of `base` go from there, and whatever stems of it are
    /// still there.
    fn forget(&mut self, base: &str) -> Result<()> {
        self.unsend(base);
        let gone = [
            self.inputs_of(base),
            self.out_of(base, 0),
            self.out_of(base, 1),
        ];
        let quoted: Vec<String> = gone.iter().map(|path| remote::quote(path)).collect();
        self.ssh
            .run(
                &format!("rm -rf -- {}", quoted.join(" ")),
                remote::QUICK_TIMEOUT,
            )
            .map(|_| ())
    }
}

/// An element to separate whole on another machine, a block at a time
/// ([`Worker::begin_in_blocks`]).
#[derive(Debug, Clone)]
pub struct Whole {
    /// What the worker calls it: its stems are `<base>.voix.wav` and
    /// `<base>.sansvoix.wav`.
    pub base: String,
    /// One mono input, or two side by side, whole.
    pub inputs: Vec<PathBuf>,
    /// Frames every input holds.
    pub frames: u64,
}

impl Whole {
    /// What its inputs have to hold for block `k` of `grid`: up to where
    /// that block can be made, and all of them for the last one.
    fn held(&self, grid: Grid, k: u64) -> u64 {
        if k + 1 < grid.blocks(self.frames) {
            grid.ready_at(k)
        } else {
            self.frames
        }
    }

    fn ask<'a>(&'a self, grid: Grid, k: u64, rate: u32, out_dir: &'a Path) -> Ask<'a> {
        Ask {
            base: &self.base,
            out_dir,
            rate,
            held: self.held(grid, k),
            whole: k + 1 == grid.blocks(self.frames),
            inputs: &self.inputs,
        }
    }
}

/// A `BLK` request: `ask`'s next block, its inputs `inputs` there, its stems
/// left in `out_dir` there.
fn blk(out_dir: &str, ask: &Ask, inputs: &[String]) -> String {
    let mut request = format!(
        "BLK\t{out_dir}\t{}\t{}\t{}\t{}",
        ask.base,
        ask.rate,
        ask.held,
        u8::from(ask.whole)
    );
    for input in inputs {
        request.push('\t');
        request.push_str(input);
    }
    request
}

/// An element a worker on another machine is making a block at a time:
/// what it is, and the paths there of what was sent of its next block.
pub struct Blocks {
    whole: Whole,
    rate: u32,
    grid: Grid,
    there: Vec<String>,
}

/// The last block of a whole element, made on another machine, its stems
/// still there: fetched while the worker makes the next element's first
/// block, so that its GPU waits for no transfer between the two.
pub struct Last {
    ssh: Ssh,
    base: String,
    /// Where its stems are there.
    there: String,
    /// Where the element's inputs are there.
    inputs: String,
    /// Frames its stems hold.
    frames: u64,
}

impl Last {
    /// Its stems, after the others in the element's `joined` stems (its
    /// voice, then the rest), which then hold all of it and are handed
    /// back; then everything of the element goes from there.
    pub fn fetch(self, joined: Joined) -> Result<Joined> {
        fetch(
            &self.ssh,
            &self.base,
            &self.there,
            joined,
            self.frames,
            &[self.inputs],
        )
    }

    /// Its stems are not wanted: everything of the element goes from there,
    /// if the connection still serves (another machine made it first, and
    /// may have stopped this one's transfers).
    pub fn drop_there(self) {
        let gone = [self.there, self.inputs].map(|path| remote::quote(&path));
        let _ = self.ssh.run(
            &format!("rm -rf -- {}", gone.join(" ")),
            remote::QUICK_TIMEOUT,
        );
    }
}

/// An element's stems, joined here as its blocks come back from another
/// machine: its voice, then the rest.
pub struct Joined {
    pub voice: wav::Joiner,
    /// Only the original needs the music and effects.
    pub rest: Option<wav::Joiner>,
}

/// The stems of `base` in `there`, on the machine `ssh` reaches, after
/// what `joined` holds, `frames` frames each: streamed straight in, so that
/// nothing of them is written here but the joined stems — a disk that
/// slows down under a run's writes would otherwise take every block twice.
/// Then `there` goes, with `also`.
fn fetch(
    ssh: &Ssh,
    base: &str,
    there: &str,
    joined: Joined,
    frames: u64,
    also: &[String],
) -> Result<Joined> {
    let Joined { voice, rest } = joined;
    let voice = fetch_into(ssh, &format!("{there}/{base}{VOICE_SUFFIX}"), voice, frames)?;
    let rest = rest
        .map(|rest| fetch_into(ssh, &format!("{there}/{base}{REST_SUFFIX}"), rest, frames))
        .transpose()?;
    let gone: Vec<String> = std::iter::once(there)
        .chain(also.iter().map(String::as_str))
        .map(remote::quote)
        .collect();
    ssh.run(
        &format!("rm -rf -- {}", gone.join(" ")),
        remote::QUICK_TIMEOUT,
    )?;
    Ok(Joined { voice, rest })
}

/// The stem at `path` there, after what `joiner` holds, which it hands back:
/// `frames` more, or it fails.
fn fetch_into(ssh: &Ssh, path: &str, mut joiner: wav::Joiner, frames: u64) -> Result<wav::Joiner> {
    let block = PathBuf::from(path);
    let (joiner, added) = ssh.stream(path, move |stream| {
        let added = joiner.append_stream(stream, &block)?;
        Ok((joiner, added))
    })?;
    if added != frames {
        return Err(Error::msg(format!(
            "{path}: {added} frames, where its block holds {frames}"
        )));
    }
    Ok(joiner)
}

/// How a worker on another machine started.
pub enum Started {
    Ready(Box<Worker>),
    /// Its GPU is someone else's for now, or another run's: the reason.
    Busy(String),
}

/// The command that starts the worker on `model`, in its persistent mode,
/// with `inference`'s settings; its streams are the caller's to set.
///
/// With `idle_below_gib` (a remote's worker), the worker first reads how much
/// of its device's memory other programs hold, and answers `BUSY <why>` and
/// exits, having loaded nothing, when that is as much or more.
///
/// Refused under a ROCm override the card cannot run, the first copy to
/// which resets the GPU and the desktop with it: here, so that a run on
/// this machine and another machine's pass ([`crate::remote::serve`]) are
/// both refused before Python starts.
pub fn command(
    config: &Config,
    model: &Model,
    local: &Local,
    inference: Inference,
    idle_below_gib: Option<f64>,
) -> Result<Command> {
    if let Some(why) = crate::rocm::check().and_then(|report| report.broken) {
        return Err(Error::msg(format!("the inference is not started: {why}")));
    }
    let script = ensure()?;
    let python = config.python();
    if !python.is_file() {
        return Err(Error::msg(format!(
            "{}: no Python for the inference; run `omnifrog setup`",
            python.display()
        )));
    }
    let msst = config.msst_dir();
    if !msst.join("inference.py").is_file() {
        return Err(Error::msg(format!(
            "{}: no MSST checkout; run `omnifrog setup`",
            msst.display()
        )));
    }
    let mut command = crate::run::command(&python);
    command
        .arg(&script)
        .arg(&msst)
        .arg(&local.config)
        .arg(&local.checkpoint)
        .arg(&model.model_type)
        .arg(model.bigshifts.to_string())
        .arg(if model.tta { "1" } else { "0" })
        .arg(match &local.module {
            Some(module) => module.as_os_str(),
            None => "-".as_ref(),
        });
    if model.overlap > 0 {
        // Optional, between the module and the mode: the worker applies
        // it as it loads the config, which stays as downloaded.
        command.arg(format!("overlap={}", model.overlap));
    }
    if inference.engine == Engine::Pymss {
        // pymss on the same files, the windows overlapping by this share;
        // the worker falls back to MSST when it cannot.
        command.arg(format!("pymss={}", inference.overlap.min(90)));
        command.arg(format!("bloc={}", inference.block_seconds.max(1)));
    }
    // The configuration's batch, else the catalogue's, else the author's.
    let batch = match inference.batch_size {
        0 => model.batch,
        asked => asked,
    };
    if batch > 0 {
        command.arg(format!("batch={batch}"));
    }
    if let Some(idle) = idle_below_gib.filter(|&idle| idle > 0.0) {
        command.arg(format!("idle={idle}"));
    }
    command
        .arg("--serveur")
        // Python decodes a pipe in the code page on Windows, which
        // would mangle any path with an accent in it.
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1");
    Ok(command)
}

impl Worker {
    /// Start a worker on `model` and wait until the checkpoint is on the
    /// device. The model's files are expected to be present; `separate`
    /// fetches them for the caller that has not.
    pub fn start(
        config: &Config,
        model: &Model,
        local: &Local,
        progress: Progress,
    ) -> Result<Self> {
        Self::start_under(config, model, local, progress, None, None)
    }

    /// [`Worker::start`], the worker killed whenever `stop` is raised —
    /// while it loads, or under a request. `beside` is the lock another
    /// worker of this run holds, which this one shares; it takes it
    /// otherwise.
    pub fn start_under(
        config: &Config,
        model: &Model,
        local: &Local,
        progress: Progress,
        stop: Option<Stop>,
        beside: Option<&Lock>,
    ) -> Result<Self> {
        // What is off without endangering the card; an override it cannot
        // run is refused by `command`.
        if let Some(report) = crate::rocm::check() {
            for warning in report.warnings {
                progress(Event::message(format!("warning: {warning}")));
            }
        }
        let lock = match beside {
            Some(held) => held.share(),
            None => Lock::take(&config.work_dir())?,
        };
        let command = command(config, model, local, config.inference, None)?;
        progress(Event::message(format!(
            "loading {} on the inference device ({})",
            model.name,
            config.inference.describe()
        )));
        let program = config.python().display().to_string();
        Self::start_here(command, program, lock, stop, progress)
    }

    /// The worker `command` starts on this machine under `lock`, its
    /// temporary files in the lock's scratch; once it is ready.
    pub(crate) fn start_here(
        mut command: Command,
        program: String,
        lock: Lock,
        stop: Option<Stop>,
        progress: Progress,
    ) -> Result<Self> {
        lock.give_scratch(&mut command);
        let mut worker = Self::spawn(command, program, Some(lock), None, stop)?;
        match worker.wait_ready(progress)? {
            None => Ok(worker),
            Some(why) => Err(Error::msg(why)),
        }
    }

    /// Start a worker on `model` on another machine, with this machine's
    /// `inference` settings, so that a stem comes out the same wherever it
    /// was made. The model is fetched there if it has to be. The worker is
    /// stopped by `ssh`'s [`Stop`], as its transfers are.
    ///
    /// `beside` is the seat another worker of this run has there, if one
    /// does: this one takes the other seat, and does not count that
    /// worker's device memory as another program's (see [`remote`]).
    pub fn start_remote(
        remote: &Remote,
        ssh: &Ssh,
        model: &Model,
        inference: Inference,
        progress: Progress,
        beside: Option<Seat>,
    ) -> Result<Started> {
        let json = |value: std::result::Result<String, serde_json::Error>| {
            value.map_err(|e| Error::msg(format!("the request for {}: {e}", remote.host)))
        };
        // Both extraction followers and whole passes come through here.
        let inference = remote.inference(inference);
        // The remote gives this run's worker whichever seat is free there,
        // and none while another run has either.
        let line = format!(
            "{} remote-worker {} {} {} --run {}",
            remote.command,
            remote::quote(&json(serde_json::to_string(model))?),
            remote::quote(&json(serde_json::to_string(&inference))?),
            if beside.is_some() {
                0.0
            } else {
                remote.idle_below_gib
            },
            remote::quote(remote::run_id())
        );
        progress(Event::message(format!(
            "loading {} on {} ({})",
            model.name,
            remote.host,
            inference.describe()
        )));
        let far = Far {
            ssh: ssh.clone(),
            host: remote.host.clone(),
            seat: Seat::First,
            dir: None,
            sent: Vec::new(),
        };
        let program = format!("omnifrog on {}", remote.host);
        let stop = Some(ssh.stop().clone());
        let mut worker = Self::spawn(ssh.command(&line), program, None, Some(far), stop)?;
        match worker.wait_ready(progress)? {
            Some(why) => Ok(Started::Busy(why)),
            None if worker.remote.as_ref().is_some_and(|far| far.dir.is_some()) => {
                if let Some(far) = &mut worker.remote {
                    far.seat = remote::seat_of(far.dir());
                }
                Ok(Started::Ready(Box::new(worker)))
            }
            None => Err(worker.died("the remote did not say where its files go")),
        }
    }

    /// The process, its streams read by two threads; not ready yet.
    fn spawn(
        mut command: Command,
        program: String,
        lock: Option<Lock>,
        remote: Option<Far>,
        stop: Option<Stop>,
    ) -> Result<Self> {
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().map_err(|e| Error::Command {
            program: program.clone(),
            status: "could not start".into(),
            detail: e.to_string(),
        })?;
        let (sender, words) = channel();
        let errors = Arc::new(Mutex::new(VecDeque::with_capacity(TAIL)));
        let mut pumps = Vec::new();
        let stdout = child.stdout.take().expect("stdout was piped");
        let notes = sender.clone();
        pumps.push(std::thread::spawn(move || {
            for line in BufReader::new(stdout)
                .lines()
                .map_while(std::result::Result::ok)
            {
                if sender.send(word(&line)).is_err() {
                    break;
                }
            }
        }));
        let stderr = child.stderr.take().expect("stderr was piped");
        let tail = Arc::clone(&errors);
        pumps.push(std::thread::spawn(move || {
            for line in BufReader::new(stderr)
                .lines()
                .map_while(std::result::Result::ok)
            {
                let line = line.trim_end().to_string();
                if line.is_empty() {
                    continue;
                }
                if line.starts_with(FALLBACK) {
                    let _ = notes.send(Word::Note(line.clone()));
                } else if let Some(said) = line.strip_prefix(remote::SAYS) {
                    let _ = notes.send(Word::Note(said.trim().to_string()));
                }
                let mut tail = tail.lock().expect("the tail is never poisoned");
                if tail.len() == TAIL {
                    tail.pop_front();
                }
                tail.push_back(line);
            }
        }));
        let stdin = child.stdin.take();
        let pulse = remote
            .as_ref()
            .map(|far| far.ssh.pulse().clone())
            .unwrap_or_default();
        Ok(Self {
            child,
            stdin,
            words,
            errors,
            pumps,
            peak: None,
            prime_at: None,
            notes: Vec::new(),
            _lock: lock,
            program,
            remote,
            stop,
            pulse,
            killed: false,
            engine: None,
        })
    }

    /// Whether this worker was told to stop.
    pub fn stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(Stop::raised)
    }

    /// When it last advanced or, on another machine, a transfer moved.
    pub(crate) fn pulse(&self) -> &Pulse {
        &self.pulse
    }

    /// The next word, waiting up to `limit` for it, and no longer than the
    /// next look at the stop.
    fn next(&self, limit: Duration) -> std::result::Result<Word, Silence> {
        let Some(stop) = &self.stop else {
            return self.words.recv_timeout(limit).map_err(|e| match e {
                RecvTimeoutError::Timeout => Silence::Quiet,
                RecvTimeoutError::Disconnected => Silence::Gone,
            });
        };
        let start = std::time::Instant::now();
        loop {
            if stop.raised() {
                return Err(Silence::Stopped);
            }
            let left = limit.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(Silence::Quiet);
            }
            match self.words.recv_timeout(left.min(TICK)) {
                Ok(word) => return Ok(word),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(Silence::Gone),
            }
        }
    }

    /// Until the checkpoint is on the device; `Some` is a remote that
    /// declined, with its reason.
    fn wait_ready(&mut self, progress: Progress) -> Result<Option<String>> {
        loop {
            match self.next(READY_TIMEOUT) {
                Ok(Word::Ready) => return Ok(None),
                Ok(Word::Busy(why)) => return Ok(Some(why)),
                Ok(Word::Dir(dir)) => {
                    if let Some(far) = &mut self.remote {
                        far.dir = Some(dir);
                    }
                }
                Ok(Word::Note(said)) => progress(Event::message(format!("  {said}"))),
                // MSST prints the device it settled on, which is the one
                // thing worth seeing before an hour of inference.
                Ok(Word::Other(line)) => {
                    // The device, and a catalogue overlap or a configuration's
                    // batch replacing the published one.
                    if line.starts_with("Using device")
                        || line.starts_with("num_overlap")
                        || line.starts_with("batch_size")
                    {
                        progress(Event::message(format!("  {}", line.trim())));
                    }
                    // With pymss asked: which engine really runs, and why not
                    // pymss when it falls back (the detail is on standard error).
                    if let Some(engine) = line.strip_prefix("MOTEUR ") {
                        progress(Event::message(format!("  engine: {}", engine.trim())));
                        self.engine = Some(engine.trim().to_string());
                    }
                }
                Ok(_) => {}
                Err(Silence::Quiet) => {
                    return Err(self.died("the model did not load within twenty minutes"));
                }
                Err(Silence::Gone) => {
                    return Err(self.died("the worker stopped before the model was loaded"));
                }
                Err(Silence::Stopped) => return Err(self.died(STOPPED)),
            }
        }
    }

    /// Separate `inputs` into `out_dir`, where each one leaves
    /// `<name>.voix.wav` and `<name>.sansvoix.wav`. `progress` is called
    /// with the fraction of the request done.
    pub fn separate(
        &mut self,
        inputs: &[PathBuf],
        out_dir: &Path,
        fraction: impl FnMut(f64),
    ) -> Result<Vec<Stems>> {
        self.separate_for(inputs, out_dir, true, fraction)
    }

    /// The dub consumes only the voice. Leave its other stem on the
    /// remote for cleanup without ever bringing it across the network.
    pub(crate) fn separate_for(
        &mut self,
        inputs: &[PathBuf],
        out_dir: &Path,
        need_rest: bool,
        mut fraction: impl FnMut(f64),
    ) -> Result<Vec<Stems>> {
        // Told to stop before it began: nothing to kill, the worker can
        // serve the next request.
        if self.stopped() {
            return Err(Error::msg(STOPPED));
        }
        fs::create_dir_all(out_dir).map_err(|e| Error::io(out_dir, e))?;
        // Here, the paths as they are; there, each input is carried to the
        // remote's directory first.
        let (request_dir, request_inputs) = match &self.remote {
            None => (
                out_dir.to_string_lossy().into_owned(),
                inputs
                    .iter()
                    .map(|input| input.to_string_lossy().into_owned())
                    .collect::<Vec<_>>(),
            ),
            Some(far) => {
                let dir = far.dir.as_deref().unwrap_or_default();
                let mut sent = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let name = input
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let to = format!("{dir}/in/{name}");
                    far.ssh.upload(input, &to)?;
                    sent.push(to);
                }
                (format!("{dir}/out"), sent)
            }
        };
        let mut request = String::from("SEP\t");
        request.push_str(&request_dir);
        for input in &request_inputs {
            request.push('\t');
            request.push_str(input);
        }
        self.request(&request, |word| {
            if let Word::Fraction(f) = word {
                fraction(f.clamp(0.0, 1.0));
            }
        })?;
        let bases: Vec<String> = inputs
            .iter()
            .map(|input| {
                input
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            })
            .collect();
        if let Some(far) = &self.remote {
            // The stems come back, then everything of the request goes
            // from the remote's disk: the next one starts on an empty one.
            let dir = far.dir.as_deref().unwrap_or_default();
            let mut gone = request_inputs.clone();
            for base in &bases {
                for suffix in [VOICE_SUFFIX, REST_SUFFIX] {
                    let there = format!("{dir}/out/{base}{suffix}");
                    if need_rest || suffix == VOICE_SUFFIX {
                        far.ssh
                            .download(&there, &out_dir.join(format!("{base}{suffix}")))?;
                    }
                    gone.push(there);
                }
            }
            let quoted: Vec<String> = gone.iter().map(|path| remote::quote(path)).collect();
            far.ssh.run(
                &format!("rm -f -- {}", quoted.join(" ")),
                remote::QUICK_TIMEOUT,
            )?;
        }
        bases
            .iter()
            .map(|base| {
                let stems = Stems {
                    voice: out_dir.join(format!("{base}{VOICE_SUFFIX}")),
                    rest: out_dir.join(format!("{base}{REST_SUFFIX}")),
                };
                if !stems.voice.is_file() || (need_rest && !stems.rest.is_file()) {
                    return Err(Error::msg(format!(
                        "the separation of `{base}` left no stems in {}",
                        out_dir.display()
                    )));
                }
                Ok(stems)
            })
            .collect()
    }

    /// Send one request and read the worker's words until its `FIN`. `on`
    /// is handed every word about the request itself (fractions, `OK`,
    /// `GRID`, `BLK`); the device's peak and the notes are kept here. The
    /// worker is given an hour between two words, and killed when its stop
    /// is raised, whatever the request.
    fn request(&mut self, line: &str, on: impl FnMut(Word)) -> Result<()> {
        self.send(line)?;
        self.answer(on)
    }

    /// Send one request, without waiting for the worker's answer: whatever
    /// is done before [`Worker::answer`] is done while the worker works.
    fn send(&mut self, line: &str) -> Result<()> {
        // Told to stop before it began: nothing to kill, the worker can
        // serve the next request.
        if self.stopped() {
            return Err(Error::msg(STOPPED));
        }
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| Error::msg("the worker's input is closed"))?;
        if stdin.write_all(line.as_bytes()).is_err()
            || stdin.write_all(b"\n").is_err()
            || stdin.flush().is_err()
        {
            return Err(self.died("the worker stopped before the request was sent"));
        }
        Ok(())
    }

    /// The worker's words about the request it was sent, until its `FIN`
    /// (see [`Worker::request`]).
    fn answer(&mut self, mut on: impl FnMut(Word)) -> Result<()> {
        // How far into this request it said it was: saying the same again
        // is no advance, and less than before is a separation begun again.
        let mut said = None;
        loop {
            let word = self.next(QUIET_TIMEOUT);
            match &word {
                Ok(Word::Fraction(f)) if said != Some(*f) => {
                    said = Some(*f);
                    self.pulse.beat();
                }
                Ok(Word::Finished) => self.pulse.beat(),
                _ => {}
            }
            match word {
                Ok(Word::Finished) => return Ok(()),
                Ok(Word::Other(line)) => {
                    if let Some(frames) = line.strip_prefix("PRIME ") {
                        self.prime_at = frames.trim().parse().ok();
                    }
                    if let Some(peak) = line
                        .strip_prefix("VRAM ")
                        .and_then(|v| v.trim().parse::<f64>().ok())
                    {
                        self.peak = Some(self.peak.map_or(peak, |p| p.max(peak)));
                    }
                }
                Ok(Word::Note(line)) => self.notes.push(line),
                Ok(Word::Failed(why)) => {
                    return Err(Error::msg(format!("the separation failed: {why}")));
                }
                Ok(word) => on(word),
                Err(Silence::Quiet) => {
                    return Err(self.died("the worker went an hour without a word"));
                }
                Err(Silence::Gone) => {
                    return Err(self.died("the worker stopped during the separation"));
                }
                Err(Silence::Stopped) => return Err(self.died(STOPPED)),
            }
        }
    }

    /// How this worker cuts an element it follows, at `rate`. An error is
    /// a worker that cannot follow one: MSST, which separates whole
    /// elements only, or a worker on a CPU, where following would take the
    /// cores the extraction decodes on.
    pub fn grid(&mut self, rate: u32) -> Result<Grid> {
        self.prime_at = None;
        let mut grid = None;
        self.request(&format!("GRID\t{rate}"), |word| {
            if let Word::Grid(said) = word {
                grid = Some(said);
            }
        })?;
        grid.filter(|grid| grid.step > 0)
            .ok_or_else(|| Error::msg("the worker did not say how it cuts an element"))
    }

    pub(crate) fn prime_at(&self) -> Option<u64> {
        self.prime_at.filter(|&frames| frames > 0)
    }

    /// Cache an interior prefix only. The first regular BLK still starts
    /// at zero. A failure disables this optional path on this worker.
    pub(crate) fn prime(&mut self, ask: &Ask) -> Result<()> {
        self.prime_at = None;
        let [input] = ask.inputs else {
            return Err(Error::msg("a first block prefix needs one input"));
        };
        let path = match &mut self.remote {
            Some(far) => far.carry(ask)?.remove(0),
            None => input.to_string_lossy().into_owned(),
        };
        let request = format!("PRIME\t{}\t{}\t{}\t{path}", ask.base, ask.rate, ask.held);
        self.request(&request, |_| {})?;
        self.prime_at = Some(ask.held);
        Ok(())
    }

    /// The next block of a followed element, if its inputs hold enough for
    /// one; `fraction` is how far into the block the worker is. A remote is
    /// sent first what its inputs gained since the last block, and its
    /// stems come back into `out_dir`.
    pub fn block(&mut self, ask: &Ask, fraction: impl FnMut(f64)) -> Result<Block> {
        let (mut block, transfer) = self.produce(ask, 0, fraction)?;
        if let Some(transfer) = transfer {
            block.took.back = transfer.fetch(ask.base, ask.out_dir, true)?;
        }
        Ok(block)
    }

    /// The caller can start block k+1 while fetching k, but must have
    /// fetched k before starting k+2.
    pub(crate) fn produce(
        &mut self,
        ask: &Ask,
        k: u64,
        mut fraction: impl FnMut(f64),
    ) -> Result<(Block, Option<ReturnBlock>)> {
        fs::create_dir_all(ask.out_dir).map_err(|e| Error::io(ask.out_dir, e))?;
        let mut took = Took::default();
        let at = Instant::now();
        let (out_dir, inputs) = match &mut self.remote {
            None => (
                ask.out_dir.to_string_lossy().into_owned(),
                ask.inputs
                    .iter()
                    .map(|input| input.to_string_lossy().into_owned())
                    .collect::<Vec<_>>(),
            ),
            Some(far) => (far.out_of(ask.base, k), far.carry(ask)?),
        };
        let request = blk(&out_dir, ask, &inputs);
        if self.remote.is_some() {
            took.send = at.elapsed();
        }
        let at = Instant::now();
        let (mut span, mut last) = (None, false);
        self.request(&request, |word| match word {
            Word::Fraction(f) => fraction(f.clamp(0.0, 1.0)),
            Word::Block { from, to } => span = Some((from, to)),
            Word::Done => last = true,
            _ => {}
        })?;
        took.run = at.elapsed();
        let (from, to) = span.ok_or_else(|| {
            Error::msg(format!("the worker said nothing of {}'s block", ask.base))
        })?;
        if to < from || to > ask.held || (last && to != ask.held) {
            return Err(Error::msg(format!(
                "{}: a block of frames {from} to {to}, out of inputs holding {}",
                ask.base, ask.held
            )));
        }
        let transfer = self.remote.as_mut().filter(|_| to > from).map(|far| {
            let inputs = last.then(|| {
                far.unsend(ask.base);
                far.inputs_of(ask.base)
            });
            ReturnBlock {
                ssh: far.ssh.clone(),
                there: out_dir,
                inputs,
            }
        });
        Ok((
            Block {
                from,
                to,
                last,
                took,
            },
            transfer,
        ))
    }

    /// Forget a followed element: what the worker kept of it goes, and on a
    /// remote what it was sent of it.
    pub fn forget(&mut self, base: &str) -> Result<()> {
        let dropped = self.request(&format!("DROP\t{base}"), |_| {});
        if let Some(far) = &mut self.remote {
            far.forget(base)?;
        }
        dropped
    }

    /// Begin `whole` on another machine a block at a time, cut and faded by
    /// the plan an element followed during the extraction is (`GRID`,
    /// `BLK`): the same stems as one `SEP` of it. Its first block's input
    /// goes there — unless it was sent ahead — and the worker is asked for
    /// that block, which it makes while the caller does something else (the
    /// pass before's [`Last`]); [`Worker::run_blocks`] goes on from there.
    pub fn begin_in_blocks(&mut self, whole: Whole, rate: u32, grid: Grid) -> Result<Blocks> {
        let far = self.far()?;
        let first = whole.ask(grid, 0, rate, Path::new(""));
        let there = far.carry(&first)?;
        let line = blk(&far.out_of(&whole.base, 0), &first, &there);
        self.send(&line)?;
        Ok(Blocks {
            whole,
            rate,
            grid,
            there,
        })
    }

    /// The rest of an element [begun](Worker::begin_in_blocks): while the
    /// worker makes block k, block k − 1's stems come back, straight into
    /// the element's `joined` stems, and the input of block k + 1 goes
    /// there, so the transfers cost the pass nothing but its first block's
    /// input and its last block's stems. `fraction` is how far through the
    /// element the worker is. Returns once the worker made the last block,
    /// with the stems joined up to the block before: the last one's are
    /// still there ([`Last`]), for the caller to fetch while the worker goes
    /// on with the next element.
    ///
    /// `ahead` is asked once, as soon as all of this element's input is
    /// there, for the element likely to be next: the input of its first
    /// block goes there too, so the next pass waits for none of its own.
    /// It stays there until that element is separated or
    /// [recalled](Worker::recall); a transfer of it that fails is left for
    /// that element's own blocks to make again.
    ///
    /// An error leaves the worker idle and alive when it can: a transfer
    /// that fails under a block waits for the worker's answer. What it holds
    /// of the element then is [forgotten](Worker::forget) by the caller, and
    /// the joined stems, half made, are gone.
    pub fn run_blocks(
        &mut self,
        blocks: Blocks,
        mut joined: Joined,
        mut fraction: impl FnMut(f64),
        ahead: impl FnOnce() -> Option<Whole>,
    ) -> Result<(Last, Joined)> {
        let Blocks {
            whole,
            rate,
            grid,
            mut there,
        } = blocks;
        // A remote's request names no directory here.
        let here = Path::new("");
        let count = grid.blocks(whole.frames);
        let mut ahead = Some(ahead);
        let (mut written, mut made) = (0, 0);
        for k in 0..count {
            // While block k is made over there; block k − 1 made `made`
            // frames.
            let during = (|| -> Result<Joined> {
                let mut joined = joined;
                if k > 0 {
                    joined = self.fetch(&whole.base, k - 1, joined, made)?;
                }
                let far = self.far()?;
                if k + 1 < count {
                    there = far.carry(&whole.ask(grid, k + 1, rate, here))?;
                }
                // All of this element's input is there from now on.
                if k + 2 >= count
                    && let Some(next) = ahead.take().and_then(|ahead| ahead())
                {
                    let _ = far.carry(&next.ask(grid, 0, rate, here));
                }
                Ok(joined)
            })();
            // Read whatever went wrong meanwhile: the worker is idle again
            // once it answered, its block made or not.
            let (mut span, mut last) = (None, false);
            let answered = self.answer(|word| match word {
                Word::Fraction(f) => fraction((k as f64 + f.clamp(0.0, 1.0)) / count as f64),
                Word::Block { from, to } => span = Some((from, to)),
                Word::Done => last = true,
                _ => {}
            });
            joined = during?;
            answered?;
            let (from, to) = span.ok_or_else(|| {
                Error::msg(format!("the worker said nothing of {}'s block", whole.base))
            })?;
            let held = whole.held(grid, k);
            if from != written || to <= from || to > held || last != (k + 1 == count) {
                return Err(Error::msg(format!(
                    "{}: block {} of {count}, frames {from} to {to}{}, where {written} of its {} \
                     frames were made",
                    whole.base,
                    k + 1,
                    if last { " and the last" } else { "" },
                    whole.frames
                )));
            }
            (written, made) = (to, to - from);
            // A completed block counts as progress even on workers which
            // do not report inference fractions within each block.
            fraction((k + 1) as f64 / count as f64);
            if k + 1 < count {
                let far = self.far()?;
                let line = blk(
                    &far.out_of(&whole.base, k + 1),
                    &whole.ask(grid, k + 1, rate, here),
                    &there,
                );
                self.send(&line)?;
            }
        }
        if written != whole.frames {
            return Err(Error::msg(format!(
                "{}: {written} of its {} frames made",
                whole.base, whole.frames
            )));
        }
        // Its input has served: it goes with the last block's stems.
        let far = self.far()?;
        far.unsend(&whole.base);
        let last = Last {
            ssh: far.ssh.clone(),
            there: far.out_of(&whole.base, count - 1),
            inputs: far.inputs_of(&whole.base),
            frames: made,
            base: whole.base,
        };
        Ok((last, joined))
    }

    /// Block `k`'s stems of the whole element `base`, `frames` frames, from
    /// there after what `joined` holds, and gone from there.
    fn fetch(&mut self, base: &str, k: u64, joined: Joined, frames: u64) -> Result<Joined> {
        let far = self.far()?;
        fetch(&far.ssh, base, &far.out_of(base, k), joined, frames, &[])
    }

    fn far(&mut self) -> Result<&mut Far> {
        self.remote
            .as_mut()
            .ok_or_else(|| Error::msg("not a worker on another machine"))
    }

    /// What was sent there of `base` goes, and nothing else: the input of
    /// an element sent ahead of its pass, which another machine took.
    pub fn recall(&mut self, base: &str) -> Result<()> {
        match &mut self.remote {
            Some(far) => far.forget(base),
            None => Ok(()),
        }
    }

    /// From now on, `stop` is what kills this worker, and a remote's
    /// transfers: a worker handed from one step to the next answers to the
    /// step it serves.
    pub fn set_stop(&mut self, stop: Option<Stop>) {
        if let (Some(far), Some(stop)) = (&mut self.remote, &stop) {
            far.ssh = far.ssh.clone().stopped_by(stop.clone());
        }
        self.stop = stop;
    }

    /// A worker started by `command`, which speaks the protocol: the tests'
    /// stand-in for the inference.
    #[cfg(test)]
    pub(crate) fn start_command(
        command: Command,
        stop: Option<Stop>,
        progress: Progress,
    ) -> Result<Self> {
        let mut worker = Self::spawn(command, "a mock worker".into(), None, None, stop)?;
        match worker.wait_ready(progress)? {
            None => Ok(worker),
            Some(why) => Err(Error::msg(why)),
        }
    }

    /// The tests' worker, holding `lock` as a worker of this machine does.
    #[cfg(test)]
    pub(crate) fn holding(mut self, lock: Lock) -> Self {
        self._lock = Some(lock);
        self
    }

    /// The tests' worker, killed as a GPU reset kills one: its process
    /// gone, what holds it still there.
    #[cfg(test)]
    pub(crate) fn kill_now(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// What standard error said during the requests so far that belongs in
    /// the log, as the worker wrote it; emptied by the call. Standard error
    /// is a pipe of its own, so a line written just before `FIN` can come
    /// with the next request.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// Whether the worker's process is still running.
    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// The most device memory torch reserved during any request so far, in
    /// GiB; `None` on a CPU or before the first request.
    pub fn device_peak(&self) -> Option<f64> {
        self.peak
    }

    /// Why MSST runs the model although pymss was asked, as the worker said
    /// it when it loaded; `None` when pymss runs it, or MSST was asked.
    pub fn msst_instead(&self) -> Option<&str> {
        msst_reason(self.engine.as_deref()?)
    }

    /// The machine a remote worker runs on; `None` here.
    pub fn host(&self) -> Option<&str> {
        self.remote.as_ref().map(|far| far.host.as_str())
    }

    /// The seat a remote worker has there; `None` here.
    pub fn seat(&self) -> Option<Seat> {
        self.remote.as_ref().map(|far| far.seat)
    }

    /// The lock this worker holds on this machine, for another worker of
    /// the run to share; `None` for a remote's, or the tests' mock.
    pub fn lock(&self) -> Option<Lock> {
        self._lock.as_ref().map(Lock::share)
    }

    /// The error a dead worker leaves, with the last it said.
    fn died(&mut self, what: &str) -> Error {
        // The input closed too: over there, the end of it is what tells
        // the remote's omnifrog to let its worker go.
        self.stdin = None;
        let _ = self.child.kill();
        self.killed = true;
        let status = self.child.wait().ok();
        let tail = self
            .errors
            .lock()
            .expect("the tail is never poisoned")
            .iter()
            .rev()
            .take(6)
            .rev()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        Error::Command {
            program: self.program.clone(),
            status: status
                .map(|s| s.to_string())
                .unwrap_or_else(|| "no status".into()),
            detail: if tail.is_empty() {
                what.to_string()
            } else {
                format!("{what}\n{tail}")
            },
        }
    }
}

impl Drop for Worker {
    /// `QUIT` first, which lets torch release the device, then the axe.
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.write_all(b"QUIT\n");
            let _ = stdin.flush();
        }
        let deadline = std::time::Instant::now() + QUIT_TIMEOUT;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    self.killed = true;
                    break;
                }
            }
        }
        // Killed, the streams close when whatever still holds them lets
        // go; the threads end then, on their own.
        if !self.killed {
            for pump in self.pumps.drain(..) {
                let _ = pump.join();
            }
        }
        // The process is gone: the lock goes next, as the fields are
        // dropped, and its scratch with its last share.
    }
}

/// The two files a separated input leaves, at the model's rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Stems {
    /// The dialogue.
    pub voice: PathBuf,
    /// Everything else, summed: music and effects.
    pub rest: PathBuf,
}

fn word(line: &str) -> Word {
    let line = line.trim_end();
    if line == "PRET" {
        Word::Ready
    } else if line == "FIN" {
        Word::Finished
    } else if let Some(why) = line.strip_prefix("ERR ") {
        Word::Failed(why.to_string())
    } else if let Some(why) = line.strip_prefix("BUSY ") {
        Word::Busy(why.to_string())
    } else if let Some(dir) = line.strip_prefix("DIR ") {
        Word::Dir(dir.to_string())
    } else if line.starts_with("OK ") {
        Word::Done
    } else if let Some(grid) = line.strip_prefix("GRID ").and_then(|rest| {
        let (step, ahead) = rest.trim().split_once(' ')?;
        Some(Grid {
            step: step.parse().ok()?,
            ahead: ahead.trim().parse().ok()?,
        })
    }) {
        Word::Grid(grid)
    } else if let Some((from, to)) = line.strip_prefix("BLK ").and_then(|rest| {
        // The base comes first and may hold anything; the two numbers end
        // the line.
        let mut fields = rest.rsplitn(3, ' ');
        let to = fields.next()?.parse().ok()?;
        let from = fields.next()?.parse().ok()?;
        fields.next()?;
        Some((from, to))
    }) {
        Word::Block { from, to }
    } else if let Some(value) = line.strip_prefix("GLOB ") {
        match value.trim().parse() {
            Ok(fraction) => Word::Fraction(fraction),
            Err(_) => Word::Other(line.to_string()),
        }
    } else {
        Word::Other(line.to_string())
    }
}

/// One separation at a time on this machine.
///
/// Two of them sharing a GPU is how the driver is made to panic and the
/// session to freeze — seen on this hardware — so the second run is told
/// to wait rather than being allowed to try.
///
/// The lock is the operating system's, on a file in the working directory:
/// `flock` on Unix, `LockFileEx` on Windows (see [`lock`]). The system drops it when the
/// process that holds it ends, however it ends, so a run that crashed never
/// leaves the next one locked out — which a file that merely exists would,
/// and which no check of a process id can rule out once ids are reused. The
/// file itself stays; it holds the id of the last run that took it, for the
/// message a second run gets.
///
/// A run's own workers share it ([`Lock::share`]): the extraction follows
/// the original and the dub with one worker each, and they never separate
/// at the same time (see `separate`'s follower). Nothing shares it
/// implicitly: a second take in the same process is refused like any
/// other.
///
/// Each lock file has a scratch beside it, `.separating.tmp` beside
/// `.separating.lock`: the temporary directory of the workers under it
/// ([`Lock::give_scratch`]). The system's can be a tmpfs with a quota per
/// user, which ROCm's compiler filled once, mid-run, writing its kernels
/// there. Whoever holds a lock is the only one to use its scratch, so
/// whatever is in it when the lock is taken was left by a run that did not
/// end its own way, and is cleared; the scratch goes when the lock's last
/// share does, while the lock is still held, so the next holder never
/// loses its own. A remote's second seat has a lock, and a scratch, of its
/// own.
pub struct Lock {
    held: Arc<Held>,
}

/// What a lock is while it is held: its file, and its scratch.
struct Held {
    _file: fs::File,
    scratch: PathBuf,
}

impl Drop for Held {
    /// The scratch first; the lock goes after, with the file.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.scratch);
    }
}

/// The variables that name a process's temporary directory: `TMPDIR` for
/// Python's `tempfile`, ROCm and MIOpen everywhere; `TMP` and `TEMP` too on
/// Windows, where the system's own lookup reads those.
const TEMP_VARIABLES: &[&str] = if cfg!(windows) {
    &["TMPDIR", "TMP", "TEMP"]
} else {
    &["TMPDIR"]
};

/// The lock file of the machine's separations.
pub(crate) const LOCK: &str = ".separating.lock";
/// The lock of a remote's second seat: a run's second worker there, beside
/// its first (see [`crate::remote`]).
pub(crate) const LOCK_BESIDE: &str = ".separating-beside.lock";

impl Lock {
    /// The machine's lock, for a run on this machine: refused while another
    /// run holds it, or has a second worker here — another machine's run,
    /// whose first worker may be gone (see [`crate::remote`]).
    pub fn take(work_dir: &Path) -> Result<Self> {
        let lock = Self::take_named(work_dir, LOCK)?;
        if Self::held_by(work_dir, LOCK_BESIDE).is_some() {
            return Err(Error::msg(
                "another run's second worker is separating; wait for it to finish",
            ));
        }
        Ok(lock)
    }

    /// The same lock, for another worker of the run that holds it.
    pub fn share(&self) -> Self {
        Self {
            held: Arc::clone(&self.held),
        }
    }

    /// The directory the workers under this lock keep their temporary
    /// files in, in the working directory; absolute.
    pub fn scratch(&self) -> &Path {
        &self.held.scratch
    }

    /// Name the scratch to `command`'s process as its temporary directory,
    /// whatever this process's environment names: a `TMPDIR` of `/tmp` is
    /// the case the scratch is for, and where large files go is the working
    /// directory.
    pub fn give_scratch(&self, command: &mut Command) {
        for variable in TEMP_VARIABLES {
            command.env(variable, self.scratch());
        }
    }

    /// Who holds the lock `name` in `work_dir` now: `None` when nobody does;
    /// otherwise the run it was taken for ([`Lock::take_for`]), empty when it
    /// was taken for none. Looked at without creating it or keeping it: a
    /// lock nobody holds is taken for an instant, which a take meanwhile
    /// waits out ([`TAKE_GRACE`]).
    pub(crate) fn held_by(work_dir: &Path, name: &str) -> Option<String> {
        let path = work_dir.join(name);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .ok()?;
        match lock(&file) {
            Err(fs::TryLockError::WouldBlock) => {
                let text = fs::read_to_string(&path).unwrap_or_default();
                Some(text.lines().nth(1).unwrap_or_default().trim().to_string())
            }
            _ => None,
        }
    }

    /// The lock on `name` in `work_dir`.
    pub(crate) fn take_named(work_dir: &Path, name: &str) -> Result<Self> {
        Self::take_for(work_dir, name, None)
    }

    /// The lock on `name` in `work_dir`, its file saying which `run` took
    /// it, under the process's id, for [`Lock::held_by`]. Refused once it
    /// has looked held for [`TAKE_GRACE`].
    pub(crate) fn take_for(work_dir: &Path, name: &str, run: Option<&str>) -> Result<Self> {
        fs::create_dir_all(work_dir).map_err(|e| Error::io(work_dir, e))?;
        let mut file = hold(&work_dir.join(name), "another run is separating")?;
        if let Some(run) = run {
            let _ = writeln!(file, "{run}");
        }
        let _ = file.flush();
        let scratch = work_dir.join(format!(
            "{}.tmp",
            name.strip_suffix(".lock").unwrap_or(name)
        ));
        // Ours alone now: anything in it was left by a run that did not end
        // its own way.
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).map_err(|e| Error::io(&scratch, e))?;
        let scratch = std::path::absolute(&scratch).unwrap_or(scratch);
        Ok(Self {
            held: Arc::new(Held {
                _file: file,
                scratch,
            }),
        })
    }
}

/// The file at `path`, created if need be, locked for as long as it is open,
/// and holding this process's id. Refused, `busy` being what is said of the
/// run that has it, once it has looked held for [`TAKE_GRACE`].
pub(crate) fn hold(path: &Path, busy: &str) -> Result<fs::File> {
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| Error::io(path, e))?;
    let deadline = Instant::now() + TAKE_GRACE;
    loop {
        match lock(&file) {
            Ok(()) => break,
            Err(fs::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(fs::TryLockError::WouldBlock) => {
                let holder = fs::read_to_string(path).unwrap_or_default();
                return Err(Error::msg(format!(
                    "{busy}{}; wait for it to finish",
                    match holder.lines().next().unwrap_or_default().trim() {
                        "" => String::new(),
                        pid => format!(" (process {pid})"),
                    }
                )));
            }
            Err(fs::TryLockError::Error(e)) => return Err(Error::io(path, e)),
        }
    }
    let _ = file.set_len(0);
    let _ = writeln!(file, "{}", std::process::id());
    Ok(file)
}

/// How long a take waits for a lock that looks held before it refuses.
///
/// A lock let go can stay held for an instant. On Unix, a child that
/// another thread of the process is starting holds a copy of the lock's
/// file from its fork until it runs its program, when the copy closes
/// (close-on-exec); and [`Lock::held_by`] takes a free lock for an instant
/// to look at it. Without the wait, a worker restarted after a GPU reset,
/// while a remote's thread starts `ssh`, would be refused its own run's
/// lock, and the step would fail. A run really holding the lock is told to
/// wait this much later, which nobody sees.
const TAKE_GRACE: Duration = Duration::from_millis(250);

/// The lock on `file`, taken if it is free: the standard library's, on
/// the whole file.
#[cfg(not(windows))]
fn lock(file: &fs::File) -> std::result::Result<(), fs::TryLockError> {
    file.try_lock()
}

/// On Windows a locked region is one no other handle may read, so a lock
/// on the whole file would keep the id of the run holding it from the run
/// it refuses. The lock is on a single byte far past the end of the file
/// instead; the standard library's, on everything, still conflicts with it.
#[cfg(windows)]
fn lock(file: &fs::File) -> std::result::Result<(), fs::TryLockError> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, ERROR_LOCK_VIOLATION};
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    // SAFETY: a plain Win32 call on the file's own handle, with a zeroed
    // OVERLAPPED that carries only the offset of the byte: 4 GiB in.
    let locked = unsafe {
        let mut overlapped: OVERLAPPED = std::mem::zeroed();
        overlapped.Anonymous.Anonymous.OffsetHigh = 1;
        LockFileEx(
            file.as_raw_handle(),
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            &mut overlapped,
        )
    };
    if locked != 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    match e.raw_os_error() {
        Some(code) if code == ERROR_LOCK_VIOLATION as i32 || code == ERROR_IO_PENDING as i32 => {
            Err(fs::TryLockError::WouldBlock)
        }
        _ => Err(fs::TryLockError::Error(e)),
    }
}

/// What `f` gives once it gives it, trying for up to two seconds: on Unix, a
/// lock just let go can still be held for an instant by a child another
/// test is starting — forked with a copy of its file, until it runs its
/// program and the copy closes (close-on-exec). The tests' lock checks after
/// a `drop`: a take already waits [`TAKE_GRACE`], too short under the load
/// of a whole test run, and a look ([`Lock::held_by`]) does not wait.
#[cfg(test)]
pub(crate) fn soon<T, E>(
    mut f: impl FnMut() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match f() {
            Ok(value) => return Ok(value),
            Err(why) if Instant::now() >= deadline => return Err(why),
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_protocol_is_read_one_line_at_a_time() {
        assert!(matches!(word("PRET"), Word::Ready));
        assert!(matches!(word("FIN"), Word::Finished));
        assert!(matches!(word("OK vo_10"), Word::Done));
        assert!(
            matches!(word("ERR RuntimeError: out of memory"), Word::Failed(why) if why.contains("out of memory"))
        );
        match word("GLOB 0.4213") {
            Word::Fraction(f) => assert!((f - 0.4213).abs() < 1e-9),
            _ => panic!("GLOB is a fraction"),
        }
    }

    #[test]
    fn a_followed_element_s_words_are_read_too() {
        assert!(matches!(
            word("GRID 26460000 352801"),
            Word::Grid(Grid {
                step: 26_460_000,
                ahead: 352_801
            })
        ));
        assert!(matches!(
            word("BLK 12+11 26460000 52920000"),
            Word::Block {
                from: 26_460_000,
                to: 52_920_000
            }
        ));
        // Nothing ready: an empty block.
        assert!(matches!(word("BLK 10 0 0"), Word::Block { from: 0, to: 0 }));
        assert!(matches!(word("BLK 10 0"), Word::Other(_)));
        assert!(matches!(word("GRID soon"), Word::Other(_)));
        // The worker's own source answers what the Rust side asks.
        for said in [
            "\"GRID {bloc} {avance}\"",
            "\"BLK {base} {deb} {deb + len(voix)}\"",
            "champs[0] == \"DROP\"",
            "champs[0] == \"BLK\" and len(champs) >= 7",
        ] {
            assert!(SOURCE.contains(said), "the worker no longer has {said}");
        }
    }

    #[test]
    fn a_grid_counts_the_blocks_the_worker_cuts() {
        let grid = Grid {
            step: 100,
            ahead: 11,
        };
        // Short of one step and its lookahead: one block, made at the end.
        assert_eq!(grid.blocks(1), 1);
        assert_eq!(grid.blocks(110), 1);
        assert_eq!(grid.ready_at(0), 111);
        assert_eq!(grid.blocks(111), 2);
        assert_eq!(grid.blocks(210), 2);
        assert_eq!(grid.blocks(211), 3);
    }

    #[test]
    fn anything_else_the_worker_prints_is_passed_through() {
        assert!(matches!(word("Using device:  cuda:0"), Word::Other(_)));
        // A malformed fraction is chatter, not a fraction.
        assert!(matches!(word("GLOB soon"), Word::Other(_)));
    }

    #[test]
    fn the_fallback_note_is_the_line_the_worker_writes() {
        // The worker's French is matched as written: a change on either side
        // would silently stop the log saying an element went through MSST.
        assert!(
            SOURCE.contains(&format!("sys.stderr.write(f\"{FALLBACK} pour ")),
            "the worker no longer writes `{FALLBACK}`"
        );
    }

    #[test]
    fn a_lock_is_one_at_a_time_and_released_on_the_way_out() {
        let dir = std::env::temp_dir().join(format!("omnifrog-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        {
            let _held = Lock::take(&dir).unwrap();
            let refused = Lock::take(&dir).err().unwrap().to_string();
            assert!(refused.contains("another run is separating"), "{refused}");
            assert!(
                refused.contains(&std::process::id().to_string()),
                "{refused}"
            );
        }
        // Released: the next run gets it, although the file is still there.
        assert!(dir.join(".separating.lock").is_file());
        let _next = soon(|| Lock::take(&dir)).unwrap();
        drop(_next);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lock_file_nobody_holds_does_not_lock_anybody_out() {
        // What a run that crashed leaves: the file, with its id, and no lock.
        let dir = std::env::temp_dir().join(format!("omnifrog-stale-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(".separating.lock"), "4294967294\n").unwrap();
        let taken = Lock::take(&dir);
        assert!(taken.is_ok());
        drop(taken);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A directory of the tests' own for locks, empty.
    fn lock_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("omnifrog-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_lock_s_scratch_is_cleared_when_taken_and_named_to_the_worker() {
        let dir = lock_dir("scratch");
        // What a run killed in the middle of a compile leaves.
        let left = dir.join(".separating.tmp").join("comgr-x");
        fs::create_dir_all(&left).unwrap();
        fs::write(left.join("kernel.o"), b"x").unwrap();
        let lock = Lock::take(&dir).unwrap();
        let scratch = lock.scratch().to_path_buf();
        assert_eq!(
            scratch,
            std::path::absolute(dir.join(".separating.tmp")).unwrap()
        );
        assert!(scratch.is_dir());
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        let mut command = Command::new("worker");
        command.env("TMPDIR", "/tmp");
        lock.give_scratch(&mut command);
        for variable in TEMP_VARIABLES {
            assert!(
                command
                    .get_envs()
                    .any(|(key, value)| key == *variable && value == Some(scratch.as_os_str())),
                "{variable} does not name the scratch"
            );
        }
        drop(lock);
        assert!(!scratch.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scratch_stays_while_a_share_of_its_lock_does() {
        // The original's and the dub's workers during the extraction.
        let dir = lock_dir("scratch-shared");
        let first = Lock::take(&dir).unwrap();
        let second = first.share();
        assert_eq!(first.scratch(), second.scratch());
        let kernel = first.scratch().join("kernel.o");
        fs::write(&kernel, b"x").unwrap();
        drop(first);
        assert!(kernel.is_file());
        let scratch = second.scratch().to_path_buf();
        drop(second);
        assert!(!scratch.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_remote_s_second_seat_has_a_scratch_of_its_own() {
        let dir = lock_dir("scratch-beside");
        let first = Lock::take_named(&dir, LOCK).unwrap();
        let kernel = first.scratch().join("kernel.o");
        fs::write(&kernel, b"x").unwrap();
        let beside = Lock::take_named(&dir, LOCK_BESIDE).unwrap();
        assert_eq!(
            beside.scratch(),
            std::path::absolute(dir.join(".separating-beside.tmp")).unwrap()
        );
        assert!(kernel.is_file(), "the second seat cleared the first's");
        let scratch = beside.scratch().to_path_buf();
        drop(beside);
        assert!(!scratch.exists());
        assert!(kernel.is_file(), "the second seat took the first's along");
        drop(first);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A worker restarted while another thread starts a child: the child
    /// holds a copy of the lock's file until it runs its program. A
    /// duplicate of the file, closed a little later, stands in for it.
    #[cfg(unix)]
    #[test]
    fn a_lock_still_held_by_a_child_starting_is_waited_for() {
        let dir = std::env::temp_dir().join(format!("omnifrog-grace-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let held = Lock::take(&dir).unwrap();
        let copy = held.held._file.try_clone().unwrap();
        drop(held);
        let child = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            drop(copy);
        });
        let taken = Lock::take(&dir);
        child.join().unwrap();
        drop(taken.unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    /// **A block's stems, straight into the element's.** Through the tests'
    /// remote, a block's two stems are joined after the element's first
    /// ones, nothing else is written here, and their directory there goes.
    /// A stem that holds other than its block's frames is refused.
    #[cfg(unix)]
    #[test]
    fn a_block_s_stems_go_from_there_straight_into_the_element_s() {
        let dir = std::env::temp_dir().join(format!("omnifrog-fetch-{}", std::process::id()));
        let (there, here) = (dir.join("there"), dir.join("here"));
        fs::create_dir_all(&there).unwrap();
        let stem = |path: &Path, samples: &[f32]| {
            let mut bytes = Vec::new();
            wav::write_header(
                &mut bytes,
                wav::Format {
                    channels: 1,
                    sample_rate: 44_100,
                    bits: 32,
                    float: true,
                    frames: samples.len() as u64,
                    data_offset: 0,
                },
            )
            .unwrap();
            bytes.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
            fs::write(path, bytes).unwrap();
        };
        let ssh = Ssh::new(remote::SHELL);
        let joined = |name: &str| -> Joined {
            let [voice, rest] = [VOICE_SUFFIX, REST_SUFFIX].map(|suffix| {
                let mut joiner =
                    wav::Joiner::create(&here.join(format!("{name}{suffix}"))).unwrap();
                let first = dir.join(format!("first{suffix}"));
                stem(&first, &[0.5, -0.5]);
                joiner.append(&first).unwrap();
                joiner
            });
            Joined {
                voice,
                rest: Some(rest),
            }
        };
        let block = |base: &str, samples: &[f32]| -> String {
            let out = there.join(format!("{base}.0"));
            fs::create_dir_all(&out).unwrap();
            for suffix in [VOICE_SUFFIX, REST_SUFFIX] {
                stem(&out.join(format!("{base}{suffix}")), samples);
            }
            out.to_string_lossy().into_owned()
        };
        let out = block("a", &[0.25, 1e-40, -0.0]);
        let Joined { voice, rest } = fetch(&ssh, "a", &out, joined("a"), 3, &[]).unwrap();
        voice.finish().unwrap();
        rest.unwrap().finish().unwrap();
        let whole = dir.join("whole.wav");
        stem(&whole, &[0.5, -0.5, 0.25, 1e-40, -0.0]);
        for suffix in [VOICE_SUFFIX, REST_SUFFIX] {
            assert_eq!(
                fs::read(here.join(format!("a{suffix}"))).unwrap(),
                fs::read(&whole).unwrap()
            );
        }
        let mut written: Vec<String> = fs::read_dir(&here)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        written.sort();
        assert_eq!(
            written,
            [format!("a{REST_SUFFIX}"), format!("a{VOICE_SUFFIX}")]
        );
        assert!(!Path::new(&out).exists());
        // A dub fetch succeeds without a music stem and still removes the
        // directory. Its voice has the same bits as either full fetch.
        let out = block("dub", &[0.25, 1e-40, -0.0]);
        fs::remove_file(Path::new(&out).join(format!("dub{REST_SUFFIX}"))).unwrap();
        let voice = joined("dub").voice;
        let got = fetch(&ssh, "dub", &out, Joined { voice, rest: None }, 3, &[]).unwrap();
        assert!(got.rest.is_none());
        got.voice.finish().unwrap();
        assert_eq!(
            fs::read(here.join(format!("dub{VOICE_SUFFIX}"))).unwrap(),
            fs::read(&whole).unwrap()
        );
        assert!(!Path::new(&out).exists());
        // One frame short of its block.
        let out = block("b", &[0.25, 0.75]);
        let error = fetch(&ssh, "b", &out, joined("b"), 3, &[])
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("2 frames, where its block holds 3"),
            "{error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
