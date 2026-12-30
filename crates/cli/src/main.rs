//! The omnifrog command line: one thin layer over `omnifrog-core` that
//! turns arguments into calls and progress events into lines on stderr.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use omnifrog_core::config::{Config, DEE_ELEMENTS, Encoders, IamfCodec, IamfCodecs, Pairs};
use omnifrog_core::doctor::{self, Status};
use omnifrog_core::existing::Replace;
use omnifrog_core::job::Step;
use omnifrog_core::models::{self, Catalogue};
use omnifrog_core::progress::{Event, Unit};
use omnifrog_core::setup::{self, Gpu};
use omnifrog_core::tools::{self, Tool};
use omnifrog_core::{bench, pipeline, probe, tracks};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Parser)]
#[command(
    name = "omnifrog",
    version,
    about = "Re-voices a spatial-audio film with the dialogue of its dubbed track"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// What is installed, what is missing, and whether a run could start
    Doctor,
    /// Build the Python environment (torch for this GPU + MSST) the inference runs in
    Setup {
        /// Which torch to install: auto detects ROCm (Linux, /dev/kfd), Metal (Apple silicon), then CUDA (nvidia-smi), else CPU
        #[arg(long, value_enum, default_value_t = GpuArg::Auto)]
        gpu: GpuArg,
        /// The base interpreter (3.11 or 3.12) to build the venv from; found on PATH otherwise
        #[arg(long)]
        python: Option<PathBuf>,
        /// Rebuild the venv and the MSST checkout even if they look complete
        #[arg(long)]
        force: bool,
    },
    /// The separation models: list, choose, download
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// The effective configuration and where it lives
    Config,
    /// List the audio tracks of a file and say which would be taken
    Probe {
        file: PathBuf,
        /// Index of the original's track among the audio tracks (1-based)
        #[arg(long)]
        vo: Option<u32>,
        /// Index of the dubbed track (1-based)
        #[arg(long)]
        vf: Option<u32>,
    },
    /// Re-voice one or more films in order with the same options
    Dub {
        #[arg(required = true, num_args=1..,value_name="FILE")]
        files: Vec<PathBuf>,
        /// Index of the original's track among the audio tracks (1-based); default: the first spatial one
        #[arg(long)]
        vo: Option<u32>,
        /// Index of the dubbed track (1-based); default: the best French one
        #[arg(long)]
        vf: Option<u32>,
        /// Write a full .mkv (video + the new track + the source's tracks, subtitles and chapters) instead of an .mka
        #[arg(long)]
        mkv: bool,
        /// Which encoder (default: the configuration's): hz and dee write TrueHD Atmos; joc writes E-AC-3 with joint object coding, the lossy Atmos; dtsx writes DTS-HD Master Audio with DTS:X, a fixed 7.1.4; iamf writes IAMF objects (harlettizer, into an .mka) with the voices panned onto them as hz does, iamf-bed with the voices on the bed. Several, apart by commas, write a track each from one run: --encoder hz,joc,iamf
        #[arg(long, value_name = "hz|dee|joc|dtsx|iamf|iamf-bed[,…]", value_parser = parse_encoders)]
        encoder: Option<Encoders>,
        /// Read only this many seconds of the film, for a trial: it has a track and a work directory of its own, beside the film's
        #[arg(long)]
        seconds: Option<f64>,
        /// Read from this point of the film rather than its beginning, for a trial of a scene, on its own as with --seconds, to the end of the film without it: seconds or [h:]mm:ss (0 alone is the whole film, not a trial); the run starts at the original's first keyframe at or after it
        #[arg(long, value_parser = parse_time)]
        start: Option<f64>,
        /// Offset of the dub's voices against the original's dialogue, in dB
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gain_db: f64,
        /// Options passed on to `harlettizer encode`, replacing the configuration's: --hz-opts "--presentations --overlay-cost 0"
        #[arg(long, allow_hyphen_values = true)]
        hz_opts: Option<String>,
        /// How many elements Dee re-clusters the scene into with --encoder dee, replacing the configuration's: 12, 14 or 16 (otherwise by what the original has)
        #[arg(long, value_parser = parse_dee_elements)]
        dee_elements: Option<u32>,
        /// Options passed on to `harlettizer ac3 --eac3 --joc` with --encoder joc, replacing the configuration's: --joc-opts "--bitrate 640"
        #[arg(long, allow_hyphen_values = true)]
        joc_opts: Option<String>,
        /// Options passed on to `harlettizer dts` with --encoder dtsx, replacing the configuration's; empty = the DTS:X standard profile, 7.1.4
        #[arg(long, allow_hyphen_values = true)]
        dts_opts: Option<String>,
        /// Options passed on to `harlettizer iamf` with --encoder iamf or iamf-bed, replacing the configuration's: --iamf-opts "--codec opus --bitrate 48"; empty = harlettizer's defaults (FLAC, lossless)
        #[arg(long, allow_hyphen_values = true)]
        iamf_opts: Option<String>,
        /// The IAMF codec, replacing the configuration's: flac, lossless, or opus, lossy (a harlettizer built with its opus feature); flac,opus writes a track of each
        #[arg(long, value_name = "flac|opus|flac,opus")]
        iamf_codec: Option<IamfCodecs>,
        /// Opus only: kilobits a second for each channel, replacing the configuration's (64 puts a 7.1.4 bed at about 720 kbit/s)
        #[arg(long, value_parser = clap::value_parser!(u32).range(6..=256))]
        iamf_bitrate: Option<u32>,
        /// FLAC only: bits a sample, replacing the configuration's: source (16 for a master at 16 bits or fewer, 24 otherwise), 16 or 24
        #[arg(long, value_parser = parse_bits)]
        iamf_bits: Option<Bits>,
        /// Hand the models two elements at once, replacing the configuration's: a list of original (the original's elements, neighbours from the centre), dub (the dub's channels, left with right), centre (and the dub's centre twice, beside L and R), all, none
        #[arg(long, value_parser = parse_pairs)]
        pairs: Option<Pairs>,
        /// Windows per batch on this machine for this run only (0 uses the model's setting)
        #[arg(long)]
        batch_size: Option<u32>,
        /// Windows per batch on all remote GPUs for this run only (otherwise each host keeps its configured size)
        #[arg(long)]
        remote_batch_size: Option<u32>,
        /// Leave the duplicates alone: the dub's voices as separated, on the dub's clock (default: the configuration's cancel_duplicates, on unless set to false)
        #[arg(long, conflicts_with = "cancel_duplicates")]
        no_cancel_duplicates: bool,
        /// Cancel the duplicates between the original and the dub, whatever the configuration says
        #[arg(long)]
        cancel_duplicates: bool,
        /// Temporaries here instead of the configuration's work directory
        #[arg(long)]
        work: Option<PathBuf>,
        /// Write the track here; default: beside the source
        #[arg(long)]
        out: Option<PathBuf>,
        /// Start over, whatever the job's manifest says is done
        #[arg(long)]
        restart: bool,
        /// Write over a track of the same name made with other settings; default: keep it and write the new one beside it, as -v2
        #[arg(long)]
        replace: bool,
        /// One JSON object per line on stderr instead of progress lines
        #[arg(long)]
        json: bool,
    },
    /// Ask each machine of `remotes` whether it can take separation passes: reachable, the same version, its GPU and how much of it is in use
    Remotes,
    /// Internal: what another machine's omnifrog asks of this one before it hands it passes
    #[command(hide = true)]
    RemoteCheck,
    /// Internal: separate for another machine's omnifrog, the worker's protocol on standard input and output
    #[command(hide = true)]
    RemoteWorker {
        /// The model, as JSON
        model: String,
        /// The inference settings, as JSON
        inference: String,
        /// Decline while other programs hold this much of the GPU's memory, in GiB; 0 = never
        idle_below_gib: f64,
        /// The run the worker is for: it gets the seat its run has free there, and none beside another run's
        #[arg(long)]
        run: Option<String>,
    },
    /// Measure the separation's device memory under several settings, to choose inference.block_seconds and inference.batch_size for a smaller card
    BenchVram {
        /// A mono element, as a job's extraction writes them (1.extract/vo_<id>.wav)
        file: PathBuf,
        /// Models to try, by key; default: the configuration's two
        #[arg(long, value_delimiter = ',')]
        models: Vec<String>,
        /// Seconds of the element to separate; longer than a block, so blocks are joined
        #[arg(long, default_value_t = 1500.0)]
        seconds: f64,
        /// pymss blocks to try, in seconds, besides the default
        #[arg(long, value_delimiter = ',', default_value = "600,120,60")]
        blocks: Vec<u32>,
        /// Batch sizes to try, at the default block
        #[arg(long, value_delimiter = ',', default_value = "1,2,4")]
        batches: Vec<u32>,
        /// Work here instead of <work_dir>/bench-vram
        #[arg(long)]
        work: Option<PathBuf>,
        /// Keep every setting's stems
        #[arg(long)]
        keep: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// The catalogue, with what is on disk
    List,
    /// Choose the two models a run uses
    Use {
        /// Key of the model that removes the dialogue from the original's elements
        #[arg(long)]
        vo: Option<String>,
        /// Key of the model that extracts the dialogue from the dubbed track
        #[arg(long)]
        vf: Option<String>,
    },
    /// Download what is missing (default: the two selected models)
    Fetch { keys: Vec<String> },
    /// Add or override catalogue entries from a YAML of the same shape
    Add { file: PathBuf },
}

#[derive(Clone, Copy, ValueEnum)]
enum GpuArg {
    Auto,
    Cuda,
    Rocm,
    Mps,
    Cpu,
}

impl From<GpuArg> for Gpu {
    fn from(g: GpuArg) -> Self {
        match g {
            GpuArg::Auto => Gpu::Auto,
            GpuArg::Cuda => Gpu::Cuda,
            GpuArg::Rocm => Gpu::Rocm,
            GpuArg::Mps => Gpu::Mps,
            GpuArg::Cpu => Gpu::Cpu,
        }
    }
}

/// `--encoder hz` or `--encoder hz,iamf`: what the run encodes with.
fn parse_encoders(names: &str) -> std::result::Result<Encoders, String> {
    names.parse()
}

/// A FLAC depth asked for: `None` is the original's.
#[derive(Clone, Copy)]
struct Bits(Option<u32>);

fn parse_bits(s: &str) -> Result<Bits, String> {
    match s {
        "source" | "auto" => Ok(Bits(None)),
        "16" => Ok(Bits(Some(16))),
        "24" => Ok(Bits(Some(24))),
        _ => Err("source, 16 or 24".into()),
    }
}

/// Seconds, or `[h:]mm:ss` with a fraction of a second if wanted.
fn parse_time(s: &str) -> Result<f64, String> {
    omnifrog_core::extract::parse_clock(s).ok_or_else(|| format!("`{s}`: seconds, or [h:]mm:ss"))
}

fn parse_dee_elements(text: &str) -> Result<u32, String> {
    text.parse()
        .ok()
        .filter(|n| DEE_ELEMENTS.contains(n))
        .ok_or_else(|| "12, 14 or 16".to_string())
}

/// Progress on stderr: messages as lines, fractions as one line rewritten
/// in place on a terminal (and at every percent otherwise) — or, with
/// `--json`, one object per line, which is what a front end reads.
struct Reporter {
    tty: bool,
    json: bool,
    state: Mutex<Line>,
}

/// The line a terminal rewrites, and what it last said.
struct Line {
    /// The fraction it is about, and the percent it said.
    what: String,
    percent: u64,
    /// What it says of that fraction.
    text: String,
    /// The step under way, by number; nought before the first.
    step: u32,
    /// Later steps already under way beside it, by name, and the percent
    /// each said: added to the line on a terminal, a line of their own
    /// otherwise. See `Step::labelled`.
    early: Vec<(String, u64)>,
    /// A line is on the terminal without its newline yet.
    open: bool,
}

impl Line {
    /// The line with `text` on it, and the steps started early after it:
    /// `  decoding: 63 % (5310 / 8400 MB) · 2. dialogue out of the original: 21 %`.
    fn shown(&self, text: &str) -> String {
        let mut line = text.to_string();
        for (what, percent) in &self.early {
            line.push_str(if line.is_empty() { "  " } else { " · " });
            let number = Step::labelled(what).map_or(0, Step::number);
            line.push_str(&format!("{number}. {what}: {percent} %"));
        }
        line
    }
}

impl Reporter {
    fn new(json: bool) -> Self {
        Self {
            tty: std::io::stderr().is_terminal() && !json,
            json,
            state: Mutex::new(Line {
                what: String::new(),
                percent: u64::MAX,
                text: String::new(),
                step: 0,
                early: Vec::new(),
                open: false,
            }),
        }
    }

    fn report(&self, event: Event) {
        let mut err = std::io::stderr().lock();
        if self.json {
            if let Ok(line) = serde_json::to_string(&event) {
                let _ = writeln!(err, "{line}");
            }
            return;
        }
        // The run's log has it, and a terminal would drown in it; a front
        // end reading the JSON gets it, to keep or leave.
        if matches!(event, Event::Trace { .. }) {
            return;
        }
        let mut state = self.state.lock().unwrap();
        let event = match event {
            Event::Step {
                number,
                total,
                label,
            } => {
                state.step = number;
                state
                    .early
                    .retain(|(what, _)| Step::labelled(what).is_some_and(|s| s.number() > number));
                Event::message(format!("{number}/{total} {label}"))
            }
            Event::Took { .. } => {
                Event::message(format!("  {}", event.took_line().unwrap_or_default()))
            }
            other => other,
        };
        match event {
            Event::Step { .. } | Event::Took { .. } => unreachable!("worded as a message above"),
            Event::Trace { .. } => unreachable!("left out above"),
            Event::Warning { .. } => {
                if self.tty && state.open {
                    let _ = writeln!(err);
                    state.open = false;
                    state.what.clear();
                    state.text.clear();
                }
                let red = self.tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty());
                for line in event.warning_lines() {
                    let _ = if red {
                        writeln!(err, "\x1b[31m{line}\x1b[0m")
                    } else {
                        writeln!(err, "{line}")
                    };
                }
            }
            Event::Message { text } => {
                if self.tty && state.open {
                    let _ = writeln!(err);
                    state.open = false;
                    state.what.clear();
                    state.text.clear();
                }
                let _ = writeln!(err, "{text}");
            }
            Event::Fraction {
                what,
                done,
                total,
                unit,
            } => {
                // A step that reports every block would otherwise write
                // thousands of identical lines into a log.
                let step = match total {
                    Some(t) if t > 0 => done * 100 / t,
                    _ => done >> 24,
                };
                // A later step under way beside this one: its percent goes
                // at the end of the line, or on a line of its own.
                let now = state.step;
                if Step::labelled(&what).is_some_and(|s| s.number() > now) {
                    let said = state.early.iter().position(|(w, _)| *w == what);
                    if said.is_some_and(|at| state.early[at].1 == step) {
                        return;
                    }
                    match said {
                        Some(at) => state.early[at].1 = step,
                        None => state.early.push((what.clone(), step)),
                    }
                    if self.tty {
                        let _ = write!(err, "\r{}\x1b[K", state.shown(&state.text));
                        state.open = true;
                    } else {
                        let _ = writeln!(err, "  {what}: {step} %, started beside step {now}");
                    }
                    return;
                }
                let same = state.what == what;
                if same && state.percent == step && !self.tty {
                    return;
                }
                if !same && self.tty && state.open && !state.what.is_empty() {
                    let _ = writeln!(err);
                }
                state.what = what.clone();
                state.percent = step;
                let text = match (total, unit) {
                    (Some(t), Unit::Bytes) if t > 0 => format!(
                        "  {what}: {} % ({} / {} MB)",
                        done * 100 / t,
                        done >> 20,
                        t >> 20
                    ),
                    (Some(t), Unit::Items) if t > 0 => {
                        format!("  {what}: {done} / {t} ({} %)", done * 100 / t)
                    }
                    (Some(t), Unit::Ratio) if t > 0 => {
                        format!("  {what}: {} %", done * 100 / t)
                    }
                    (_, Unit::Bytes) => format!("  {what}: {} MB", done >> 20),
                    (_, Unit::Items | Unit::Ratio) => format!("  {what}: {done}"),
                };
                if self.tty {
                    let _ = write!(err, "\r{}\x1b[K", state.shown(&text));
                    state.text = text;
                    state.open = true;
                    if total.is_some_and(|t| done >= t) {
                        let _ = writeln!(err);
                        state.open = false;
                        state.what.clear();
                        state.text.clear();
                    }
                } else {
                    let _ = writeln!(err, "{text}");
                }
            }
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Not for the commands that feed a worker on a pipe: a worker that died
    // (a GPU reset takes it down) would take this program down with it at
    // the next write, before it could say why.
    if !matches!(cli.command, Command::Dub { .. } | Command::BenchVram { .. }) {
        reset_sigpipe();
    }
    let reporter = Reporter::new(matches!(cli.command, Command::Dub { json: true, .. }));
    let progress = |e: Event| reporter.report(e);
    match cli.command {
        Command::Doctor => cmd_doctor(),
        Command::Setup { gpu, python, force } => {
            let mut config = Config::load()?;
            setup::run(
                &mut config,
                &setup::Options {
                    gpu: gpu.into(),
                    python,
                    force,
                },
                &progress,
            )?;
            eprintln!("configuration written to {}", Config::path().display());
            Ok(())
        }
        Command::Models { command } => cmd_models(command, &progress),
        Command::Remotes => cmd_remotes(),
        Command::RemoteCheck => {
            let config = Config::load()?;
            for line in omnifrog_core::remote::check(&config) {
                println!("{line}");
            }
            Ok(())
        }
        Command::RemoteWorker {
            model,
            inference,
            idle_below_gib,
            run,
        } => {
            let config = Config::load()?;
            let model: models::Model =
                serde_json::from_str(&model).context("the model the other machine sent")?;
            let inference = serde_json::from_str(&inference)
                .context("the inference settings the other machine sent")?;
            let code = omnifrog_core::remote::serve(
                &config,
                &model,
                inference,
                idle_below_gib,
                run.as_deref(),
            )?;
            std::process::exit(code);
        }
        Command::Config => cmd_config(),
        Command::Probe { file, vo, vf } => cmd_probe(file, vo, vf, &progress),
        Command::BenchVram {
            file,
            models,
            seconds,
            blocks,
            batches,
            work,
            keep,
        } => cmd_bench_vram(
            &file, &models, seconds, &blocks, &batches, work, keep, &progress,
        ),
        Command::Dub {
            files,
            vo,
            vf,
            mkv,
            encoder,
            seconds,
            start,
            gain_db,
            hz_opts,
            dee_elements,
            joc_opts,
            dts_opts,
            iamf_opts,
            iamf_codec,
            iamf_bitrate,
            iamf_bits,
            pairs,
            batch_size,
            remote_batch_size,
            no_cancel_duplicates,
            cancel_duplicates,
            work,
            out,
            restart,
            replace,
            json: _,
        } => cmd_dub(
            files,
            pipeline::Options {
                source: PathBuf::new(),
                original: vo,
                dub: vf,
                seconds,
                start,
                mkv,
                encoders: encoder,
                gain_db,
                hz_opts,
                dee_elements,
                joc_opts,
                dts_opts,
                iamf_opts,
                iamf_codecs: iamf_codec,
                iamf_bitrate,
                iamf_bits: iamf_bits.map(|b| b.0),
                pairs,
                cancel_duplicates: match (cancel_duplicates, no_cancel_duplicates) {
                    (true, _) => Some(true),
                    (_, true) => Some(false),
                    _ => None,
                },
                out_dir: out,
                restart,
                replace: match replace {
                    true => Replace::Any,
                    false => Replace::Nothing,
                },
            },
            work,
            batch_size,
            remote_batch_size,
            &progress,
        ),
    }
}

/// What the file holds, and which two tracks a run would take.
fn cmd_probe(
    file: PathBuf,
    vo: Option<u32>,
    vf: Option<u32>,
    progress: &(dyn Fn(Event) + Sync),
) -> Result<()> {
    let config = Config::load()?;
    let media = probe::media(&config, &file, progress)?;
    println!(
        "{}  ({} audio, {} subtitle, {} video tracks, {})",
        media.path.display(),
        media.audio.len(),
        media.subtitles,
        media.video,
        duration(media.duration)
    );
    let options = pipeline::Options {
        source: file,
        original: vo,
        dub: vf,
        ..Default::default()
    };
    let chosen = pipeline::choose(&media, &options);
    let (original, dub) = match &chosen {
        Ok((original, dub)) => (Some(original.index), Some(dub.index)),
        Err(_) => (None, None),
    };
    for track in &media.audio {
        let role = match Some(track.index) {
            i if i == original => "vo",
            i if i == dub => "vf",
            _ => "  ",
        };
        println!("{role} {:>2}  {}", track.index, track.summary());
        if let Some(why) = &track.probe_error {
            println!("        the decoder could not read it: {why}");
        }
    }
    match chosen {
        Ok((original, dub)) => {
            println!(
                "\nwould re-voice track {} ({}) with the dialogue of track {} ({}, {})",
                original.index,
                original
                    .spatial
                    .as_ref()
                    .map(|s| s.label.as_str())
                    .unwrap_or("?"),
                dub.index,
                dub.layout(),
                tracks::iso3(dub.language.as_deref())
            );
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

/// Re-voice a film, and say where the run got to.
fn cmd_dub(
    files: Vec<PathBuf>,
    options: pipeline::Options,
    work: Option<PathBuf>,
    batch_size: Option<u32>,
    remote_batch_size: Option<u32>,
    progress: &(dyn Fn(Event) + Sync),
) -> Result<()> {
    let mut config = Config::load()?;
    if let Some(work) = work {
        config.work_dir = Some(work);
    }
    if let Some(size) = batch_size {
        config.inference.batch_size = size;
    }
    if let Some(size) = remote_batch_size {
        for remote in &mut config.remotes {
            remote.batch_size = size;
        }
    }
    let jobs: Vec<_> = files
        .into_iter()
        .map(|source| pipeline::Options {
            source,
            ..options.clone()
        })
        .collect();
    pipeline::run_series(
        &config,
        &jobs,
        progress,
        |i, path| {
            if jobs.len() > 1 {
                progress(Event::message(format!(
                    "File {}/{} · {}",
                    i + 1,
                    jobs.len(),
                    path.display()
                )));
            }
        },
        // All there is on standard output: the tracks, one a line, for a
        // script to pick up.
        |outcome| {
            for output in &outcome.outputs {
                println!("{}", output.display());
            }
        },
    )?;
    Ok(())
}

/// The device-memory bench: a table on standard output.
#[allow(clippy::too_many_arguments)]
fn cmd_bench_vram(
    file: &Path,
    keys: &[String],
    seconds: f64,
    blocks: &[u32],
    batches: &[u32],
    work: Option<PathBuf>,
    keep: bool,
    progress: &(dyn Fn(Event) + Sync),
) -> Result<()> {
    let config = Config::load()?;
    let catalogue = Catalogue::load()?;
    let keys: Vec<String> = if keys.is_empty() {
        vec![config.models.vo.clone(), config.models.vf.clone()]
    } else {
        keys.to_vec()
    };
    let models = keys
        .iter()
        .map(|key| catalogue.get(key))
        .collect::<omnifrog_core::Result<Vec<_>>>()?;
    let settings = bench::settings(&config, blocks, batches);
    let dir = work.unwrap_or_else(|| bench::default_dir(&config));
    let rows = bench::run(
        &config, &models, file, seconds, &settings, &dir, keep, progress,
    )?;
    println!("{}", bench::header());
    for row in &rows {
        println!("{}", bench::line(row));
    }
    println!(
        "peak = what torch reserved; the runtime's context (about 0.5 GB) and the desktop come on top; voice, M&E = dB of difference under the first setting's stems"
    );
    Ok(())
}

/// Seconds as a person reads them.
fn duration(seconds: f64) -> String {
    if seconds <= 0.0 {
        return "duration unknown".to_string();
    }
    let total = seconds.round() as u64;
    format!("{}:{:02}:{:02}", total / 3600, total / 60 % 60, total % 60)
}

fn cmd_doctor() -> Result<()> {
    let config = Config::load()?;
    let checks = doctor::run(&config);
    let width = checks.iter().map(|c| c.name.len()).max().unwrap_or(8);
    let mut missing = 0;
    for check in &checks {
        let mark = match check.status {
            Status::Ok => "ok ",
            Status::Warning => "?  ",
            Status::Missing => "MISSING",
        };
        if check.status == Status::Missing {
            missing += 1;
        }
        println!("{mark:8} {:width$}  {}", check.name, check.detail);
    }
    if missing > 0 {
        bail!("{missing} thing(s) missing");
    }
    Ok(())
}

fn cmd_remotes() -> Result<()> {
    use omnifrog_core::remote::Verdict;
    let config = Config::load()?;
    if config.remotes.is_empty() {
        println!(
            "no remotes: add `remotes: [user@host]` to {}",
            Config::path().display()
        );
        return Ok(());
    }
    for entry in &config.remotes {
        println!("{}: {}", entry.host, Verdict::of(entry).describe());
    }
    Ok(())
}

fn cmd_models(command: ModelsCommand, progress: &(dyn Fn(Event) + Sync)) -> Result<()> {
    let mut config = Config::load()?;
    let catalogue = Catalogue::load()?;
    match command {
        ModelsCommand::List => {
            let dir = config.models_dir();
            println!("models in {}", dir.display());
            println!(
                "{:<6} {:<6} {:<8} {:<18} {:<8} name",
                "key", "code", "role", "type", "on disk"
            );
            for model in catalogue.visible() {
                let local = model.local(&config);
                let present = if local.all_present() {
                    "yes"
                } else if local.checkpoint.is_file() {
                    "partly"
                } else {
                    "no"
                };
                let selected = if config.models.vo == model.key {
                    " ← vo"
                } else if config.models.vf == model.key {
                    " ← vf"
                } else {
                    ""
                };
                println!(
                    "{:<6} {:<6} {:<8} {:<18} {:<8} {}{selected}",
                    model.key,
                    model.code,
                    model.role.label(),
                    model.model_type,
                    present,
                    model.name
                );
            }
            Ok(())
        }
        ModelsCommand::Use { vo, vf } => {
            if vo.is_none() && vf.is_none() {
                bail!("give --vo KEY and/or --vf KEY");
            }
            if let Some(vo) = vo {
                catalogue.get(&vo)?;
                config.models.vo = vo;
            }
            if let Some(vf) = vf {
                catalogue.get(&vf)?;
                config.models.vf = vf;
            }
            config.save()?;
            println!(
                "vo: {}  vf: {}  ({})",
                config.models.vo,
                config.models.vf,
                Config::path().display()
            );
            Ok(())
        }
        ModelsCommand::Fetch { keys } => {
            let keys = if keys.is_empty() {
                vec![config.models.vo.clone(), config.models.vf.clone()]
            } else {
                keys
            };
            for key in keys {
                let model = catalogue.get(&key)?;
                let local = models::fetch(model, &config, progress)
                    .with_context(|| format!("fetching {key}"))?;
                println!("{key}: {}", local.checkpoint.display());
            }
            Ok(())
        }
        ModelsCommand::Add { file } => {
            let keys = Catalogue::add_from(&file)?;
            println!(
                "added or replaced {} in {}",
                keys.join(", "),
                Config::user_catalogue_path().display()
            );
            Ok(())
        }
    }
}

fn cmd_config() -> Result<()> {
    let config = Config::load()?;
    println!(
        "file:        {}{}",
        Config::path().display(),
        if Config::path().is_file() {
            ""
        } else {
            " (absent: defaults)"
        }
    );
    println!(
        "catalogue:   {} (user additions)",
        Config::user_catalogue_path().display()
    );
    println!("work_dir:    {}", config.work_dir().display());
    println!("models_dir:  {}", config.models_dir().display());
    println!("python:      {}", config.python().display());
    println!("msst_dir:    {}", config.msst_dir().display());
    for tool in Tool::here() {
        println!(
            "{:<12} {}",
            format!("{}:", tool.name()),
            tools::find(&config, tool)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(not found)".into())
        );
    }
    println!(
        "models:      vo {}  vf {}",
        config.models.vo, config.models.vf
    );
    for line in encoder_lines(&config) {
        println!("{line}");
    }
    println!("hz_opts:     {}", config.hz_opts);
    println!(
        "dee_elements: {}",
        match config.dee_elements {
            Some(elements) => format!("{elements} elements"),
            None => {
                "12, 14 or 16, the nearest at or above the original's count, 16 at most".to_string()
            }
        }
    );
    println!("joc_opts:    {}", config.joc_opts);
    println!("dts_opts:    {}", config.dts_opts);
    println!("iamf_opts:   {}", config.iamf_opts);
    let codec = |codec| match codec {
        IamfCodec::Opus => format!("opus, {} kbit/s a channel", config.iamf_bitrate),
        IamfCodec::Flac => match config.iamf_bits {
            Some(bits) => format!("flac, {bits} bits"),
            None => "flac, at the original's depth".to_string(),
        },
        // Not one a configuration can name.
        IamfCodec::Lpcm => IamfCodec::Lpcm.code().to_string(),
    };
    for iamf in config.iamf_codecs.iter() {
        println!("iamf_codec:  {}", codec(iamf));
    }
    println!("pairs:       {}", config.pairs.describe());
    println!(
        "duplicates:  {}",
        if config.cancel_duplicates {
            "cancelled"
        } else {
            "left alone"
        }
    );
    println!("inference:   {}", config.inference.describe());
    for remote in &config.remotes {
        println!(
            "remote:      {} ({})",
            remote.host,
            remote.inference(config.inference).describe()
        );
    }
    println!("keep_work:   {}", config.keep_work);
    Ok(())
}

/// The encoders of the configuration, a line each: what each one writes
/// with the options configured.
fn encoder_lines(config: &Config) -> Vec<String> {
    config
        .encoders
        .iter()
        .map(|encoder| {
            format!(
                "encoder:     {} ({})",
                encoder.code(),
                omnifrog_core::encode::described(encoder, &config.dts_opts)
            )
        })
        .collect()
}

/// `--pairs original,dub`: which separations hand the models two elements.
fn parse_pairs(list: &str) -> std::result::Result<Pairs, String> {
    Pairs::parse(list)
}

/// Let a closed pipe end the program quietly, as every other command-line
/// tool does, instead of panicking in `println!`.
fn reset_sigpipe() {
    #[cfg(unix)]
    // SAFETY: restoring the default disposition of SIGPIPE before anything
    // else runs; no handler is installed, nothing else refers to it.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dub_takes_files_in_order() {
        let cli =
            Cli::try_parse_from(["omnifrog", "dub", "a.mkv", "b.mkv", "--encoder", "hz"]).unwrap();
        let Command::Dub { files, .. } = cli.command else {
            panic!()
        };
        assert_eq!(files, vec![PathBuf::from("a.mkv"), PathBuf::from("b.mkv")]);
        assert!(Cli::try_parse_from(["omnifrog", "dub"]).is_err());
    }

    #[test]
    fn local_and_remote_batches_can_be_overridden_independently() {
        let read = |args: &[&str]| {
            let cli = Cli::try_parse_from(
                ["omnifrog", "dub", "movie.mkv"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .unwrap();
            let Command::Dub {
                batch_size,
                remote_batch_size,
                ..
            } = cli.command
            else {
                panic!()
            };
            (batch_size, remote_batch_size)
        };
        assert_eq!(read(&[]), (None, None));
        assert_eq!(read(&["--remote-batch-size", "8"]), (None, Some(8)));
        assert_eq!(read(&["--batch-size", "0"]), (Some(0), None));
        assert_eq!(
            read(&["--batch-size", "1", "--remote-batch-size", "4"]),
            (Some(1), Some(4))
        );
        assert!(
            Cli::try_parse_from(["omnifrog", "dub", "movie.mkv", "--batch-size", "-1"]).is_err()
        );
    }

    #[test]
    fn the_bed_encoder_accepts_both_spellings() {
        for name in ["iamf-lit", "iamf-bed"] {
            let encoders = parse_encoders(name).unwrap();
            assert_eq!(encoders.codes(), "iamf-bed");
        }
    }

    #[test]
    fn joc_and_dtsx_are_asked_for_with_their_own_options() {
        let cli = Cli::try_parse_from([
            "omnifrog",
            "dub",
            "film.mkv",
            "--encoder",
            "hz,joc,dts-x",
            "--joc-opts",
            "--bitrate 640",
            "--dts-opts",
            "--adpcm",
        ])
        .unwrap();
        let Command::Dub {
            encoder,
            joc_opts,
            dts_opts,
            ..
        } = cli.command
        else {
            panic!("not read as a dub");
        };
        assert_eq!(encoder.unwrap().codes(), "hz+joc+dtsx");
        assert_eq!(joc_opts.as_deref(), Some("--bitrate 640"));
        assert_eq!(dts_opts.as_deref(), Some("--adpcm"));
    }

    #[test]
    fn the_configuration_says_what_its_dts_options_make() {
        let mut config = Config {
            encoders: parse_encoders("hz,dtsx").unwrap(),
            ..Config::default()
        };
        assert_eq!(
            encoder_lines(&config),
            [
                "encoder:     hz (TrueHD Atmos by harlettizer)",
                "encoder:     dtsx (DTS-HD Master Audio with DTS:X 7.1.4 by harlettizer)"
            ]
        );
        config.dts_opts = "--layout=5.1".into();
        assert_eq!(
            encoder_lines(&config)[1],
            "encoder:     dtsx (DTS-HD Master Audio 5.1 by harlettizer)"
        );
    }

    #[test]
    fn a_run_is_asked_for_several_encoders_in_one_option() {
        let cli = Cli::try_parse_from(["omnifrog", "dub", "film.mkv", "--encoder", "hz,iamf"]);
        let Ok(Cli {
            command: Command::Dub { encoder, .. },
            ..
        }) = cli
        else {
            panic!("not read as a dub");
        };
        assert_eq!(encoder.unwrap().codes(), "hz+iamf");
        // One twice, or a name that is no encoder's, is refused by name.
        let refused = |names: &str| {
            Cli::try_parse_from(["omnifrog", "dub", "film.mkv", "--encoder", names])
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        assert!(
            refused("hz,hz").contains("named twice"),
            "{}",
            refused("hz,hz")
        );
        assert!(
            refused("hz,flac").contains("flac"),
            "{}",
            refused("hz,flac")
        );
    }

    /// A step started early rides at the end of the step's own line, or is
    /// the line when the step has none.
    #[test]
    fn a_step_started_early_is_said_after_the_line() {
        let original = Step::SeparateOriginal.label().to_string();
        let line = Line {
            what: "decoding".into(),
            percent: 63,
            text: String::new(),
            step: 1,
            early: vec![(original, 21)],
            open: false,
        };
        assert_eq!(
            line.shown("  decoding: 63 % (5310 / 8400 MB)"),
            "  decoding: 63 % (5310 / 8400 MB) · 2. dialogue out of the original: 21 %"
        );
        assert_eq!(line.shown(""), "  2. dialogue out of the original: 21 %");
    }
}
