//! The long work, run by a second copy of this program.
//!
//! Building the Python environment, downloading gigabytes of models and
//! re-voicing a film take minutes to hours and start programs of their own
//! (pip, ffmpeg, harletty, the inference worker, the encoder). The window
//! hands each of them to a copy of itself started with [`WORKER_FLAG`]: one
//! request as a JSON line on its standard input, one [`Reply`] per line on
//! its standard output. Stopping a run is then killing that copy and
//! everything under it, which the core needs no cancellation for — a job
//! picks up where its manifest says — and a crash in the core ends the
//! run, not the window.

use omnifrog_core::config::{Config, Encoders, Inference};
use omnifrog_core::existing::Replace;
use omnifrog_core::models::{self, Catalogue};
use omnifrog_core::pipeline;
use omnifrog_core::progress::Event;
use omnifrog_core::setup::{self, Gpu};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::PathBuf;

/// The argument that makes this program a worker rather than a window.
pub const WORKER_FLAG: &str = "--worker";

/// What the window asks a worker for.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum Request {
    /// The machine made ready: the inference settings written, the Python
    /// environment built for `gpu`, then the models fetched.
    Setup {
        gpu: String,
        force: bool,
        inference: Option<Inference>,
        fetch: Vec<String>,
    },
    /// Download models, by catalogue key.
    Fetch { keys: Vec<String> },
    /// Re-voice a film.
    Dub(Dub),
}

/// A run, as the window words it; the rest is the configuration's.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Dub {
    pub source: PathBuf,
    #[serde(default)]
    pub more: Vec<PathBuf>,
    pub original: Option<u32>,
    pub dub: Option<u32>,
    pub seconds: Option<f64>,
    /// Where in the film a trial starts, in seconds.
    #[serde(default)]
    pub start: Option<f64>,
    pub mkv: bool,
    /// What to encode with, a track for each.
    pub encoders: Option<Encoders>,
    pub gain_db: f64,
    pub cancel_duplicates: Option<bool>,
    pub out_dir: Option<PathBuf>,
    pub restart: bool,
    /// The tracks made with other settings that may be replaced, once
    /// somebody was shown them.
    #[serde(default)]
    pub replace: Replace,
}

impl Dub {
    /// What the core is asked for, a film each.
    pub fn jobs(&self) -> Vec<pipeline::Options> {
        let options = pipeline::Options {
            source: self.source.clone(),
            original: self.original,
            dub: self.dub,
            seconds: self.seconds,
            start: self.start,
            mkv: self.mkv,
            encoders: self.encoders.clone(),
            gain_db: self.gain_db,
            cancel_duplicates: self.cancel_duplicates,
            out_dir: self.out_dir.clone(),
            restart: self.restart,
            replace: self.replace.clone(),
            ..Default::default()
        };
        let mut jobs = vec![options.clone()];
        jobs.extend(self.more.iter().map(|source| pipeline::Options {
            source: source.clone(),
            original: None,
            dub: None,
            ..options.clone()
        }));
        jobs
    }
}

/// One line of a worker's standard output.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "reply", rename_all = "snake_case")]
pub enum Reply {
    File {
        title: String,
    },
    Progress {
        event: Event,
    },
    /// The work is done; `outputs` are the tracks a run wrote, none for
    /// anything else.
    Done {
        outputs: Vec<PathBuf>,
    },
    Failed {
        error: String,
    },
}

pub fn gpu_from_label(label: &str) -> Gpu {
    match label {
        "cuda" => Gpu::Cuda,
        "rocm" => Gpu::Rocm,
        "mps" => Gpu::Mps,
        "cpu" => Gpu::Cpu,
        _ => Gpu::Auto,
    }
}

/// The worker's whole life: read the request, do it, say how it ended.
pub fn serve() -> std::process::ExitCode {
    let mut line = String::new();
    let mut stdin = std::io::stdin().lock();
    if stdin.read_line(&mut line).is_err() {
        return std::process::ExitCode::FAILURE;
    }
    drop(stdin);
    watch_parent();
    let reply = match serde_json::from_str::<Request>(&line) {
        Err(e) => Reply::Failed {
            error: format!("the window sent a request this worker does not read: {e}"),
        },
        Ok(request) => match std::panic::catch_unwind(|| perform(&request)) {
            Ok(Ok(outputs)) => Reply::Done { outputs },
            Ok(Err(error)) => Reply::Failed { error },
            Err(panic) => Reply::Failed {
                error: format!(
                    "the worker crashed: {}",
                    panic
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| panic.downcast_ref::<&str>().copied())
                        .unwrap_or("no message")
                ),
            },
        },
    };
    let failed = matches!(reply, Reply::Failed { .. });
    send(&reply);
    if failed {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

fn send(reply: &Reply) {
    if let Ok(text) = serde_json::to_string(reply) {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{text}");
        let _ = out.flush();
    }
}

fn perform(request: &Request) -> Result<Vec<PathBuf>, String> {
    // A trace is for the run's log, which the run keeps here: the window
    // has nothing to do with it.
    let progress = |event: Event| {
        if !matches!(event, Event::Trace { .. }) {
            send(&Reply::Progress { event });
        }
    };
    let text = |e: omnifrog_core::Error| e.to_string();
    match request {
        Request::Setup {
            gpu,
            force,
            inference,
            fetch,
        } => {
            let mut config = Config::load().map_err(text)?;
            if let Some(inference) = inference {
                config = Config::update(|c| c.inference = *inference).map_err(text)?;
                progress(Event::message(format!(
                    "inference: {}",
                    config.inference.describe()
                )));
            }
            setup::run(
                &mut config,
                &setup::Options {
                    gpu: gpu_from_label(gpu),
                    python: None,
                    force: *force,
                },
                &progress,
            )
            .map_err(text)?;
            fetch_models(&config, fetch, &progress)?;
            Ok(Vec::new())
        }
        Request::Fetch { keys } => {
            let config = Config::load().map_err(text)?;
            fetch_models(&config, keys, &progress)?;
            Ok(Vec::new())
        }
        Request::Dub(dub) => {
            let config = Config::load().map_err(text)?;
            let jobs = dub.jobs();
            let mut last = Vec::new();
            pipeline::run_series(
                &config,
                &jobs,
                &progress,
                |i, path| {
                    if jobs.len() > 1 {
                        let name = path.file_name().unwrap_or_default().to_string_lossy();
                        send(&Reply::File {
                            title: format!("{}/{} · {name}", i + 1, jobs.len()),
                        });
                    }
                },
                |outcome| {
                    if jobs.len() > 1 {
                        for output in &outcome.outputs {
                            progress(Event::message(format!("Wrote {}", output.display())));
                        }
                    }
                    last = outcome.outputs.clone();
                },
            )
            .map_err(text)?;
            Ok(last)
        }
    }
}

fn fetch_models(
    config: &Config,
    keys: &[String],
    progress: &(dyn Fn(Event) + Sync),
) -> Result<(), String> {
    if keys.is_empty() {
        return Ok(());
    }
    let catalogue = Catalogue::load().map_err(|e| e.to_string())?;
    for key in keys {
        let model = catalogue.get(key).map_err(|e| e.to_string())?;
        if model.local(config).all_present() {
            progress(Event::message(format!("{key}: already on disk")));
            continue;
        }
        progress(Event::message(format!("fetching {key} — {}", model.name)));
        models::fetch(model, config, progress).map_err(|e| format!("fetching {key}: {e}"))?;
    }
    Ok(())
}

/// When the window goes away without stopping the worker — it crashed, it
/// was killed — its end of the pipe closes; the worker then stops too, with
/// everything it started. (On Windows the job object does it: the window's
/// handle to it was the last one.)
fn watch_parent() {
    std::thread::spawn(|| {
        let mut sink = Vec::new();
        let _ = std::io::Read::read_to_end(&mut std::io::stdin().lock(), &mut sink);
        #[cfg(unix)]
        // SAFETY: plain calls; the group is signalled only when this worker
        // leads it, as the window starts it — never the group of a shell
        // that started a worker by hand.
        unsafe {
            if libc::getpgrp() == libc::getpid() {
                libc::kill(0, libc::SIGTERM);
            }
        }
        std::process::exit(1);
    });
}
