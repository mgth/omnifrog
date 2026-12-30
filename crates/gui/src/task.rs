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
use omnifrog_core::existing::{Existing, Replace};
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
    /// Re-voice a film, or ask first ([`Reply::Ask`]).
    Dub(Box<Dub>),
}

/// A run, as the window words it; the rest is its configuration's.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Dub {
    /// The window's when the run was asked for. The file may be another by
    /// the time a worker reads it, and what was looked for and agreed to
    /// goes with these settings.
    pub config: Config,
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
    /// The tracks made with other settings that may be replaced; `None`
    /// until somebody was asked.
    #[serde(default)]
    pub replace: Option<Replace>,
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
            replace: self.replace.clone().unwrap_or_default(),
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

/// A run that did not start, and the tracks made with other settings that
/// are where it would write its own.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asked {
    pub dub: Dub,
    pub existing: Vec<Existing>,
}

impl Asked {
    /// The run to start: `replace` is for the tracks that were shown, and
    /// for no other.
    pub fn answered(self, replace: bool) -> Dub {
        let replace = match replace {
            true => Replace::These(self.existing),
            false => Replace::Nothing,
        };
        Dub {
            replace: Some(replace),
            ..self.dub
        }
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
    /// What to ask before the run is started again with the answer: this one
    /// is then done, having written nothing.
    Ask(Box<Asked>),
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
        Ok(request) => match std::panic::catch_unwind(|| perform(&request, &send)) {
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

fn perform(request: &Request, send: &(dyn Fn(&Reply) + Sync)) -> Result<Vec<PathBuf>, String> {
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
            let jobs = dub.jobs();
            // Here and not in the window, which may not be on screen to go
            // on from there when there is nothing to ask.
            if dub.replace.is_none() {
                progress(Event::message("looking at the tracks already there"));
                let existing = pipeline::existing(&dub.config, &jobs);
                if !existing.is_empty() {
                    let dub = Dub::clone(dub);
                    send(&Reply::Ask(Box::new(Asked { dub, existing })));
                    return Ok(Vec::new());
                }
            }
            let mut last = Vec::new();
            pipeline::run_series(
                &dub.config,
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

#[cfg(test)]
pub mod tests {
    use super::*;
    use omnifrog_core::config::{Encoder, Engine, IamfCodec, Remote};
    use omnifrog_core::tls::{Group, Suite, Tls};

    /// Held by the test that changes the environment, and by the one that
    /// reads the catalogue it names.
    pub static ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The settings reach the worker as the window has them, on the one line
    /// it reads.
    #[test]
    fn a_run_takes_its_configuration_to_the_worker() {
        let mut config = Config {
            work_dir: Some("/films/the work é".into()),
            models_dir: Some("/models".into()),
            python: Some("/venv/bin/python".into()),
            msst_dir: Some("/msst".into()),
            encoders: "iamf,hz,dee".parse().unwrap(),
            hz_opts: "--gpu hip --title 'a \"b\"'".into(),
            dee_elements: Some(14),
            joc_opts: "--bitrate 640".into(),
            dts_opts: "--layout 7.1".into(),
            iamf_opts: "--dialnorm -20\n--frame-size 960".into(),
            iamf_codecs: "flac,opus".parse().unwrap(),
            iamf_bitrate: 96,
            iamf_bits: Some(24),
            cancel_duplicates: false,
            keep_work: true,
            remotes: vec![
                Remote::new("user@gpu-box"),
                Remote {
                    host: "other".into(),
                    command: "DATA=/srv /opt/omnifrog".into(),
                    idle_below_gib: 0.1,
                    batch_size: 0,
                },
            ],
            tls: Tls {
                groups: vec![Group::P384, Group::X25519Mlkem768],
                suites: vec![Suite::Aes128Gcm],
            },
            inference: Inference {
                engine: Engine::Msst,
                overlap: 5,
                block_seconds: 60,
                batch_size: 0,
            },
            pairs: omnifrog_core::config::Pairs::ALL,
            ..Config::default()
        };
        config.models.vo = "one".into();
        config.models.vf = "two".into();
        let tools = &mut config.tools;
        for (n, tool) in [
            &mut tools.ffmpeg,
            &mut tools.ffprobe,
            &mut tools.mkvmerge,
            &mut tools.harletty,
            &mut tools.harlettizer,
            &mut tools.dee,
            &mut tools.wine,
        ]
        .into_iter()
        .enumerate()
        {
            *tool = Some(format!("/tools/{n}").into());
        }
        config.extra.insert("later".into(), vec![1, 2].into());
        let one = Config {
            encoders: Encoder::Joc.into(),
            iamf_codecs: IamfCodec::Opus.into(),
            ..config.clone()
        };
        for config in [config, one, Config::default()] {
            let dub = Dub {
                config: config.clone(),
                ..Default::default()
            };
            let line = serde_json::to_string(&Request::Dub(Box::new(dub))).unwrap();
            assert!(!line.contains('\n'), "{line}");
            let Request::Dub(read) = serde_json::from_str(&line).unwrap() else {
                panic!("{line}");
            };
            assert_eq!(read.config, config);
            assert_eq!(read.replace, None);
        }
        // Without one it is not a run on the defaults.
        let mut bare = serde_json::to_value(Dub::default()).unwrap();
        bare.as_object_mut().unwrap().remove("config");
        let refused = serde_json::from_value::<Dub>(bare).unwrap_err();
        assert!(refused.to_string().contains("config"), "{refused}");
    }

    /// Two films of one name, refused for the folder they would share: the
    /// run's own, not the file's.
    #[test]
    fn a_run_is_made_with_the_configuration_it_came_with() {
        let dub = Dub {
            config: Config {
                work_dir: Some("/carried".into()),
                ..Config::default()
            },
            source: "/films/one/film.mkv".into(),
            more: vec!["/films/two/film.mkv".into()],
            replace: Some(Replace::Nothing),
            ..Default::default()
        };
        let refused = perform(&Request::Dub(Box::new(dub)), &|_| ()).unwrap_err();
        let folder = PathBuf::from("/carried").join("");
        assert!(refused.contains(&folder.display().to_string()), "{refused}");
    }

    /// One worker looks and runs: with nothing in the way it goes on by
    /// itself. It looks, too, with the configuration it came with, whose
    /// tools are the only ones that read this film.
    #[cfg(unix)]
    #[test]
    fn a_run_goes_on_by_itself_unless_there_is_something_to_ask() {
        let dir = std::env::temp_dir().join(format!("omnifrog-ask-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // ffprobe, and harletty about the first track.
        // Written by another process: none started here holds it open.
        let script = r#"cat > tool <<'end'
#!/bin/sh
case " $* " in
*" truehd "*) echo '{"schema":1,"channels":8,"spatial":{"label":"scene"}}' ;;
*) echo '{"streams":[
{"index":0,"codec_type":"audio","codec_name":"truehd","channels":8},
{"index":1,"codec_type":"audio","codec_name":"ac3","channels":2}],"format":{"duration":"1"}}' ;;
esac
end
chmod +x tool; : > film.mkv"#;
        let mut write = std::process::Command::new("sh");
        write.arg("-c").arg(script).current_dir(&dir);
        assert!(write.status().unwrap().success());

        let tool = Some(dir.join("tool"));
        let mut dub = Dub {
            source: dir.join("film.mkv"),
            original: Some(1),
            dub: Some(2),
            ..Default::default()
        };
        dub.config.work_dir = Some(dir.join("work"));
        dub.config.tools.ffprobe = tool.clone();
        dub.config.tools.ffmpeg = tool.clone();
        dub.config.tools.harletty = tool;
        dub.config.tools.harlettizer = Some(dir.join("none"));
        // What it says, what it asks, and whether the run began.
        let worker = |dub: &Dub| {
            let lines = std::sync::Mutex::new(Vec::new());
            let result = perform(&Request::Dub(Box::new(dub.clone())), &|reply| {
                let line = serde_json::to_string(reply).unwrap();
                lines.lock().unwrap().push(line);
            });
            let lines = lines.into_inner().unwrap();
            let asked = lines
                .iter()
                .find_map(|line| match serde_json::from_str(line).unwrap() {
                    Reply::Ask(asked) => Some(*asked),
                    _ => None,
                });
            let ran = lines.iter().any(|line| line.contains("original: track 1"));
            // No run goes far without an encoder.
            assert_eq!(result.is_err(), ran, "{result:?}");
            (lines.join("\n"), asked, ran)
        };
        // Named by the catalogue the worker reads, which may be the user's.
        let _held = ENVIRONMENT.lock();
        let catalogue = Catalogue::load().unwrap();
        let code = |key: &str| catalogue.get(key).unwrap().code.clone();
        let models = &dub.config.models;
        let codes = format!("{}-{}", code(&models.vo), code(&models.vf));
        let usual = dir.join(format!("film.Omnifrog-{codes}-hz.mka"));
        std::fs::write(&usual, "from elsewhere").unwrap();
        let (said, asked, ran) = worker(&dub);
        assert!(said.contains("looking at the tracks"), "{said}");
        assert!(!ran && !dir.join("work").exists(), "{said}");
        let asked = asked.unwrap();
        assert_eq!(asked.existing.len(), 1);
        assert_eq!(asked.existing[0].path, usual);
        assert_eq!(asked.dub.config, dub.config);

        // Answered, it does not ask again.
        for replace in [true, false] {
            let (said, again, ran) = worker(&asked.clone().answered(replace));
            assert!(again.is_none() && ran, "{said}");
            assert!(!said.contains("looking at the tracks"), "{said}");
        }
        // A date from before 1970 is asked about like any other.
        let file = std::fs::File::options().write(true).open(&usual).unwrap();
        let old = std::time::UNIX_EPOCH - std::time::Duration::from_secs(1);
        file.set_modified(old).unwrap();
        let (said, old, ran) = worker(&dub);
        assert!(!ran, "{said}");
        let old = old.unwrap().existing.remove(0).stamp.unwrap();
        assert_eq!(old.1, Some(-1_000_000));
        assert_eq!(std::fs::read_to_string(&usual).unwrap(), "from elsewhere");

        std::fs::remove_file(&usual).unwrap();
        let (said, asked, ran) = worker(&dub);
        assert!(asked.is_none() && ran, "{said}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
