//! What is installed, what is missing, and whether a run could start.

use crate::config::{Config, Encoder};
use crate::gpu::{self, Gpus};
use crate::models::Catalogue;
use crate::{encode, rocm, run, setup, tools, worker};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    Ok,
    Warning,
    Missing,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub name: String,
    pub status: Status,
    pub detail: String,
    /// It is about an encoder: only a run with a stream of that encoder's
    /// to make needs it, and the pipeline knows which streams an earlier
    /// run left. It refuses such a run itself, before anything starts.
    pub encoding: bool,
}

impl Check {
    /// Something is missing that no run does without.
    fn blocks(&self) -> bool {
        self.status == Status::Missing && !self.encoding
    }
}

/// Whether a run may be started, as far as `checks` can tell: nothing is
/// missing but, at most, what an encoder needs.
pub fn can_start(checks: &[Check]) -> bool {
    !checks.iter().any(Check::blocks)
}

fn check(name: &str, status: Status, detail: impl Into<String>) -> Check {
    Check {
        name: name.to_string(),
        status,
        detail: detail.into(),
        encoding: false,
    }
}

/// Every check, in the order a person would fix them.
pub fn run(config: &Config) -> Vec<Check> {
    let mut checks = Vec::new();

    let path = Config::path();
    checks.push(check(
        "config",
        if path.is_file() {
            Status::Ok
        } else {
            Status::Warning
        },
        if path.is_file() {
            path.display().to_string()
        } else {
            format!("{} (absent: defaults in use)", path.display())
        },
    ));

    let device = setup::device();
    let advice = setup::recommend(&device);
    checks.push(check(
        "device",
        if device.gpu == setup::Gpu::Cpu {
            Status::Warning
        } else {
            Status::Ok
        },
        format!(
            "{} — for it: {}{}",
            device.describe(),
            advice.inference.describe(),
            if config.inference == advice.inference {
                " (configured)".to_string()
            } else {
                format!(" (configured: {})", config.inference.describe())
            }
        ),
    ));

    // A ROCm override the card cannot run resets the GPU at the first copy:
    // broken, like a tool that cannot start.
    let rocm = rocm::check();
    if let Some(report) = &rocm {
        checks.push(check(
            "rocm arch",
            if report.broken.is_some() {
                Status::Missing
            } else if report.warnings.is_empty() {
                Status::Ok
            } else {
                Status::Warning
            },
            report.detail(),
        ));
    }
    let override_broken = rocm.is_some_and(|report| report.broken.is_some());

    let work = config.work_dir();
    checks.push(work_dir(
        &work,
        work.is_dir(),
        work.parent().is_some_and(|p| p.is_dir()),
        config.encoders.contains(Encoder::Dee),
    ));

    for tool in tools::Tool::here() {
        let needed = match tool {
            // Every encoder but Dee is harlettizer.
            tools::Tool::Harlettizer => config.encoders.iter().any(|e| e != Encoder::Dee),
            tools::Tool::Dee => config.encoders.contains(Encoder::Dee),
            tools::Tool::Wine => {
                config.encoders.contains(Encoder::Dee)
                    && tools::find(config, tools::Tool::Dee).is_some_and(|d| tools::needs_wine(&d))
            }
            _ => true,
        };
        let found = tool_check(config, tool, needed);
        let usable = found.status == Status::Ok;
        checks.push(found);
        if tool == tools::Tool::Harlettizer
            && usable
            && let Some(harlettizer) = tools::find(config, tool)
        {
            checks.push(iamf(config, &harlettizer));
            for encoder in [Encoder::Joc, Encoder::Dtsx] {
                checks.push(rendering(config, &harlettizer, encoder));
            }
            // Asked only for a format that wants a GPU.
            if config
                .encoders
                .iter()
                .any(|e| gpu_asked(config, e).is_some())
            {
                checks.extend(gpu_settings(config, &Gpus::of(Some(&harlettizer))));
            }
        }
    }

    let python = config.python();
    if python.is_file() {
        match torch_report(&python, &config.msst_dir(), override_broken) {
            Ok(report) => checks.push(check(
                "python",
                Status::Ok,
                format!("{report} — {}", python.display()),
            )),
            Err(detail) => checks.push(check(
                "python",
                Status::Missing,
                format!("{} — {detail}", python.display()),
            )),
        }
    } else {
        checks.push(check(
            "python",
            Status::Missing,
            format!("{} absent: run `setup`", python.display()),
        ));
    }

    let msst = config.msst_dir();
    checks.push(check(
        "msst",
        if msst.join("inference.py").is_file() {
            Status::Ok
        } else {
            Status::Missing
        },
        if msst.join("inference.py").is_file() {
            msst.display().to_string()
        } else {
            format!("{} has no inference.py: run `setup`", msst.display())
        },
    ));

    match worker::ensure() {
        Ok(path) => checks.push(check("worker", Status::Ok, path.display().to_string())),
        Err(e) => checks.push(check("worker", Status::Missing, e.to_string())),
    }

    match Catalogue::load() {
        Ok(catalogue) => {
            for (what, key) in [
                ("model vo", &config.models.vo),
                ("model vf", &config.models.vf),
            ] {
                match catalogue.get(key) {
                    Ok(model) => {
                        let local = model.local(config);
                        let missing = local.missing();
                        checks.push(check(
                            what,
                            if missing.is_empty() {
                                Status::Ok
                            } else {
                                Status::Warning
                            },
                            if missing.is_empty() {
                                format!("{key} — {} ({})", model.name, local.checkpoint.display())
                            } else {
                                format!(
                                    "{key} — {}: {} to fetch (`models fetch`)",
                                    model.name,
                                    missing.len()
                                )
                            },
                        ));
                    }
                    Err(_) => checks.push(check(
                        what,
                        Status::Missing,
                        format!("`{key}` is not in the catalogue"),
                    )),
                }
            }
        }
        Err(e) => checks.push(check("catalogue", Status::Missing, e.to_string())),
    }
    checks
}

/// The jobs' directory: `there` already, or to be created in a `parent` that
/// is, and one Dee can open when the configuration encodes with it (`dee`).
fn work_dir(work: &Path, there: bool, parent: bool, dee: bool) -> Check {
    let plain = work.to_str().is_some_and(|s| s.is_ascii());
    let note = match (there, plain) {
        (true, true) => "",
        (true, false) => " (not ASCII: Dee cannot use it)",
        (false, true) => " (will be created)",
        (false, false) => " (will be created; not ASCII: Dee cannot use it)",
    };
    check(
        "work dir",
        if (there || parent) && (plain || !dee) {
            Status::Ok
        } else {
            Status::Warning
        },
        format!("{}{note}", work.display()),
    )
}

/// Where an external program is, and whether it starts: a file found is not
/// yet a program — a library or an archive chosen by mistake, or a build
/// for another system, is there and cannot run.
fn tool_check(config: &Config, tool: tools::Tool, needed: bool) -> Check {
    let check = |status, detail| Check {
        encoding: tool.encodes(),
        ..check(tool.name(), status, detail)
    };
    let missing = if needed {
        Status::Missing
    } else {
        Status::Warning
    };
    let not_needed = if needed {
        ""
    } else {
        " — not needed by what the configuration encodes with"
    };
    let Some(found) = tools::find(config, tool) else {
        return check(
            missing,
            format!("not found ({}){not_needed}", tool.purpose()),
        );
    };
    let broken = |why: String| {
        let hint = tool
            .which_file()
            .map(|hint| format!(" — {hint}"))
            .unwrap_or_default();
        check(
            missing.clone(),
            format!("{} — {why}{hint}{not_needed}", found.display()),
        )
    };
    if let Some(why) = tools::not_a_program(&found) {
        return broken(why.to_string());
    }
    // Asking costs a start of the program — not worth it for a tool
    // nothing uses.
    if !needed {
        return check(Status::Ok, found.display().to_string());
    }
    match tools::version(&found, tool) {
        tools::Version::CannotStart(why) => broken(format!("cannot start: {why}")),
        tools::Version::Failed(why) => broken(format!("does not work: {why}")),
        tools::Version::Started(version) if !version.is_empty() => {
            check(Status::Ok, format!("{version} — {}", found.display()))
        }
        tools::Version::Started(_) | tools::Version::NotAsked => {
            check(Status::Ok, found.display().to_string())
        }
    }
}

/// Whether the harlettizer found writes IAMF into an `.mka`, and in which
/// of the two modes: missing when a configured encoder needs what it
/// lacks, a note otherwise.
fn iamf(config: &Config, harlettizer: &Path) -> Check {
    let check = |status, detail: &str| Check {
        encoding: true,
        ..check("iamf", status, detail)
    };
    let help = match encode::iamf_help(harlettizer, encode::HELP) {
        Ok(help) => help,
        Err(e) if config.encoders.any_iamf() => {
            return check(Status::Missing, &e.to_string());
        }
        Err(e) => {
            return check(
                Status::Warning,
                &format!("{e} — not needed by what the configuration encodes with"),
            );
        }
    };
    let (has, lacks): (Vec<Encoder>, Vec<Encoder>) = [Encoder::Iamf, Encoder::IamfBed]
        .into_iter()
        .partition(|encoder| encode::iamf_mode(harlettizer, &help, *encoder).is_ok());
    let flags = |encoders: &[Encoder]| {
        encoders
            .iter()
            .map(|encoder| {
                format!(
                    "{} (encoder: {})",
                    encode::voices_flag(*encoder).unwrap_or_default(),
                    encoder.code()
                )
            })
            .collect::<Vec<_>>()
    };
    let detail = match (flags(&has).as_slice(), flags(&lacks).as_slice()) {
        (_, []) => {
            return check(
                Status::Ok,
                "harlettizer writes IAMF into .mka, the voices panned onto the objects (encoder: \
                 iamf) or on the bed (encoder: iamf-bed)",
            );
        }
        ([], lacking) => format!(
            "{}: its `iamf` has neither {}",
            harlettizer.display(),
            lacking.join(" nor ")
        ),
        (having, lacking) => format!(
            "{}: its `iamf` has no {}, only {}",
            harlettizer.display(),
            lacking.join(", "),
            having.join(", ")
        ),
    };
    if lacks.iter().any(|lacked| config.encoders.contains(*lacked)) {
        check(Status::Missing, &detail)
    } else {
        check(
            Status::Warning,
            &format!("{detail} — not needed by what the configuration encodes with"),
        )
    }
}

/// Whether the harlettizer found writes what `encoder` asks for — E-AC-3
/// with joint object coding, or DTS:X: missing when the configuration names
/// that encoder and this harlettizer is from before it, a note otherwise.
fn rendering(config: &Config, harlettizer: &Path, encoder: Encoder) -> Check {
    let name = encoder.code();
    let check = |name, status, detail: String| Check {
        encoding: true,
        ..check(name, status, detail)
    };
    match encode::render_help(harlettizer, encoder, encode::HELP) {
        Ok(_) => check(
            name,
            Status::Ok,
            format!(
                "harlettizer writes {} (encoder: {name})",
                written_as(encoder)
            ),
        ),
        Err(e) if config.encoders.contains(encoder) => check(name, Status::Missing, e.to_string()),
        Err(e) => check(
            name,
            Status::Warning,
            format!("{e} — not needed by what the configuration encodes with"),
        ),
    }
}

/// The end of the name of a check on a format's `--gpu`.
const GPU_SETTING: &str = " gpu";

impl Check {
    /// Whether it is about how a format is set, which is changed where the
    /// format is, rather than about what is installed.
    pub fn is_setting(&self) -> bool {
        self.name.ends_with(GPU_SETTING)
    }
}

fn gpu_asked(config: &Config, encoder: Encoder) -> Option<String> {
    gpu::asked(encoder, config.encoder_opts(encoder))
}

/// For each format that is on and told to use a GPU, whether it can.
fn gpu_settings(config: &Config, gpus: &Gpus) -> Vec<Check> {
    config
        .encoders
        .iter()
        .filter_map(|encoder| {
            let mode = gpu_asked(config, encoder)?;
            let name = format!("{}{GPU_SETTING}", encoder.code());
            let found = match gpus.refusal(encoder, config.encoder_opts(encoder)) {
                Some(why) => check(&name, Status::Missing, why),
                None => check(
                    &name,
                    Status::Ok,
                    format!("harlettizer computes on it ({mode})"),
                ),
            };
            Some(Check {
                encoding: true,
                ..found
            })
        })
        .collect()
}

/// What a rendering encoder writes, as [`rendering`] says it.
fn written_as(encoder: Encoder) -> &'static str {
    match encoder {
        Encoder::Joc => "E-AC-3 with joint object coding",
        _ => "DTS-HD Master Audio with the DTS:X extension, 7.1.4",
    }
}

/// torch's version and device, with MSST importable, from the venv itself.
/// Under a ROCm override the card cannot run (`without_override`), torch
/// is asked without any (`HSA_OVERRIDE_GFX_VERSION` and each node's
/// `HSA_OVERRIDE_GFX_VERSION_<n>`): the `rocm arch` check already says it
/// is broken.
fn torch_report(python: &Path, msst: &Path, without_override: bool) -> Result<String, String> {
    let mut c = run::command(python);
    c.arg("-c")
        .arg("import sys, torch; sys.path.insert(0, sys.argv[1]); dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; hip = getattr(torch.version, 'hip', None); print(f\"torch {torch.__version__}, device {dev}\" + (f\" (ROCm {hip})\" if hip else ''))")
        .arg(msst)
        .env("PYTHONWARNINGS", "ignore");
    if without_override {
        // Every card's override and each node's own.
        for (key, _) in std::env::vars_os() {
            if key.to_str().is_some_and(rocm::is_override) {
                c.env_remove(&key);
            }
        }
    }
    let report = run::output(c);
    let report = if without_override {
        report.map(|r| format!("{r} (asked without the {} variables)", rocm::OVERRIDE))
    } else {
        report
    };
    report.map_err(|e| match e {
        crate::Error::Command { detail, .. } => detail
            .lines()
            .last()
            .unwrap_or("torch does not import")
            .to_string(),
        other => other.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::Tool;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("omnifrog-doctor-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A directory Dee cannot open is a warning when a run would use Dee: it
    /// is refused at the encode, and what is fine is folded in the window.
    #[test]
    fn a_work_directory_dee_cannot_open_is_a_warning_with_dee() {
        use Status::{Ok, Warning};
        let (plain, accented) = ("/films (1)/work", "/séances/work");
        let refused = " (not ASCII: Dee cannot use it)";
        let new = " (will be created)";
        let both = " (will be created; not ASCII: Dee cannot use it)";
        for (work, there, parent, dee, status, note) in [
            (plain, true, true, true, Ok, ""),
            (accented, true, true, false, Ok, refused),
            (accented, true, true, true, Warning, refused),
            (plain, false, true, true, Ok, new),
            (accented, false, true, false, Ok, both),
            (accented, false, true, true, Warning, both),
            (plain, false, false, false, Warning, new),
        ] {
            let said = work_dir(Path::new(work), there, parent, dee);
            assert_eq!(said.status, status, "{}, Dee: {dee}", said.detail);
            assert_eq!(said.detail, format!("{work}{note}"));
        }
    }

    fn harletty_at(path: PathBuf) -> Config {
        let mut config = Config::default();
        config.tools.harletty = Some(path);
        config
    }

    #[test]
    fn a_format_told_to_use_a_gpu_that_is_not_there_is_missing() {
        use crate::gpu::Mode;
        let config = Config {
            encoders: "hz,joc,dee".parse().unwrap(),
            hz_opts: "--gpu hip".into(),
            joc_opts: "--bitrate 768 --gpu cuda".into(),
            // Off: how it is set is of no matter.
            dts_opts: "--gpu cuda".into(),
            ..Config::default()
        };
        let amd = Gpus {
            built: Some(vec![Mode::Hip]),
            cards: vec![Mode::Hip],
        };
        let checks = gpu_settings(&config, &amd);
        let said: Vec<_> = checks
            .iter()
            .map(|c| (c.name.as_str(), &c.status))
            .collect();
        assert_eq!(
            said,
            [("hz gpu", &Status::Ok), ("joc gpu", &Status::Missing)]
        );
        assert!(checks.iter().all(Check::is_setting));
        assert!(
            checks[1].detail.contains("no NVIDIA card"),
            "{}",
            checks[1].detail
        );
    }

    #[test]
    fn a_file_that_cannot_start_is_missing_not_ok() {
        let dir = scratch("start");
        // Text, and on Unix not executable: neither system can start it.
        let path = dir.join(format!("harletty{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&path, "not a program\n").unwrap();
        let found = tool_check(&harletty_at(path.clone()), Tool::Harletty, true);
        assert_eq!(found.status, Status::Missing, "{}", found.detail);
        assert!(found.detail.contains("cannot start"), "{}", found.detail);
        #[cfg(windows)]
        assert!(
            found.detail.contains("not a Windows program")
                && (found.detail.contains("(os error 193)")
                    || found.detail.contains("(os error 216)")),
            "{}",
            found.detail
        );
        assert!(
            found.detail.contains(&path.display().to_string()),
            "{}",
            found.detail
        );
        assert!(found.detail.contains("harletty-cli"), "{}", found.detail);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_library_is_refused_without_starting_it() {
        let dir = scratch("library");
        let path = dir.join("harletty_bridge.dll");
        std::fs::write(&path, "").unwrap();
        let config = harletty_at(path);
        let needed = tool_check(&config, Tool::Harletty, true);
        assert_eq!(needed.status, Status::Missing);
        assert!(needed.detail.contains("a library"), "{}", needed.detail);
        let unused = tool_check(&config, Tool::Harletty, false);
        assert_eq!(unused.status, Status::Warning);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_program_that_starts_is_ok_even_when_it_prints_nothing() {
        // This test binary starts, rejects the version flag and prints
        // nothing on its standard output.
        let config = harletty_at(std::env::current_exe().unwrap());
        let found = tool_check(&config, Tool::Harletty, true);
        assert_eq!(found.status, Status::Ok, "{}", found.detail);
    }

    #[test]
    fn a_configured_path_that_is_not_there_is_missing() {
        let config = harletty_at(scratch("absent").join("harletty"));
        let found = tool_check(&config, Tool::Harletty, true);
        assert_eq!(found.status, Status::Missing);
        assert!(found.detail.starts_with("not found"), "{}", found.detail);
    }

    #[test]
    fn a_missing_encoder_is_reported_and_stops_no_run_from_starting() {
        let dir = scratch("encoders");
        let mut config = Config {
            encoders: "hz,dee,iamf".parse().unwrap(),
            ..Default::default()
        };
        let absent = Some(dir.join("absent"));
        config.tools.harlettizer = absent.clone();
        config.tools.dee = absent.clone();
        config.tools.wine = absent;
        let mut checks: Vec<Check> = [Tool::Harlettizer, Tool::Dee, Tool::Wine]
            .into_iter()
            .map(|tool| tool_check(&config, tool, true))
            .collect();
        // This test binary is a harlettizer without an `iamf`.
        checks.push(iamf(&config, &std::env::current_exe().unwrap()));
        for check in &checks {
            assert_eq!(check.status, Status::Missing, "{}", check.name);
            assert!(check.encoding, "{}", check.name);
        }
        assert!(can_start(&checks));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A Wine that starts and fails is no Wine to run Dee with: missing,
    /// with what it said.
    #[cfg(unix)]
    #[test]
    fn a_wine_that_starts_and_fails_is_reported_missing() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("wine-fails");
        let wine = dir.join("wine");
        std::fs::write(&wine, "#!/bin/sh\necho no loader >&2\nexit 127\n").unwrap();
        std::fs::set_permissions(&wine, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut config = Config::default();
        config.tools.wine = Some(wine);
        let check = tool_check(&config, Tool::Wine, true);
        assert_eq!(check.status, Status::Missing, "{}", check.detail);
        assert!(check.detail.contains("no loader"), "{}", check.detail);
        assert!(check.encoding);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_rendering_command_is_an_encoders_check_too() {
        let config = Config {
            encoders: "joc,dtsx".parse().unwrap(),
            ..Default::default()
        };
        // This test binary is a harlettizer with neither command.
        let harlettizer = std::env::current_exe().unwrap();
        let checks: Vec<Check> = [Encoder::Joc, Encoder::Dtsx]
            .into_iter()
            .map(|encoder| rendering(&config, &harlettizer, encoder))
            .collect();
        for check in &checks {
            assert_eq!(check.status, Status::Missing, "{}", check.name);
            assert!(check.encoding, "{}", check.name);
        }
        assert!(can_start(&checks));
    }

    #[test]
    fn anything_else_that_is_missing_stops_every_run() {
        let absent = Some(scratch("others").join("absent"));
        let mut config = Config::default();
        config.tools.ffmpeg = absent.clone();
        config.tools.ffprobe = absent.clone();
        config.tools.mkvmerge = absent.clone();
        config.tools.harletty = absent;
        let mut checks: Vec<Check> = [Tool::Ffmpeg, Tool::Ffprobe, Tool::Mkvmerge, Tool::Harletty]
            .into_iter()
            .map(|tool| tool_check(&config, tool, true))
            .collect();
        // As `run` builds the checks that are not of a tool.
        for name in [
            "rocm arch",
            "python",
            "msst",
            "worker",
            "model vo",
            "catalogue",
        ] {
            checks.push(check(name, Status::Missing, ""));
        }
        for check in checks {
            assert_eq!(check.status, Status::Missing, "{}", check.name);
            assert!(!can_start(std::slice::from_ref(&check)), "{}", check.name);
        }
        // What is only worth a warning never did.
        assert!(can_start(&[check("work dir", Status::Warning, "")]));
        let _ = std::fs::remove_dir_all(scratch("others"));
    }
}
