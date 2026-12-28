//! Where the external programs are.
//!
//! Three places, in order: the path the configuration gives, a `tools`
//! directory beside this executable (how a bundle ships them), then `PATH`.
//! Nothing is downloaded: a decoder is a thing to install, not to fetch
//! behind the user's back.

use crate::config::{Config, expand};
use crate::{Error, Result, run};
use std::path::{Path, PathBuf};
use std::process::Stdio;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tool {
    Ffmpeg,
    Ffprobe,
    Mkvmerge,
    Harletty,
    Harlettizer,
    Dee,
    Wine,
}

impl Tool {
    pub const ALL: [Tool; 7] = [
        Tool::Ffmpeg,
        Tool::Ffprobe,
        Tool::Mkvmerge,
        Tool::Harletty,
        Tool::Harlettizer,
        Tool::Dee,
        Tool::Wine,
    ];

    /// The tools this platform uses: all of them, but Wine only where a
    /// Windows `dee.exe` needs it — not on Windows itself.
    pub fn here() -> impl Iterator<Item = Tool> {
        Self::ALL
            .into_iter()
            .filter(|tool| !(cfg!(windows) && *tool == Tool::Wine))
    }

    /// The program's name on disk, without the platform's extension.
    pub fn name(self) -> &'static str {
        match self {
            Tool::Ffmpeg => "ffmpeg",
            Tool::Ffprobe => "ffprobe",
            Tool::Mkvmerge => "mkvmerge",
            Tool::Harletty => "harletty",
            Tool::Harlettizer => "harlettizer",
            Tool::Dee => "dee",
            Tool::Wine => "wine",
        }
    }

    /// What it is for, one line.
    pub fn purpose(self) -> &'static str {
        match self {
            Tool::Ffmpeg => "demuxes the tracks and splits the dubbed track into channels",
            Tool::Ffprobe => "lists the tracks of the source",
            Tool::Mkvmerge => "writes the .mka / .mkv",
            Tool::Harletty => {
                "decodes the original (TrueHD Atmos, E-AC-3 JOC, DTS:X, Auro-3D) into a master set"
            }
            Tool::Harlettizer => {
                "encodes the re-voiced master as TrueHD Atmos (encoder: hz), E-AC-3 with joint object coding (joc), DTS:X (dtsx) or IAMF (iamf or iamf-bed)"
            }
            Tool::Dee => "an encoder you supply (encoder: dee)",
            Tool::Wine => "runs dee.exe on Linux",
        }
    }

    /// Which file to choose, for a tool whose release ships other files
    /// beside it that are easy to take for it.
    pub fn which_file(self) -> Option<String> {
        match self {
            Tool::Harletty => Some(format!(
                "harletty{} is in the harletty-cli archive of a harletty-bridge release; the \
                 harletty-bridge archive holds only libraries",
                std::env::consts::EXE_SUFFIX
            )),
            _ => None,
        }
    }

    /// Whether only an encoder runs it: a run with no stream of that
    /// encoder's to make does without.
    pub fn encodes(self) -> bool {
        matches!(self, Tool::Harlettizer | Tool::Dee | Tool::Wine)
    }

    fn configured(self, config: &Config) -> Option<&PathBuf> {
        let t = &config.tools;
        match self {
            Tool::Ffmpeg => t.ffmpeg.as_ref(),
            Tool::Ffprobe => t.ffprobe.as_ref(),
            Tool::Mkvmerge => t.mkvmerge.as_ref(),
            Tool::Harletty => t.harletty.as_ref(),
            Tool::Harlettizer => t.harlettizer.as_ref(),
            Tool::Dee => t.dee.as_ref(),
            Tool::Wine => t.wine.as_ref(),
        }
    }

    /// Whether a failed answer to the version flag means the program does
    /// not work. Wine's does: a launcher whose loader or installation is
    /// broken starts, says so and fails. The others are only asked what
    /// they are, and one that will not say may still do its work.
    fn must_answer_its_version(self) -> bool {
        self == Tool::Wine
    }

    /// The argument that makes the program print its version, if it has one.
    fn version_flag(self) -> Option<&'static str> {
        match self {
            Tool::Ffmpeg | Tool::Ffprobe => Some("-version"),
            // Wine takes a single dash for a program to run, and sets its
            // prefix up to look for it.
            Tool::Mkvmerge | Tool::Harletty | Tool::Harlettizer | Tool::Wine => Some("--version"),
            Tool::Dee => None,
        }
    }
}

/// The program, wherever it is; `None` when it is nowhere.
pub fn find(config: &Config, tool: Tool) -> Option<PathBuf> {
    if let Some(path) = tool.configured(config) {
        let path = expand(path);
        return path.is_file().then_some(path);
    }
    if let Some(beside) = beside_executable(tool) {
        return Some(beside);
    }
    on_path(tool.name())
}

/// The program, or why there is none: a path the configuration names and
/// that leads to no file is said to be that, since it is the one place
/// looked at — not passed off as a tool nobody configured. What stands in
/// the way is told apart: nothing there, something that is no file, or a
/// path that cannot be followed — a directory closed to this user, a mount
/// that is gone — with what the system said of it.
pub fn require(config: &Config, tool: Tool) -> Result<PathBuf> {
    if let Some(found) = find(config, tool) {
        return Ok(found);
    }
    let tool_name = tool.name().to_string();
    Err(match tool.configured(config).map(|path| expand(path)) {
        Some(path) => Error::ToolNotThere {
            tool: tool_name,
            what: match std::fs::metadata(&path) {
                Ok(_) => "is not a file".to_string(),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => "does not exist".to_string(),
                Err(e) => format!("cannot be reached: {e}"),
            },
            path,
        },
        None => Error::ToolMissing { tool: tool_name },
    })
}

/// Refuse a program that is there and cannot run: a library or an archive
/// chosen by mistake, or a build for another system. Dee has no version to
/// ask, so only its name is looked at.
pub fn starts(path: &Path, tool: Tool) -> Result<()> {
    let why = match not_a_program(path) {
        Some(why) => why.to_string(),
        None => match version(path, tool) {
            Version::CannotStart(why) => format!("cannot start: {why}"),
            Version::Failed(why) => format!("does not work: {why}"),
            Version::Started(_) | Version::NotAsked => return Ok(()),
        },
    };
    Err(Error::msg(format!(
        "`{}`: {} — {why}",
        tool.name(),
        path.display()
    )))
}

/// `<exe dir>/tools/<name>` or `<exe dir>/<name>`, with the platform's
/// executable extension.
fn beside_executable(tool: Tool) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    for candidate in [dir.join("tools").join(tool.name()), dir.join(tool.name())] {
        for name in with_extensions(&candidate) {
            if name.is_file() {
                return Some(name);
            }
        }
    }
    None
}

/// The first `name` on `PATH` that is a file.
pub fn on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for candidate in with_extensions(&dir.join(name)) {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// The names `base` may have on disk. On Windows only those with a program's
/// extension: a file without one there is most likely the Linux build of
/// the tool, unpacked from the wrong archive, which Windows cannot start.
fn with_extensions(base: &Path) -> Vec<PathBuf> {
    if cfg!(windows) {
        vec![
            base.with_extension("exe"),
            base.with_extension("cmd"),
            base.with_extension("bat"),
        ]
    } else {
        vec![base.to_path_buf()]
    }
}

/// Why a file is plainly not a program, from its name alone: a library or
/// an archive, which a file picker lets anyone choose.
pub fn not_a_program(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "dll" | "so" | "dylib" => Some("a library, not a program"),
        "zip" | "7z" | "rar" | "tar" | "gz" | "tgz" | "xz" | "bz2" | "zst" => {
            Some("an archive, not a program: unpack it and choose the program inside")
        }
        _ => None,
    }
}

/// What starting a program to ask its version found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Version {
    /// It started: the first line it printed, empty when it printed none or
    /// failed.
    Started(String),
    /// It has no version flag, so it was not started; it is a file the
    /// system would run.
    NotAsked,
    /// It could not be started at all, and why.
    CannotStart(String),
    /// It started and failed at a question it has to answer, and what it
    /// said of it.
    Failed(String),
}

/// Why a program that is not started here could not be: on Unix, a file
/// nobody may execute, as one copied or unpacked without the permission
/// is. A Windows program is read by Wine, which asks no such thing of it.
fn not_executable(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let runs = |m: std::fs::Metadata| m.permissions().mode() & 0o111 != 0;
        if !needs_wine(path) && !std::fs::metadata(path).is_ok_and(runs) {
            return Some("it is not executable (chmod +x)".to_string());
        }
    }
    let _ = path;
    None
}

/// Start the program to ask its version. One with no version to ask is
/// not started, and is looked at instead.
pub fn version(path: &Path, tool: Tool) -> Version {
    let Some(flag) = tool.version_flag() else {
        return match not_executable(path) {
            Some(why) => Version::CannotStart(why),
            None => Version::NotAsked,
        };
    };
    let mut command = run::command(path);
    command.arg(flag).stdin(Stdio::null());
    match command.output() {
        Err(e) => Version::CannotStart(run::start_error(&e)),
        Ok(out) if out.status.success() => Version::Started(
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or_default()
                .to_string(),
        ),
        Ok(out) if tool.must_answer_its_version() => {
            let said = String::from_utf8_lossy(&out.stderr);
            let said = said.lines().map(str::trim).find(|l| !l.is_empty());
            Version::Failed(match said {
                Some(said) => format!("`{flag}` failed ({}): {said}", out.status),
                None => format!("`{flag}` failed ({})", out.status),
            })
        }
        Ok(_) => Version::Started(String::new()),
    }
}

/// Whether a Dee path is a Windows executable, which Linux runs through Wine.
pub fn needs_wine(dee: &Path) -> bool {
    !cfg!(windows)
        && dee
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
}

#[cfg(test)]
mod missing {
    use super::*;

    /// A path the configuration names and that leads nowhere, or to a
    /// directory, is reported as that path and what is wrong with it; only
    /// a tool no path was given for is "not configured".
    #[test]
    fn a_configured_path_that_is_no_file_is_said_to_be_that() {
        let dir = std::env::temp_dir().join(format!("omnifrog-tool-gone-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gone = dir.join("gone");
        let mut config = Config::default();
        for (path, what) in [
            (&gone, "which does not exist"),
            (&dir, "which is not a file"),
        ] {
            config.tools.dee = Some(path.clone());
            let why = require(&config, Tool::Dee).unwrap_err().to_string();
            assert!(why.contains("`dee` is configured as"), "{why}");
            assert!(why.contains(&path.display().to_string()), "{why}");
            assert!(why.ends_with(what), "{why}");
            assert!(!why.contains("not configured"), "{why}");
        }
        let nowhere = Error::ToolMissing { tool: "dee".into() }.to_string();
        assert!(nowhere.contains("is not configured"), "{nowhere}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// Dee has no version to ask, so nothing starts it before its encode:
    /// a native one that nobody may execute is caught by looking at it. A
    /// Windows one is Wine's to read, with or without the permission.
    #[test]
    fn a_dee_nobody_may_execute_cannot_start_unless_wine_reads_it() {
        let dir = std::env::temp_dir().join(format!("omnifrog-dee-bit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mode = |path: &Path, mode| {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap()
        };
        let (native, windows) = (dir.join("dee"), dir.join("dee.exe"));
        for path in [&native, &windows] {
            std::fs::write(path, "").unwrap();
            mode(path, 0o644);
        }
        let Version::CannotStart(why) = version(&native, Tool::Dee) else {
            panic!("a file nobody may execute passed for a program");
        };
        assert!(why.contains("not executable"), "{why}");
        let refused = starts(&native, Tool::Dee).unwrap_err().to_string();
        assert!(
            refused.contains("`dee`") && refused.contains("not executable"),
            "{refused}"
        );
        assert_eq!(version(&windows, Tool::Dee), Version::NotAsked);
        mode(&native, 0o755);
        assert_eq!(version(&native, Tool::Dee), Version::NotAsked);
        starts(&native, Tool::Dee).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A launcher that starts and fails: a Wine whose loader is missing.
    /// As Wine it does not work; under another tool's name the same answer
    /// is only a version not told.
    #[test]
    fn a_wine_that_fails_at_its_version_does_not_work() {
        let dir = std::env::temp_dir().join(format!("omnifrog-wine-fails-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wine = dir.join("wine");
        std::fs::write(&wine, "#!/bin/sh\necho no loader >&2\nexit 127\n").unwrap();
        std::fs::set_permissions(&wine, std::fs::Permissions::from_mode(0o755)).unwrap();
        let Version::Failed(why) = version(&wine, Tool::Wine) else {
            panic!("a Wine that fails passed for one that works");
        };
        assert!(why.contains("127") && why.contains("no loader"), "{why}");
        let refused = starts(&wine, Tool::Wine).unwrap_err().to_string();
        assert!(
            refused.contains("`wine`") && refused.contains("no loader"),
            "{refused}"
        );
        assert_eq!(
            version(&wine, Tool::Ffmpeg),
            Version::Started(String::new())
        );
        starts(&wine, Tool::Ffmpeg).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A program that is there, in a directory this user may not enter:
    /// it is not said to be missing, and what the system answered is kept.
    #[test]
    fn a_configured_path_that_cannot_be_reached_is_not_said_to_be_missing() {
        let dir = std::env::temp_dir().join(format!("omnifrog-tool-shut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let shut = dir.join("shut");
        std::fs::create_dir_all(&shut).unwrap();
        let tool = shut.join("ffprobe");
        std::fs::write(&tool, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&shut, std::fs::Permissions::from_mode(0o000)).unwrap();
        let mut config = Config::default();
        config.tools.ffprobe = Some(tool.clone());
        let found = require(&config, Tool::Ffprobe);
        // Opened again before anything is checked, so a failure leaves
        // nothing behind that cannot be removed.
        std::fs::set_permissions(&shut, std::fs::Permissions::from_mode(0o755)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        // Whoever may enter every directory finds the program: nothing to
        // tell apart for them.
        if let Err(why) = found {
            let why = why.to_string();
            assert!(why.contains("`ffprobe` is configured as"), "{why}");
            assert!(why.contains(&tool.display().to_string()), "{why}");
            assert!(why.contains("which cannot be reached: "), "{why}");
            assert!(!why.contains("does not exist"), "{why}");
        }
    }

    #[test]
    fn wine_is_asked_its_version_with_two_dashes() {
        // One dash names a program for Wine to run, in a prefix it sets up.
        assert_eq!(Tool::Wine.version_flag(), Some("--version"));
    }
}
