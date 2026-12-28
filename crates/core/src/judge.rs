//! What the encoder that is installed makes of the options it will be
//! handed, asked before a run spends hours on the separation.
//!
//! No list of harlettizer's options is kept here: it would be one version's.
//! It is run with the command of the run itself and a master that does not
//! exist, so that it reads its options, refuses them or stops at the master,
//! and writes nothing. Which of the two it did is told by a second run
//! without the options: the same end is the master's. No sentence of its is
//! known here, only that its account of a missing master names it.
//!
//! What it checks once it has read the master, as most bounds of a number
//! are, is still found out at the encode.

use crate::config::{Config, Track};
use crate::encode::{self, Takes};
use crate::run;
use crate::tools::{self, Tool};
use crate::{Error, Result};
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// How long the encoder may take to answer each question; it takes some
/// 20 ms.
const WITHIN: Duration = Duration::from_secs(5);

/// The master that is not there.
const MISSING: &str = "no-such-master.atmos";

/// What the encoder says of a track's options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing against them, before it reads the master.
    Taken,
    /// It would not start: its own words.
    Refused(String),
    /// It could not be asked, or its answer is none of the two.
    Unknown(String),
}

/// The sentence of a refusal, for a line with no room for all of it:
/// without the path of the master that was not there.
pub fn reason(refused: &str) -> &str {
    let first = refused.lines().next().unwrap_or_default();
    match first.split_once(MISSING) {
        Some((_, after)) => after.trim_start_matches([':', ' ']),
        None => first,
    }
}

/// The tracks a run of `config` writes that have options of the encoder's
/// to judge, and those options.
pub fn asked(config: &Config) -> Vec<(Track, String)> {
    Track::of(&config.encoders, &config.iamf_codecs, &config.iamf_opts)
        .into_iter()
        .map(|track| (track, config.encoder_options(track)))
        .filter(|(_, options)| !options.trim().is_empty())
        .collect()
}

/// What the encoder of `track` says of `options`.
pub fn options(config: &Config, track: Track, options: &str) -> Verdict {
    ask(config, track, options, WITHIN).unwrap_or_else(|why| Verdict::Unknown(why.to_string()))
}

fn ask(config: &Config, track: Track, options: &str, within: Duration) -> Result<Verdict> {
    let words = match encode::split(options) {
        Ok(words) if words.is_empty() => return Ok(Verdict::Taken),
        Ok(words) => words,
        Err(why) => return Ok(Verdict::Refused(why.to_string())),
    };
    let program = tools::require(config, Tool::Harlettizer)?;
    // Asked once, and as patiently: a program can hang here too.
    let takes = Takes::asked(&program, track.encoder, within)?;
    let dir = Empty::new()?;
    let end = |options: &[String]| {
        let header = dir.0.join(MISSING);
        let command = encode::command_for(&program, takes, track, options, &header, &dir.0);
        End::of(command, within)
    };
    let without = end(&[])?;
    if without.code == Some(0) || !without.last().contains(MISSING) {
        return Ok(Verdict::Unknown(format!(
            "it does not say that a master is missing, but: {}",
            without.told()
        )));
    }
    let with = end(&words)?;
    Ok(match with.code {
        code if code == without.code && with.last() == without.last() => Verdict::Taken,
        // Its own refusal, and that of a command line it cannot read. A
        // crash is another code, and none of the options' doing for sure.
        Some(1 | 2) if !with.said.is_empty() => Verdict::Refused(with.said),
        _ => Verdict::Unknown(with.told()),
    })
}

/// How the encoder ended, and all it said on its standard error.
struct End {
    code: Option<i32>,
    status: String,
    said: String,
}

impl End {
    fn of(command: Command, within: Duration) -> Result<Self> {
        let answer = run::answer(command, within)?;
        Ok(Self {
            code: answer.status.code(),
            status: answer.status.to_string(),
            said: answer.stderr.trim().to_string(),
        })
    }

    /// Its last line, which says why it stopped: notes come before.
    fn last(&self) -> &str {
        self.said.lines().next_back().unwrap_or_default()
    }

    fn told(&self) -> String {
        match self.said.as_str() {
            "" => self.status.clone(),
            said => format!("{said} ({})", self.status),
        }
    }
}

/// A directory made for one question, and removed with it.
struct Empty(PathBuf);

impl Empty {
    fn new() -> Result<Self> {
        // Never the same twice, for the questions asked side by side; one
        // that is there is what a program of the same number left.
        static NEXT: AtomicU32 = AtomicU32::new(0);
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("omnifrog-options-{}-{n}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists && n < 1000 => {}
                Err(e) => return Err(Error::io(dir, e)),
            }
        }
    }
}

impl Drop for Empty {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::config::{Encoder, IamfCodec};
    use crate::fake::Tools;
    use std::path::Path;

    /// harlettizer 0.2.0 in what it says of these command lines.
    const SAYS: &str = r#"case "$*" in *--help*) echo "--out <OUT>  .mka"
  echo "--overlay --voices-to-bed --joc --layout --mono-prefix --overlay-passages"; exit ;; esac
case " $* " in
*" --drc auto "*)
  echo "harlettizer: $2: not supported yet: \`auto\` as a dynamic range; \`measured\`, a number of decibels, or \`off\`" >&2
  exit 1 ;;
*" --config "*)
  echo "harlettizer: /nope.yaml: No such file or directory (os error 2)" >&2
  exit 1 ;;
*" --thorough --thorough "*)
  printf "error: the argument '--thorough' cannot be used multiple times\n\nUsage: harlettizer encode\n" >&2
  exit 2 ;;
*" --curves "*) echo "note: said before the master is read" >&2 ;;
*" --crash "*) echo "thread 'main' panicked" >&2; exit 101 ;;
*" --killed "*) kill -9 $$ ;;
*" --silent "*) exit 1 ;;
*" --version "*) echo "harlettizer 0.2.0"; exit ;;
*" --slow "*) sleep 30 ;;
esac
echo "harlettizer: $2: No such file or directory (os error 2)" >&2
exit 1"#;

    fn with(tools: &Tools, body: &str) -> Config {
        let mut config = Config::default();
        config.tools.harlettizer = Some(tools.script("encoder", body));
        config
    }

    #[test]
    fn a_refusal_is_told_from_the_missing_master() {
        let tools = Tools::new("judge");
        let config = with(&tools, SAYS);
        let said = |text: &str| options(&config, Encoder::Hz.into(), text);
        for taken in ["", " ", "--drc off", "--curves", "--gpu hip --thorough"] {
            assert_eq!(said(taken), Verdict::Taken, "{taken}");
        }
        for (refused, why) in [
            ("--drc auto", "`auto` as a dynamic range"),
            ("--drc=measured --drc auto", "`auto` as a dynamic range"),
            // A file that is missing too, but another.
            ("--config /nope.yaml", "/nope.yaml: No such file"),
            ("--drc 'off", "quote"),
        ] {
            let Verdict::Refused(said) = said(refused) else {
                panic!("{refused}: {:?}", said(refused));
            };
            assert!(said.contains(why), "{refused}: {said}");
        }
        // In its own words, every line of them.
        assert_eq!(
            said("--thorough --thorough"),
            Verdict::Refused(
                "error: the argument '--thorough' cannot be used multiple times\n\n\
                 Usage: harlettizer encode"
                    .into()
            )
        );
        for unknown in ["--crash", "--killed", "--silent", "--version"] {
            let verdict = said(unknown);
            assert!(matches!(verdict, Verdict::Unknown(_)), "{verdict:?}");
        }
    }

    #[test]
    fn a_refusal_in_short_is_its_reason() {
        let said = "harlettizer: /tmp/x/no-such-master.atmos: not supported yet: 20 bits";
        assert_eq!(reason(said), "not supported yet: 20 bits");
        let said = "error: unexpected argument '-3' found\n\nUsage: harlettizer encode";
        assert_eq!(reason(said), "error: unexpected argument '-3' found");
        assert_eq!(reason(""), "");
    }

    /// An encoder that does not answer, does not start or says nothing of
    /// a missing master says nothing of the options either.
    #[test]
    fn an_encoder_that_does_not_answer_refuses_nothing() {
        let tools = Tools::new("judge-silent");
        let config = with(&tools, SAYS);
        let track = Encoder::Hz.into();
        let started = std::time::Instant::now();
        let slow = ask(&config, track, "--slow", Duration::from_millis(1500)).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(20));
        assert!(slow.to_string().ends_with(": no answer within 1.5 s"));
        for (n, body) in ["exit 0", "exit 1", "echo a missing library >&2; exit 1"]
            .into_iter()
            .enumerate()
        {
            let mut config = Config::default();
            config.tools.harlettizer = Some(tools.script(&format!("other-{n}"), body));
            let verdict = options(&config, track, "--drc auto");
            assert!(matches!(verdict, Verdict::Unknown(_)), "{verdict:?}");
        }
        let mut config = Config::default();
        config.tools.harlettizer = Some(tools.dir().join("nowhere"));
        let verdict = options(&config, track, "--drc auto");
        assert!(matches!(verdict, Verdict::Unknown(_)), "{verdict:?}");
    }

    /// What each command takes is asked first, and as patiently; the answer
    /// serves both runs that follow.
    #[test]
    fn an_encoder_that_hangs_on_its_help_is_not_waited_for() {
        let tools = Tools::new("judge-help");
        let seen = tools.dir().join("seen");
        let hangs = with(&tools, "case \"$*\" in *--help*) sleep 30 ;; esac");
        let mut answers = Config::default();
        let body = format!("echo \"$*\" >> '{}'\n{SAYS}", seen.display());
        answers.tools.harlettizer = Some(tools.script("answers", &body));
        for encoder in [
            Encoder::Hz,
            Encoder::Joc,
            Encoder::Dtsx,
            Encoder::Iamf,
            Encoder::IamfBed,
        ] {
            let started = std::time::Instant::now();
            let why = ask(
                &hangs,
                encoder.into(),
                "--curves",
                Duration::from_millis(300),
            );
            assert!(started.elapsed() < Duration::from_secs(10));
            let why = why.unwrap_err().to_string();
            assert!(
                why.ends_with("no answer within 0.3 s"),
                "{encoder:?}: {why}"
            );

            let _ = fs::remove_file(&seen);
            assert_eq!(
                options(&answers, encoder.into(), "--curves"),
                Verdict::Taken
            );
            let seen = fs::read_to_string(&seen).unwrap();
            let helps = seen.lines().filter(|line| line.contains("--help")).count();
            assert_eq!((helps, seen.lines().count()), (1, 3), "{seen}");
        }
    }

    /// Everything the encoder is told to write is in a directory of its
    /// own, gone with the answer.
    #[test]
    fn what_is_asked_writes_nowhere_else() {
        let tools = Tools::new("judge-where");
        let seen = tools.dir().join("seen");
        let body = format!("echo \"$*\" >> '{}'\n{SAYS}", seen.display());
        let mut config = with(&tools, &body);
        config.encoders = "hz,joc,dtsx,iamf,iamf-bed".parse().unwrap();
        config.iamf_codecs = "flac,opus".parse().unwrap();
        config.hz_opts = "--gpu hip".into();
        config.joc_opts = "--bitrate 640".into();
        config.dts_opts = "--bits 24".into();
        config.iamf_opts = "--opus-batch 4".into();
        let asked = asked(&config);
        // Neither FLAC has any: `--opus-batch` is not handed to them.
        assert_eq!(asked.len(), 5);
        for (track, text) in &asked {
            assert_ne!(track.codec, Some(IamfCodec::Flac));
            assert_eq!(options(&config, *track, text), Verdict::Taken);
        }
        let mut lines = 0;
        for line in fs::read_to_string(&seen).unwrap().lines() {
            let words: Vec<&str> = line.split(' ').collect();
            let Some(out) = words.iter().position(|word| *word == "--out") else {
                continue;
            };
            lines += 1;
            let dir = Path::new(words[1]).parent().unwrap();
            assert!(dir.starts_with(std::env::temp_dir()) && !dir.exists());
            assert_eq!(Path::new(words[out + 1]).parent(), Some(dir), "{line}");
            for word in words.iter().filter(|word| word.starts_with('/')) {
                assert!(Path::new(word).starts_with(dir), "{word}");
            }
        }
        assert_eq!(
            lines,
            2 * asked.iter().filter(|(_, text)| !text.is_empty()).count()
        );
    }

    /// The harlettizer that is installed, 0.2.0 when this was written.
    #[test]
    #[ignore = "runs the harlettizer that is on PATH"]
    fn the_installed_encoder_judges_its_options() {
        let config = Config::default();
        let hz = Track::from(Encoder::Hz);
        let joc = Track::from(Encoder::Joc);
        let dts = Track::from(Encoder::Dtsx);
        let iamf = |encoder, codec| Track {
            encoder,
            codec: Some(codec),
        };
        let flac = iamf(Encoder::Iamf, IamfCodec::Flac);
        let opus = iamf(Encoder::Iamf, IamfCodec::Opus);
        let bed = iamf(Encoder::IamfBed, IamfCodec::Flac);
        for (track, text) in [
            (hz, "--thorough --drc -24.1 --overlay-level=-3"),
            (hz, "--presentations --strict-presentations"),
            (hz, "--overlay-passages mine.tsv --fold-depth 20"),
            (joc, "--bitrate 768 --dialnorm -27"),
            (dts, "--layout 5.1 --bits 16"),
            (flac, "--bits 24 --frame-size 4096"),
            (opus, "--codec opus --bitrate 96 --opus-batch 4"),
            (bed, "--elements 12"),
        ] {
            assert_eq!(options(&config, track, text), Verdict::Taken, "{text}");
        }
        for (track, text) in [
            (hz, "--drc auto"),
            (hz, "--drc"),
            (hz, "--overlay-level -3"),
            (hz, "--fast --thorough --fast"),
            (hz, "--gpu HIP"),
            (hz, "--gpu-verify"),
            (hz, "--cluster 12"),
            (hz, "--overlay 2"),
            (hz, "--out elsewhere.thd"),
            (hz, "--no-such-option"),
            (hz, "--config /nope.yaml"),
            (joc, "--joc"),
            (joc, "--layout 9.1"),
            (dts, "--curves"),
            (dts, "--layout 7.1.4 --bits 16"),
            (flac, "--codec FLAC"),
            (flac, "--elements 12"),
            (flac, "--codec flac --opus-batch 4"),
            (opus, "--codec opus --bits 16"),
            (opus, "--codec opus --opus-batch 40"),
            (bed, "--gpu hip"),
        ] {
            let verdict = options(&config, track, text);
            println!("{text}: {verdict:?}");
            assert!(
                matches!(verdict, Verdict::Refused(_)),
                "{text}: {verdict:?}"
            );
        }
        assert!(!Path::new("mine.tsv").exists() && !Path::new("elsewhere.thd").exists());
    }
}
