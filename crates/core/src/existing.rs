//! The tracks already there under the names a run would write.
//!
//! A name says the models, the encoder and what is not usual about it, not
//! every setting: a run with another gain or another `--hz-opts` has the
//! name of the one before. What a track was made with is in its own tags
//! ([`crate::tags`]), so a run looks there before it starts, and a track
//! made with other settings is replaced only when that was agreed to
//! ([`Replace`]); otherwise it is kept, and the new one is a version beside
//! it, `…-hz-v2.mka`. The next run with the same settings finds that one by
//! its tags again, whatever its number.

use crate::config::{Config, Inference, Track};
use crate::job::{Job, Manifest, SeparateState, Step, TrackRef, versioned};
use crate::{Error, Result, encode, tags};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// A track made otherwise that has the name a run would give its own.
#[derive(Debug, Clone, PartialEq)]
pub struct Existing {
    pub path: PathBuf,
    /// Each setting that differs, with both its values; empty when nothing
    /// says what the track was made with.
    pub differs: Vec<String>,
}

impl Existing {
    /// Why it is not simply made again.
    pub fn why(&self) -> String {
        match self.differs.as_slice() {
            [] => "its settings are not known".to_string(),
            differs => format!("made with other settings: {}", differs.join("; ")),
        }
    }
}

/// Which of the tracks made otherwise a run may replace.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Replace {
    /// None: the new track goes beside them.
    #[default]
    Nothing,
    /// Those somebody was shown.
    These(Vec<PathBuf>),
    /// Any that is there when the film's turn comes.
    Any,
}

impl Replace {
    fn allows(&self, path: &Path) -> bool {
        match self {
            Self::Nothing => false,
            Self::These(paths) => paths.iter().any(|p| p == path),
            Self::Any => true,
        }
    }
}

/// What a file was when it was looked at: its size and its date.
type Stamp = (u64, Option<SystemTime>);

fn stamp(path: &Path) -> Option<Stamp> {
    let file = fs::metadata(path).ok()?;
    Some((file.len(), file.modified().ok()))
}

/// Where one of a run's files goes.
#[derive(Debug)]
pub(crate) struct Place {
    /// The name the run gives it, before any version.
    usual: PathBuf,
    /// 1 is the usual name itself.
    pub version: u32,
    /// The file it takes the place of, as it was when that was decided.
    over: Option<Stamp>,
    /// The one made otherwise at the usual name, when that decides
    /// anything: replaced if `version` is 1, else kept.
    pub other: Option<Existing>,
}

/// Where each file of `job` goes, in the order of [`Job::outputs`]:
/// on the one already made with its settings, else on the usual name when
/// that is free or may be replaced, else on the first version that is free.
/// `previous` is what the job's directory says of its last run, and `from`
/// the first step this one does again.
pub(crate) fn places(
    config: &Config,
    job: &Job,
    previous: Option<&Manifest>,
    from: Option<Step>,
    replace: &Replace,
) -> Vec<Place> {
    let wanted = as_it_will_be(&job.manifest, from);
    let tracks = job.manifest.tracks();
    let place = |(n, usual): (usize, PathBuf)| {
        let made = match job.manifest.mkv {
            true => &tracks[..],
            false => &tracks[n..=n],
        };
        let there = versions(&usual);
        let mut other = None;
        for &version in &there {
            let path = versioned(&usual, version);
            let differs = differences(config, &path, &wanted, made, previous);
            if differs.as_ref().is_some_and(Vec::is_empty) {
                return Place {
                    over: stamp(&path),
                    usual,
                    version,
                    other: None,
                };
            }
            if version == 1 {
                let differs = differs.unwrap_or_default();
                other = Some(Existing { path, differs });
            }
        }
        let over = match &other {
            Some(found) if replace.allows(&found.path) => stamp(&found.path),
            _ => None,
        };
        let free = (1..).find(|version| !there.contains(version));
        Place {
            version: if over.is_some() { 1 } else { free.unwrap_or(1) },
            usual,
            over,
            other,
        }
    };
    job.outputs().into_iter().enumerate().map(place).collect()
}

/// The versions of `usual` that are there, itself as the first.
fn versions(usual: &Path) -> Vec<u32> {
    let dir = match usual.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let number = |name: &str| {
        let (_, version) = name.rsplit_once('.')?.0.rsplit_once("-v")?;
        version.parse::<u32>().ok()
    };
    let mut found: Vec<u32> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| number(&entry.file_name().to_string_lossy()))
        .filter(|version| *version > 1 && versioned(usual, *version).exists())
        .collect();
    if usual.exists() {
        found.push(1);
    }
    found.sort_unstable();
    found.dedup();
    found
}

/// `manifest` with only the stems a run from `from` keeps, which say what
/// they were separated with: the others are made with the run's settings.
fn as_it_will_be(manifest: &Manifest, from: Option<Step>) -> Manifest {
    let mut manifest = manifest.clone();
    for (step, state) in [
        (Step::SeparateOriginal, &mut manifest.separate_original),
        (Step::SeparateDub, &mut manifest.separate_dub),
    ] {
        if from.is_some_and(|from| from <= step) {
            *state = None;
        }
    }
    manifest
}

/// What the file at `path` was made with that `wanted` is not to be, for
/// the tracks it holds; `None` when neither its tags nor the job that wrote
/// it say.
fn differences(
    config: &Config,
    path: &Path,
    wanted: &Manifest,
    tracks: &[Track],
    previous: Option<&Manifest>,
) -> Option<Vec<String>> {
    let tagged = tags::read(config, path);
    // The job says it of what it wrote, until it starts on something else.
    let finished = previous.filter(|previous| {
        previous.done >= Step::Remux.number() && previous.outputs.iter().any(|p| p == path)
    });
    let mut all = Vec::new();
    for track in tracks {
        let recorded = tagged.iter().find(|made| made.tracks().contains(track));
        let made = match (recorded, finished) {
            (Some(made), _) => made.clone(),
            (None, Some(previous)) if tagged.is_empty() => tags::recipe(previous, *track)?,
            _ => return None,
        };
        for difference in between(&made, &tags::recipe(wanted, *track)?, *track) {
            if !all.contains(&difference) {
                all.push(difference);
            }
        }
    }
    Some(all)
}

/// What differs between two recipes of `track` ([`tags::recipe`]). The
/// settings are those a resumed run compares ([`Manifest::resume_at`]),
/// and how the models were run, which a resume keeps the stems over. The
/// batches and the blocks are left out, being about memory, and so are the
/// versions of the programs.
fn between(made: &Manifest, wanted: &Manifest, track: Track) -> Vec<String> {
    let mut found = Vec::new();
    let mut tell = |what: &str, of: &dyn Fn(&Manifest) -> String| {
        let (before, now) = (of(made), of(wanted));
        if before != now {
            found.push(format!("{what}: {before}, now {now}"));
        }
    };
    tell("film", &|m| {
        let name = m.source.file_name().unwrap_or_default().to_string_lossy();
        format!("{name} of {} bytes", m.source_bytes)
    });
    if made.original.index != wanted.original.index {
        tell("original", &|m| describe(&m.original));
    }
    if made.dub.index != wanted.dub.index {
        tell("dub", &|m| describe(&m.dub));
    }
    tell("passage", &|m| match m.is_trial() {
        true => m.trial_part(),
        false => "the whole film".to_string(),
    });
    for (what, of) in [
        (
            "model of the original",
            (|m| &m.model_original) as fn(&Manifest) -> &_,
        ),
        ("model of the dub", |m| &m.model_dub),
    ] {
        tell(what, &|m| format!("{} ({})", of(m).key, of(m).checkpoint));
    }
    tell("pairs", &|m| {
        let pairs = m.pairs.effective();
        let on = [
            (pairs.original, "original"),
            (pairs.dub, "dub"),
            (pairs.centre_twice, "centre"),
        ];
        let on: Vec<&str> = on.iter().filter(|(on, _)| *on).map(|(_, n)| *n).collect();
        or_none(&on.join(", "))
    });
    tell("separation of the original", &|m| {
        separated_with(&m.separate_original, m.inference)
    });
    tell("separation of the dub", &|m| {
        separated_with(&m.separate_dub, m.inference)
    });
    tell("gain of the voices", &|m| format!("{} dB", m.gain_db));
    tell("duplicates", &|m| match m.cancel_duplicates {
        true => "cancelled".to_string(),
        false => "left".to_string(),
    });
    let options = |m: &Manifest| m.encoder_options(track);
    if !encode::same_options(&options(made), &options(wanted)) {
        tell(&format!("options of {}", track.describe()), &|m| {
            or_none(&options(m))
        });
    }
    found
}

fn or_none(text: &str) -> String {
    match text.trim() {
        "" => "none".to_string(),
        text => text.to_string(),
    }
}

/// `track 4, DTS, fre, VFQ`.
fn describe(track: &TrackRef) -> String {
    let mut text = format!("track {}, {}", track.index, track.codec);
    for more in [&track.language, &track.title].into_iter().flatten() {
        text += &format!(", {more}");
    }
    text
}

/// The engine and the overlap the stems of `state` were made with, by its
/// own account, else `run`'s.
fn separated_with(state: &Option<SeparateState>, run: Inference) -> String {
    let known = state.as_ref().filter(|state| state.knows_its_settings());
    let mut all: Vec<String> = match known {
        Some(state) => state.made_with.iter().map(|made| made.inference).collect(),
        None => vec![run],
    }
    .into_iter()
    .map(|inference: Inference| {
        Inference {
            engine: inference.engine,
            overlap: inference.overlap,
            batch_size: 0,
            ..Inference::default()
        }
        .describe()
    })
    .collect();
    all.sort();
    all.dedup();
    all.join(" and ")
}

/// Give a finished file its name, and return the version it is. The file
/// it was to take the place of is replaced if it is still the one that was
/// looked at; any other that is there by now is left, and the next version
/// that is free is taken. That name is taken before it is written to, so
/// that no other run can.
pub(crate) fn put(finished: &Path, place: &Place) -> Result<u32> {
    let path = |version| versioned(&place.usual, version);
    let moved = |to: &Path| fs::rename(finished, to).map_err(|e| Error::io(to, e));
    if place.over.is_some() && stamp(&path(place.version)) == place.over {
        moved(&path(place.version))?;
        return Ok(place.version);
    }
    let mut version = place.version;
    loop {
        let output = path(version);
        let free = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output);
        match free.map(drop) {
            Ok(()) => {
                return moved(&output).map(|()| version).inspect_err(|_| {
                    let _ = fs::remove_file(&output);
                });
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => version += 1,
            Err(e) => return Err(Error::io(&output, e)),
        }
    }
}
