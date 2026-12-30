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
use crate::job::{Job, MadeWith, Manifest, SeparateState, TrackRef, versioned};
use crate::pipeline::{signature_dub, signature_original};
use crate::{Error, Result, encode, tags};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// A track made otherwise that has the name a run would give its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Existing {
    pub path: PathBuf,
    /// The file that was looked at: another may have that name since.
    pub stamp: Option<Stamp>,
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
    /// Those somebody was shown, as long as they are the same files.
    These(Vec<Existing>),
    /// Any that is there when the film's turn comes.
    Any,
}

impl Replace {
    fn allows(&self, path: &Path, stamp: Option<Stamp>) -> bool {
        match self {
            Self::Nothing => false,
            Self::These(shown) => shown.iter().any(|s| s.path == path && s.stamp == stamp),
            Self::Any => true,
        }
    }
}

/// What a file was when it was looked at: its size and its date, in
/// microseconds from 1970, before it too: a `SystemTime` from before has no
/// JSON form.
pub type Stamp = (u64, Option<i64>);

fn stamp(path: &Path) -> Option<Stamp> {
    let file = fs::metadata(path).ok()?;
    let micros = |date: SystemTime| match date.duration_since(UNIX_EPOCH) {
        Ok(since) => since.as_micros() as i64,
        Err(before) => -(before.duration().as_micros() as i64),
    };
    Some((file.len(), file.modified().ok().map(micros)))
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
    /// Whether that file may be replaced however it was made.
    agreed: bool,
    /// The one made otherwise at the usual name, when that decides
    /// anything: replaced if `version` is 1, else kept.
    pub other: Option<Existing>,
}

impl Place {
    /// Whether a track made otherwise is to be replaced, as was agreed to.
    pub fn replaces(&self) -> bool {
        self.agreed && self.other.is_some()
    }
}

/// The tracks the `n`-th file of a run holds: one, or all in an `.mkv`.
fn held(manifest: &Manifest, n: usize) -> Vec<Track> {
    let tracks = manifest.tracks();
    match manifest.mkv {
        true => tracks,
        false => vec![tracks[n]],
    }
}

/// Where each file of `job` goes, in the order of [`Job::outputs`]: on the
/// usual name when the track there may be replaced, else on the one already
/// made with its settings, else on the first version that is free. As far as
/// is known before the run starts: [`put`] looks again at what was made.
pub(crate) fn places(config: &Config, job: &Job, replace: &Replace) -> Vec<Place> {
    let wanted = as_it_will_be(&job.manifest);
    let place = |(n, usual): (usize, PathBuf)| {
        let there = versions(&usual);
        let mut other = None;
        for &version in &there {
            let path = versioned(&usual, version);
            // Before its tags are read: they are this file's, or an earlier
            // one's, never a later one's.
            let over = stamp(&path);
            let agreed = version == 1 && replace.allows(&path, over);
            let differs = differences(config, &path, &wanted, &held(&wanted, n));
            if differs.as_ref().is_some_and(Vec::is_empty) {
                return Place {
                    usual,
                    version,
                    over,
                    agreed,
                    other: None,
                };
            }
            if version == 1 {
                let differs = differs.unwrap_or_default();
                other = Some(Existing {
                    path,
                    stamp: over,
                    differs,
                });
                if agreed {
                    return Place {
                        usual,
                        version,
                        over,
                        agreed,
                        other,
                    };
                }
            }
        }
        let free = (1..).find(|version| !there.contains(version));
        Place {
            usual,
            version: free.unwrap_or(1),
            over: None,
            agreed: false,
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

/// `manifest` with only the stems its run keeps, which say what they were
/// separated with: those of its signature, also when it starts over
/// (`pipeline::claim`). The others are made with the run's settings.
fn as_it_will_be(manifest: &Manifest) -> Manifest {
    let (original, dub) = (signature_original(manifest), signature_dub(manifest));
    let mut manifest = manifest.clone();
    manifest
        .separate_original
        .take_if(|state| state.signature != original);
    manifest
        .separate_dub
        .take_if(|state| state.signature != dub);
    manifest
}

/// What the file at `path` was made with that `wanted` is not to be, for
/// the tracks it should hold; `None` when its tags do not say, or say it
/// holds others of ours.
fn differences(
    config: &Config,
    path: &Path,
    wanted: &Manifest,
    tracks: &[Track],
) -> Option<Vec<String>> {
    let tagged = tags::read(config, path);
    if tagged.len() != tracks.len() {
        return None;
    }
    let mut all = Vec::new();
    for track in tracks {
        let made = tagged.iter().find(|made| made.tracks().contains(track))?;
        for difference in between(made, &tags::recipe(wanted, *track)?, *track) {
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
/// own account, else `run`'s; with the elements of each where they differ.
fn separated_with(state: &Option<SeparateState>, run: Inference) -> String {
    let known = state.as_ref().filter(|state| state.knows_its_settings());
    let mut all = BTreeMap::<String, BTreeSet<&str>>::new();
    let run = [MadeWith {
        inference: run,
        elements: Vec::new(),
    }];
    for made in known.map_or(&run[..], |state| &state.made_with) {
        let inference = Inference {
            engine: made.inference.engine,
            overlap: made.inference.overlap,
            batch_size: 0,
            ..Inference::default()
        };
        let elements = all.entry(inference.describe()).or_default();
        elements.extend(made.elements.iter().map(String::as_str));
    }
    if all.len() == 1 {
        return all.into_keys().collect();
    }
    let of = |(how, elements): (String, BTreeSet<&str>)| {
        let elements: Vec<&str> = elements.into_iter().collect();
        format!("{how} for {}", elements.join(", "))
    };
    all.into_iter().map(of).collect::<Vec<_>>().join(" and ")
}

/// Give the `n`-th file of a run its name, and return the version it is.
/// The file it was to take the place of is replaced if it is still the one
/// that was looked at, and was agreed to or made as this one was in the end
/// (`manifest`): stems that were kept, or had to be made again, are known
/// only then. Any other is left, and the next version that is free is taken.
/// The whole file gets that name at once, as a link does only where there is
/// none: no other run's is written over, and nobody sees an empty one.
pub(crate) fn put(
    config: &Config,
    finished: &Path,
    place: &Place,
    manifest: &Manifest,
    n: usize,
) -> Result<u32> {
    let path = |version| versioned(&place.usual, version);
    let moved = |to: &Path| fs::rename(finished, to).map_err(|e| Error::io(to, e));
    if place.over.is_some() {
        let there = path(place.version);
        let same = || differences(config, &there, manifest, &held(manifest, n));
        if (place.agreed || same().is_some_and(|differs| differs.is_empty()))
            && stamp(&there) == place.over
        {
            moved(&there)?;
            return Ok(place.version);
        }
    }
    let mut version = place.version;
    loop {
        let output = path(version);
        if fs::hard_link(finished, &output).is_ok() {
            let _ = fs::remove_file(finished);
            return Ok(version);
        }
        // Free all the same: not every file system has links. A link to a
        // disk that is away is there too.
        if fs::symlink_metadata(&output).is_err() {
            return moved(&output).map(|()| version);
        }
        version += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::tests::manifest;

    /// Whoever looks at a new track sees all of it, and one that is there
    /// already is left.
    #[test]
    fn a_new_track_has_its_name_only_once_it_is_whole() {
        let dir = std::env::temp_dir().join(format!("omnifrog-put-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let give = |n: u32, version: u32| {
            let finished = dir.join(format!("finished {n}"));
            let place = Place {
                usual: dir.join(format!("film {n}.mka")),
                version: 1,
                over: None,
                agreed: false,
                other: None,
            };
            fs::write(&finished, "whole").unwrap();
            let given = put(&Config::default(), &finished, &place, &manifest(), 0).unwrap();
            assert_eq!(given, version);
        };
        std::thread::scope(|scope| {
            let writing = scope.spawn(|| (0..500).for_each(|n| give(n, 1)));
            let mut n = 0;
            while !writing.is_finished() {
                match fs::metadata(dir.join(format!("film {n}.mka"))) {
                    Ok(file) => {
                        assert_ne!(file.len(), 0, "film {n}");
                        n += 1;
                    }
                    Err(_) => std::hint::spin_loop(),
                }
            }
        });
        give(0, 2);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 501);
        #[cfg(unix)]
        {
            let away = dir.join("film 500.mka");
            std::os::unix::fs::symlink(dir.join("away"), &away).unwrap();
            give(500, 2);
            assert!(away.is_symlink());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// The same two overlaps on other elements are another track; the size
    /// of a batch is not.
    #[test]
    fn a_separation_of_two_settings_says_which_elements_had_which() {
        let made = |parts: &[(u32, u32, &[&str])]| {
            let made_with = parts
                .iter()
                .map(|(overlap, batch_size, elements)| MadeWith {
                    inference: Inference {
                        overlap: *overlap,
                        batch_size: *batch_size,
                        ..Inference::default()
                    },
                    elements: elements.iter().map(|e| e.to_string()).collect(),
                });
            let mut made = manifest();
            made.separate_original = Some(SeparateState {
                signature: String::new(),
                elements: vec!["10".into(), "11".into()],
                made_with: made_with.collect(),
                unrecorded: None,
                lkfs: -27.0,
                identical: None,
            });
            made
        };
        let track = manifest().tracks()[0];
        let one = made(&[(25, 1, &["10"]), (50, 1, &["11"])]);
        let other = made(&[(50, 1, &["10"]), (25, 1, &["11"])]);
        let differs = between(&one, &other, track);
        assert_eq!(differs.len(), 1, "{differs:?}");
        assert!(
            differs[0].contains("25 % overlap for 10 and"),
            "{differs:?}"
        );
        let batches = made(&[(50, 4, &["11"]), (25, 2, &["10"])]);
        assert_eq!(between(&one, &batches, track), [""; 0]);
        // One setting for all is said without them.
        let whole = made(&[(25, 1, &["10", "11"])]);
        let mut run = manifest();
        run.inference = Inference {
            overlap: 25,
            ..Inference::default()
        };
        assert_eq!(between(&whole, &run, track), [""; 0]);
    }
}
