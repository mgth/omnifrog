//! The last step: the new track into a file someone plays.
//!
//! Two shapes, both written by mkvmerge, which copies and never re-encodes:
//!
//! - an **`.mka`** of the new track alone — French, `Atmos Français`
//!   (`Atmos Français (E-AC-3)` for E-AC-3 with joint object coding, `DTS:X
//!   Français` for DTS:X, `IAMF Français` for IAMF, `IAMF Français (voices on
//!   the bed)` with the voices on the bed), default, carrying its tags. Named `<film>.Omnifrog-<codes>.mka` and put
//!   beside the film, it is what a player loads beside the video;
//! - a full **`.mkv`** — the source's video, the new track (default), the
//!   original (`<format> Original`, in its language), the dub as it was
//!   (`Français (<codec> <layout>)`), and the source's subtitles, chapters
//!   and attachments; every other audio track of the source is left out.
//!
//! A run that names several encoders has a track from each. An `.mka` is
//! one track, so each gets its own, written one after the other; the `.mkv`
//! is the whole film, so it is written once and carries them all, in the
//! encoders' order after the picture, the first of them the default.
//!
//! **When the track starts.** The new track was decoded from the original's
//! raw stream, which starts at zero, but the original itself may not: a
//! disc remux can start its audio two seconds after its picture. So the new
//! track is shifted by the original's own start — in the `.mka` as in the
//! `.mkv` — and plays against the picture exactly where the original does.
//!
//! **What goes in.** A TrueHD encoder writes a raw stream, and so does
//! harlettizer for E-AC-3; it writes IAMF already in an `.mka` of one track
//! (`A_IAMF`), since IAMF has no raw form a muxer reads, and DTS:X in one
//! too (`A_DTS`), whose last block says how much of the last frame is
//! padding. mkvmerge takes either the same way — the
//! first and only track of the file, numbered 0 — and copies an IAMF track's
//! descriptors, codec delay and pre-roll as they are; the name, language,
//! tags and shift given here replace what the encoder's file said.
//!
//! The file is written under a hidden temporary name beside its final one
//! and renamed when mkvmerge is done, so a file under its real name is whole:
//! a stopped remux does not leave half a track for a library to find.

use crate::config::{Config, Encoder, Track};
use crate::job::TrackRef;
use crate::progress::{Event, Progress};
use crate::run::{self, Stream};
use crate::tools::{self, Tool};
use crate::tracks;
use crate::{Error, Result};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The name the new track is given: what it is, then its language.
pub fn track_name(encoder: Encoder) -> &'static str {
    match encoder {
        Encoder::Hz | Encoder::Dee => "Atmos Français",
        // Atmos too, and not the TrueHD one it may sit beside.
        Encoder::Joc => "Atmos Français (E-AC-3)",
        Encoder::Dtsx => "DTS:X Français",
        Encoder::Iamf => "IAMF Français",
        Encoder::IamfBed => "IAMF Français (voices on the bed)",
    }
}

/// The names of a run's tracks, in their order: [`track_name`], and who
/// encoded it when the two TrueHD encoders both did, or the codec when an
/// IAMF is written in both — two tracks of one film are not told apart by
/// the same name.
pub fn track_names(tracks: &[Track], dts_opts: &str) -> Vec<String> {
    let has = |encoder| tracks.iter().any(|track| track.encoder == encoder);
    let both = has(Encoder::Hz) && has(Encoder::Dee);
    let codecs = tracks
        .iter()
        .any(|a| tracks.iter().any(|b| a.encoder == b.encoder && a != b));
    tracks
        .iter()
        .map(|track| match track.encoder {
            Encoder::Iamf | Encoder::IamfBed if codecs && let Some(codec) = track.codec => {
                format!("{} ({})", track_name(track.encoder), codec.label())
            }
            Encoder::Hz if both => format!("{} (harlettizer)", track_name(track.encoder)),
            Encoder::Dee if both => format!("{} (Dee)", track_name(track.encoder)),
            // A layout of the user's own is DTS-HD Master Audio without
            // the extension, and the track does not claim it.
            Encoder::Dtsx if !crate::encode::dts_is_x(dts_opts) => "DTS-HD MA Français".into(),
            encoder => track_name(encoder).to_string(),
        })
        .collect()
}

/// A track a run made, as the remux takes it.
#[derive(Debug, Clone, Copy)]
pub struct NewTrack<'a> {
    /// What the encoder wrote: a raw TrueHD stream, or an `.mka` of one
    /// IAMF track.
    pub stream: &'a Path,
    pub name: &'a str,
    /// Its tags, as [`crate::tags::write`] wrote them.
    pub tags: &'a Path,
}

/// 0.1 ms. A TrueHD access unit lasts 1/1200 s, which a millisecond clock
/// rounds by up to half a millisecond each time; a tenth of one keeps its
/// timestamps where they belong, and still spans any film.
const TIMESTAMP_SCALE: &str = "100000";

/// Write a new track alone, as an `.mka`, in the file [`temporary`] gives,
/// for [`crate::existing::put`] to name.
pub fn mka(
    config: &Config,
    track: NewTrack,
    start: f64,
    temporary: &Path,
    progress: Progress,
) -> Result<()> {
    let mkvmerge = tools::require(config, Tool::Mkvmerge)?;
    let mut command = crate::run::command(mkvmerge);
    command.args(["--gui-mode", "-o"]).arg(temporary).args([
        "--timestamp-scale",
        TIMESTAMP_SCALE,
        "--no-chapters",
    ]);
    new_track(&mut command, track, start, true);
    merge(command, temporary, progress)
}

/// Write the full film: the source's picture, subtitles, chapters and
/// attachments, the new tracks, the original, and the dub as it was; in
/// `temporary` as [`mka`] does.
pub fn mkv(
    config: &Config,
    source: &Path,
    original: &TrackRef,
    dub: &TrackRef,
    new: &[NewTrack],
    temporary: &Path,
    progress: Progress,
) -> Result<()> {
    let mkvmerge = tools::require(config, Tool::Mkvmerge)?;
    let ids = identify(&mkvmerge, source)?;
    let command = mkv_command(&mkvmerge, &ids, source, original, dub, new, temporary)?;
    merge(command, temporary, progress)
}

/// The mkvmerge that writes the full film into `temporary`: the source
/// first, then a file for each new track.
fn mkv_command(
    mkvmerge: &Path,
    ids: &Ids,
    source: &Path,
    original: &TrackRef,
    dub: &TrackRef,
    new: &[NewTrack],
    temporary: &Path,
) -> Result<Command> {
    let original_id = ids.audio(original.index)?;
    let dub_id = ids.audio(dub.index)?;
    let mut command = crate::run::command(mkvmerge);
    command
        .args(["--gui-mode", "-o"])
        .arg(temporary)
        .args(["--timestamp-scale", TIMESTAMP_SCALE])
        .args(["--audio-tracks", &format!("{original_id},{dub_id}")])
        .args([
            "--track-name",
            &format!("{original_id}:{}", original_name(original)),
        ])
        .args([
            "--language",
            &format!(
                "{original_id}:{}",
                tracks::iso3(original.language.as_deref())
            ),
        ])
        .args(["--default-track-flag", &format!("{original_id}:no")])
        .args(["--track-name", &format!("{dub_id}:{}", dub_name(dub))])
        .args(["--language", &format!("{dub_id}:fre")])
        .args(["--default-track-flag", &format!("{dub_id}:no")])
        .arg(source);
    // The picture first, then the new tracks — the first of them the one a
    // player starts on — the original and the dub; the subtitles keep their
    // own order after them.
    let mut order: Vec<String> = ids.video.iter().map(|id| format!("0:{id}")).collect();
    for (n, track) in new.iter().enumerate() {
        new_track(&mut command, *track, original.start, n == 0);
        order.push(format!("{}:0", n + 1));
    }
    order.push(format!("0:{original_id}"));
    order.push(format!("0:{dub_id}"));
    command.args(["--track-order", &order.join(",")]);
    Ok(command)
}

/// The options of a new track, then the file it is read from.
fn new_track(command: &mut Command, track: NewTrack, start: f64, default: bool) {
    let NewTrack { stream, name, tags } = track;
    let mut tag_option = std::ffi::OsString::from("0:");
    tag_option.push(tags);
    command
        .arg("--tags")
        .arg(tag_option)
        .args(["--language", "0:fre"])
        .args(["--track-name", &format!("0:{name}")])
        .args([
            "--default-track-flag",
            if default { "0:yes" } else { "0:no" },
        ]);
    let shift = (start * 1000.0).round() as i64;
    if shift != 0 {
        command.args(["--sync", &format!("0:{shift}")]);
    }
    // Only our tags on the new track: none of the stream's own, global or
    // per track. Neither encoder writes any today (harlettizer's Matroska
    // only names itself as muxing and writing application), so this is a
    // guard; it applies to this input alone, never to the source film's.
    command.args(["--no-global-tags", "--no-track-tags"]);
    command.arg(stream);
}

/// `<format> Original`: what the original's scene is, not a brand it may
/// not be. A DTS:X original is not an Atmos one.
fn original_name(track: &TrackRef) -> String {
    let label = track.spatial.as_deref().unwrap_or("");
    let format = if label.starts_with("DTS:X") {
        "DTS:X"
    } else if label.starts_with("Auro") {
        "Auro-3D"
    } else {
        "Atmos"
    };
    format!("{format} Original")
}

/// `Français (DTS 5.1)`: the dub as the source carried it.
fn dub_name(track: &TrackRef) -> String {
    let layout = match track.channels {
        0 => "?".to_string(),
        1 => "1.0".to_string(),
        2 => "2.0".to_string(),
        n => format!("{}.1", n - 1),
    };
    format!("Français ({} {layout})", track.codec)
}

/// Run mkvmerge, which writes `temporary`. It exits 0 when all went
/// well, 1 when it only warned — the file is written — and 2 on an error.
fn merge(command: Command, temporary: &Path, progress: Progress) -> Result<()> {
    let mut warnings = Vec::new();
    let (status, tail) = run::lines_status(command, |stream, line| {
        if let Some(percent) = line
            .strip_prefix("#GUI#progress ")
            .and_then(|p| p.trim().trim_end_matches('%').parse::<f64>().ok())
        {
            progress(Event::ratio("remuxing", percent / 100.0));
        } else if stream == Stream::Stdout && line.starts_with("#GUI#warning") {
            warnings.push(line.trim_start_matches("#GUI#warning").trim().to_string());
        }
    })?;
    match status.code() {
        Some(0) => {}
        Some(1) => {
            for warning in warnings {
                progress(Event::message(format!("mkvmerge: {warning}")));
            }
        }
        _ => {
            let _ = fs::remove_file(temporary);
            let why = tail
                .iter()
                .rev()
                .find(|l| l.starts_with("#GUI#error") || l.starts_with("Error"))
                .or(tail.last())
                .map(|l| l.trim_start_matches("#GUI#error").trim().to_string())
                .unwrap_or_else(|| "no detail".into());
            return Err(Error::Command {
                program: "mkvmerge".into(),
                status: status.to_string(),
                detail: why,
            });
        }
    }
    Ok(())
}

/// The longest name of a file here, in bytes. Most file systems take 255;
/// this is what earlier versions cut their names to, which are found again
/// only if it stays.
pub(crate) const LONGEST_NAME: usize = 249;

/// The file a remux writes beside `output` until it is whole, hidden and
/// with an extension no library scanner takes for a track:
/// `.omnifrog~<hash>.part`. It is one for each job (`dir`) and each of its
/// files, so that two runs that would give a track the same name do not write
/// into each other's, nor an `.mkv` and an `.mka` of one job; and the next
/// run of a job that was stopped removes what it left.
pub fn temporary(dir: &Path, output: &Path) -> Result<PathBuf> {
    let beside = output
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(beside).map_err(|e| Error::io(beside, e))?;
    // Where it is, not how it is written: `work` is one in each directory.
    let dir = std::path::absolute(dir).map_err(|e| Error::io(dir, e))?;
    let own = dir.join(output.file_name().unwrap_or_default());
    let name = crate::job::cut(&own.to_string_lossy(), crate::NAME);
    let path = beside.join(format!(".{name}.part"));
    let _ = fs::remove_file(&path);
    Ok(path)
}

/// The source's track numbers as mkvmerge counts them.
struct Ids {
    video: Vec<u64>,
    audio: Vec<u64>,
}

impl Ids {
    /// The mkvmerge number of the `index`-th audio track, from 1.
    fn audio(&self, index: u32) -> Result<u64> {
        self.audio.get(index as usize - 1).copied().ok_or_else(|| {
            Error::msg(format!(
                "mkvmerge sees no audio track {index} in the source"
            ))
        })
    }
}

#[derive(Deserialize)]
struct Identified {
    #[serde(default)]
    tracks: Vec<IdentifiedTrack>,
}

#[derive(Deserialize)]
struct IdentifiedTrack {
    id: u64,
    #[serde(rename = "type")]
    kind: String,
}

fn identify(mkvmerge: &Path, source: &Path) -> Result<Ids> {
    let mut command = crate::run::command(mkvmerge);
    command.arg("-J").arg(source);
    let json = run::output(command)?;
    let identified: Identified = serde_json::from_str(&json)
        .map_err(|e| Error::msg(format!("mkvmerge -J: unreadable ({e})")))?;
    let of = |kind: &str| {
        identified
            .tracks
            .iter()
            .filter(|t| t.kind == kind)
            .map(|t| t.id)
            .collect::<Vec<_>>()
    };
    Ok(Ids {
        video: of("video"),
        audio: of("audio"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(codec: &str, channels: u32, spatial: Option<&str>) -> TrackRef {
        TrackRef {
            index: 1,
            stream: 1,
            codec: codec.into(),
            channels,
            language: Some("eng".into()),
            title: None,
            spatial: spatial.map(str::to_string),
            start: 0.0,
        }
    }

    #[test]
    fn the_original_is_named_after_what_it_is() {
        assert_eq!(
            original_name(&track("TrueHD", 8, Some("TrueHD"))),
            "Atmos Original"
        );
        assert_eq!(
            original_name(&track("DTS", 8, Some("DTS:X-7.1.4+5"))),
            "DTS:X Original"
        );
        assert_eq!(
            original_name(&track("DTS", 8, Some("Auro-3D-13.1"))),
            "Auro-3D Original"
        );
        assert_eq!(dub_name(&track("DTS", 6, None)), "Français (DTS 5.1)");
    }

    #[test]
    fn the_new_track_is_shifted_by_the_originals_start() {
        let hz = NewTrack {
            stream: Path::new("vf.thd"),
            name: track_name(Encoder::Hz),
            tags: Path::new("tags.xml"),
        };
        let mut command = crate::run::command("mkvmerge");
        new_track(&mut command, hz, 2.0, true);
        let args: Vec<String> = command
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let sync = args.iter().position(|a| a == "--sync").unwrap();
        assert_eq!(args[sync + 1], "0:2000");
        assert_eq!(args.last().unwrap(), "vf.thd");
        // The stream's own tags are dropped, just before the stream itself.
        let n = args.len();
        assert_eq!(args[n - 3..n - 1], ["--no-global-tags", "--no-track-tags"]);
        // No shift for a track that starts with the picture.
        let mut command = crate::run::command("mkvmerge");
        new_track(&mut command, hz, 0.0, true);
        assert!(!command.get_args().any(|a| a == "--sync"));
    }

    #[test]
    fn an_iamf_track_is_named_for_what_it_is() {
        let mut command = crate::run::command("mkvmerge");
        new_track(
            &mut command,
            NewTrack {
                stream: Path::new("vf.mka"),
                name: track_name(Encoder::Iamf),
                tags: Path::new("tags.xml"),
            },
            0.084,
            true,
        );
        let args: Vec<String> = command
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let name = args.iter().position(|a| a == "--track-name").unwrap();
        assert_eq!(args[name + 1], "0:IAMF Français");
        let sync = args.iter().position(|a| a == "--sync").unwrap();
        assert_eq!(args[sync + 1], "0:84");
        assert_eq!(args.last().unwrap(), "vf.mka");
        assert_eq!(track_name(Encoder::Dee), "Atmos Français");
        assert_eq!(
            track_name(Encoder::IamfBed),
            "IAMF Français (voices on the bed)"
        );
    }

    #[test]
    fn the_film_carries_every_track_of_the_run_the_first_as_default() {
        let ids = Ids {
            video: vec![0],
            audio: vec![1, 2, 3],
        };
        let mut original = track("TrueHD", 8, Some("TrueHD"));
        original.start = 2.0;
        let mut dub = track("DTS", 6, None);
        dub.index = 3;
        let names = track_names(&tracks("hz,iamf", "flac"), "");
        assert_eq!(names, ["Atmos Français", "IAMF Français"]);
        let tracks = [
            NewTrack {
                stream: Path::new("vf.thd"),
                name: &names[0],
                tags: Path::new("tags-hz.xml"),
            },
            NewTrack {
                stream: Path::new("vf.mka"),
                name: &names[1],
                tags: Path::new("tags-iamf.xml"),
            },
        ];
        let command = mkv_command(
            Path::new("mkvmerge"),
            &ids,
            Path::new("film.mkv"),
            &original,
            &dub,
            &tracks,
            Path::new(".out.mkv.part"),
        )
        .unwrap();
        let args: Vec<String> = command
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        // The source, then each new track's file after its own options.
        let at = |what: &str| args.iter().position(|a| a == what).unwrap();
        assert!(at("film.mkv") < at("vf.thd") && at("vf.thd") < at("vf.mka"));
        let options = |from: &str, to: &str| args[at(from) + 1..at(to)].join(" ");
        let first = options("film.mkv", "vf.thd");
        assert!(first.contains("--tags 0:tags-hz.xml"), "{first}");
        assert!(first.contains("--track-name 0:Atmos Français"), "{first}");
        assert!(first.contains("--default-track-flag 0:yes"), "{first}");
        assert!(first.contains("--sync 0:2000"), "{first}");
        let second = options("vf.thd", "vf.mka");
        assert!(second.contains("--tags 0:tags-iamf.xml"), "{second}");
        assert!(second.contains("--track-name 0:IAMF Français"), "{second}");
        assert!(second.contains("--default-track-flag 0:no"), "{second}");
        assert!(second.contains("--sync 0:2000"), "{second}");
        // The picture, the new tracks in the encoders' order, the original,
        // the dub.
        assert_eq!(args[at("--track-order") + 1], "0:0,1:0,2:0,0:1,0:3");
        assert_eq!(args[at("--audio-tracks") + 1], "1,3");
    }

    fn tracks(encoders: &str, codecs: &str) -> Vec<Track> {
        Track::of(&encoders.parse().unwrap(), &codecs.parse().unwrap(), "")
    }

    #[test]
    fn an_iamf_in_both_codecs_says_which_is_which() {
        assert_eq!(
            track_names(&tracks("hz,iamf", "flac,opus"), ""),
            [
                "Atmos Français",
                "IAMF Français (FLAC)",
                "IAMF Français (Opus)"
            ]
        );
        assert_eq!(track_names(&tracks("iamf", "opus"), ""), ["IAMF Français"]);
    }

    #[test]
    fn two_truehd_tracks_say_who_encoded_them() {
        assert_eq!(
            track_names(&tracks("hz,dee,iamf-bed", "flac"), ""),
            [
                "Atmos Français (harlettizer)",
                "Atmos Français (Dee)",
                "IAMF Français (voices on the bed)"
            ]
        );
        assert_eq!(track_names(&tracks("dee", "flac"), ""), ["Atmos Français"]);
        // Without the 7.1.4 there is no DTS:X to name.
        assert_eq!(
            track_names(&tracks("hz,dtsx", "flac"), "--layout 7.1"),
            ["Atmos Français", "DTS-HD MA Français"]
        );
        // The lossy Atmos never shares the TrueHD one's name.
        assert_eq!(
            track_names(&tracks("hz,joc,dtsx", "flac"), ""),
            [
                "Atmos Français",
                "Atmos Français (E-AC-3)",
                "DTS:X Français"
            ]
        );
    }

    #[test]
    fn a_remux_in_progress_is_hidden_from_a_library() {
        // A file where the directory should be: making it is the only
        // thing that fails, on every system; the name is what matters.
        let dir = std::env::temp_dir();
        let taken = dir.join(format!("omnifrog-remux-{}", std::process::id()));
        fs::write(&taken, b"").unwrap();
        let job = Path::new("/work/F.omnifrog");
        let path = temporary(job, &taken.join("F.Omnifrog-x.mka"));
        assert!(path.is_err());
        let _ = fs::remove_file(&taken);
        let output = dir.join("F.Omnifrog-x.mka");
        let path = temporary(job, &output).unwrap();
        assert_eq!(path.parent(), Some(&*dir));
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with('.') && name.ends_with(".part"), "{name}");
        // Another run's, of the same film in another working directory.
        let other = temporary(Path::new("/other/F.omnifrog"), &output);
        assert_ne!(path, other.unwrap());
        // Another file of the same job, which a second run may be writing.
        let other = temporary(job, &output.with_extension("mkv"));
        assert_ne!(path, other.unwrap());
        // And one directory is one job, relative or not.
        let relative = Path::new("work/F.omnifrog");
        let here = std::env::current_dir().unwrap().join(relative);
        let [relative, here] = [relative, &here].map(|job| temporary(job, &output).unwrap());
        assert_eq!(relative, here);
    }
}
