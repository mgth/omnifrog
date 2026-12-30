//! What the track says about itself: Matroska tags of the track.
//!
//! The models and every parameter of the job travel *in* the `.mka` (and
//! the `.mkv`), rather than only in the file's name and in a manifest left
//! on a working disk. They are tags **of the track** — `TargetTypeValue` 30,
//! neither global tags nor an attachment — because that is the one form that
//! follows the track when it is remuxed from the `.mka` into a film's
//! `.mkv`, with mkvmerge as with ffmpeg. Their keys are upper-case with
//! underscores: ffmpeg upper-cases keys when it rewrites them, and reads a
//! `-xxx` suffix as a language code.
//!
//! The keys:
//!
//! - `OMNIFROG_DATE` — when the track was made, in UTC;
//! - `OMNIFROG_MODELS` — `objets: <name> [<checkpoint>] ; voix: <name> [<checkpoint>]`;
//! - `OMNIFROG_MANIFEST` — the job's manifest as JSON, minus what is only a
//!   resume's state and minus anything that names the machine it ran on: a
//!   path, wherever it stands, is its file name alone. A run that names
//!   several encoders tags each track with its own: the one encoder that
//!   made it, as `encoder`, and what that encoder left;
//! - `OMNIFROG_TOOL` — this program and its version, so a track says which
//!   of the two tools made it.

use crate::config::{Coded, Config, Encoder, Track, names_codec};
use crate::encode::{join, split};
use crate::job::{Manifest, SeparateState};
use crate::models::Catalogue;
use crate::tools::{self, Tool};
use crate::{Error, NAME, Result, VERSION, run};
use serde_json::Value;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Write the tags of `track` to `path`, in the XML
/// `mkvmerge --tags` reads (the one `mkvextract tags` writes). mkvmerge adds
/// the track's UID itself for the track `--tags TID:` names.
pub fn write(manifest: &Manifest, track: Track, catalogue: &Catalogue, path: &Path) -> Result<()> {
    let tags = [
        ("OMNIFROG_DATE", utc_now()),
        ("OMNIFROG_MODELS", models(manifest, catalogue)),
        ("OMNIFROG_MANIFEST", published(manifest, track)?),
        ("OMNIFROG_TOOL", format!("{NAME} {VERSION}")),
    ];
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
         <!DOCTYPE Tags SYSTEM \"matroskatags.dtd\">\n\
         <Tags>\n  <Tag>\n    <Targets>\n      <TargetTypeValue>30</TargetTypeValue>\n    </Targets>\n",
    );
    for (name, value) in tags {
        xml.push_str(&format!(
            "    <Simple>\n      <Name>{}</Name>\n      <String>{}</String>\n    </Simple>\n",
            escape(name),
            escape(&value)
        ));
    }
    xml.push_str("  </Tag>\n</Tags>\n");
    std::fs::write(path, xml).map_err(|e| Error::io(path, e))
}

/// `objets: <name> [<checkpoint>] ; voix: <name> [<checkpoint>]`.
fn models(manifest: &Manifest, catalogue: &Catalogue) -> String {
    let one = |model: &crate::job::ModelRef| match catalogue.get(&model.key) {
        Ok(entry) => format!("{} [{}]", entry.name, last_component(&model.checkpoint)),
        Err(_) => last_component(&model.checkpoint).to_string(),
    };
    format!(
        "objets: {} ; voix: {}",
        one(&manifest.model_original),
        one(&manifest.model_dub)
    )
}

/// The manifest as `track` carries it: what describes the
/// track — its sources, models, parameters and measurements — and nothing
/// that is only a resume's bookkeeping or a path on the machine that made
/// it. The source is its file name alone; the stems' signatures, which hold
/// its full path, are dropped with the rest of the state, and so are the
/// keys a later version wrote, which this one cannot vouch for. The free
/// options, the checkpoints and the encoder's own words keep the file name
/// of any path in them; the manifest itself keeps them whole, for the
/// encoder and for a resume. It is the track's own, not the run's: of the
/// encoders the run names, the one that made this track and what it left,
/// and of the IAMF codecs the track's; of their free options only this
/// one's — the others were handed to nothing that is in the track.
fn published(manifest: &Manifest, track: impl Into<Track>) -> Result<String> {
    let track = track.into();
    let encoder = track.encoder;
    let mut manifest = manifest.clone();
    let coded = Coded::of(&manifest.encoder_options(track));
    manifest.iamf_opts = manifest.iamf_opts_of(track);
    manifest.encoders = encoder.into();
    manifest.encodes.retain(|state| state.track() == track);
    manifest.extra.clear();
    for options in [
        &mut manifest.hz_opts,
        &mut manifest.joc_opts,
        &mut manifest.dts_opts,
        &mut manifest.iamf_opts,
    ] {
        *options = published_options(options);
    }
    for model in [&mut manifest.model_original, &mut manifest.model_dub] {
        model.checkpoint = last_component(&model.checkpoint).to_string();
    }
    for state in &mut manifest.encodes {
        state.summary = published_summary(&state.summary);
        // Where to listen is in the run's log: hundreds of lines, in a film.
        if let Some(outside) = &mut state.outside {
            outside.passages.clear();
        }
    }
    let manifest = &manifest;
    let mut value = serde_json::to_value(manifest)
        .map_err(|e| Error::msg(format!("the manifest as a tag: {e}")))?;
    let Value::Object(object) = &mut value else {
        return Err(Error::msg("the manifest is not an object"));
    };
    for state in ["done", "durations", "out_dir", "output"] {
        object.remove(state);
    }
    for (theirs, key) in [
        (Encoder::Hz, "hz_opts"),
        (Encoder::Dee, "dee_elements"),
        (Encoder::Joc, "joc_opts"),
        (Encoder::Dtsx, "dts_opts"),
    ] {
        if encoder != theirs {
            object.remove(key);
        }
    }
    for key in ["iamf_codec", "iamf_bitrate", "iamf_bits"] {
        object.remove(key);
    }
    if encoder.is_iamf() {
        // What the stream is really coded with, free options included.
        object.insert("iamf_codec".into(), coded.name.into());
        for (key, value) in [("iamf_bitrate", coded.bitrate), ("iamf_bits", coded.bits)] {
            if let Some(value) = value {
                object.insert(key.into(), value.into());
            }
        }
    } else {
        object.remove("iamf_opts");
    }
    if let Some(name) = manifest.source.file_name() {
        object.insert(
            "source".into(),
            Value::String(name.to_string_lossy().into_owned()),
        );
    }
    // The run's own setting says nothing of stems that say theirs: another
    // machine or an earlier run may have made them.
    if [&manifest.separate_original, &manifest.separate_dub]
        .into_iter()
        .all(|state| {
            state
                .as_ref()
                .is_some_and(SeparateState::knows_its_settings)
        })
    {
        object.remove("inference");
    }
    for separated in ["separate_original", "separate_dub"] {
        if let Some(Value::Object(inner)) = object.get_mut(separated) {
            inner.remove("signature");
        }
    }
    if let Some(Value::Object(master)) = object.get_mut("master") {
        master.remove("inputs");
    }
    if let Some(Value::Object(encode)) = object.get_mut("encode") {
        encode.remove("stream");
        // Said once already, as the track's options.
        encode.remove("options");
    }
    serde_json::to_string(&value).map_err(|e| Error::msg(format!("the manifest as a tag: {e}")))
}

/// What `track` is made with, as its tag would say it: two of them compare
/// whatever run, machine or directory each is from.
pub fn recipe(manifest: &Manifest, track: Track) -> Option<Manifest> {
    recorded(&published(manifest, track).ok()?)
}

/// The recipe in a track's tag. What the tag leaves out, being a resume's
/// alone, is empty.
fn recorded(tag: &str) -> Option<Manifest> {
    let mut value: Value = serde_json::from_str(tag).ok()?;
    let object = value.as_object_mut()?;
    for state in ["extract", "master", "encode"] {
        object.remove(state);
    }
    // Free options that name the codec say it, whichever it is.
    if object
        .get("iamf_opts")
        .and_then(Value::as_str)
        .is_some_and(names_codec)
    {
        object.remove("iamf_codec");
    }
    for (key, empty) in [("done", Value::from(0)), ("hz_opts", Value::from(""))] {
        object.entry(key).or_insert(empty);
    }
    for separated in ["separate_original", "separate_dub"] {
        if let Some(Value::Object(inner)) = object.get_mut(separated) {
            inner.entry("signature").or_insert("".into());
        }
    }
    serde_json::from_value(value).ok()
}

/// The recipe of each track of the file at `path` that carries one; none
/// when one of them cannot be read, or it was made by something else.
pub fn read(config: &Config, path: &Path) -> Vec<Manifest> {
    let Ok(ffprobe) = tools::require(config, Tool::Ffprobe) else {
        return Vec::new();
    };
    let mut command = run::command(ffprobe);
    command
        .args(["-v", "error", "-select_streams", "a", "-of", "json"])
        .args(["-show_entries", "stream_tags=OMNIFROG_MANIFEST"])
        .arg(path);
    let said = run::output(command)
        .ok()
        .and_then(|json| serde_json::from_str::<Value>(&json).ok())
        .unwrap_or_default();
    let streams = said["streams"].as_array().into_iter().flatten();
    streams
        .filter_map(|stream| stream["tags"]["OMNIFROG_MANIFEST"].as_str())
        .map(recorded)
        .collect::<Option<_>>()
        .unwrap_or_default()
}

/// What separates the parts of a path, on any system: a manifest made on
/// one is read on another, so neither is left to the system this runs on.
const SEPARATORS: [char; 2] = ['/', '\\'];

/// The last component of `text` when it is a path — it holds a separator,
/// or starts at a home directory — and `text` itself otherwise.
fn last_component(text: &str) -> &str {
    let path = text.trim_end_matches(SEPARATORS);
    match path.rsplit(SEPARATORS).next() {
        // Nothing but separators: the root, which says nothing of a machine.
        None | Some("") => text,
        // `~name` is somebody's home, and the name is theirs.
        Some(home) if home == path && home.starts_with('~') => "~",
        Some(name) => name,
    }
}

/// An encoder's free options as the tag carries them: every path in them is
/// its file name, and the rest is as it was typed.
///
/// A path is told by its shape and not by the option it follows: the
/// options are harlettizer's, passed on as they are, and this program does
/// not know them all. So a value with a separator that is no path — a ratio,
/// `1/2` — is published by its last part too. That is the safe side: a tag
/// that says a little less of an option, against one that says where
/// somebody keeps their files, in a film that is passed around.
fn published_options(options: &str) -> String {
    // Options that do not split were handed to no encoder, and nothing in
    // them can be told from a path.
    let Ok(words) = split(options) else {
        return String::new();
    };
    let published: Vec<String> = words.iter().map(|word| published_word(word)).collect();
    if published == words {
        return options.to_string();
    }
    join(&published)
}

/// One word of the options: a value of its own, or one attached to its
/// option, `--config=<path>` or `-c<path>`, which keeps the option.
fn published_word(word: &str) -> String {
    let attached = match word.find('=') {
        _ if !word.starts_with('-') => 0,
        Some(at) if !word[..at].contains(SEPARATORS) => at + 1,
        _ if word[1..].starts_with(|c: char| c.is_ascii_alphabetic()) => 2,
        _ => 0,
    };
    let (option, value) = word.split_at(attached);
    format!("{option}{}", last_component(value))
}

/// What the encoder said of itself, without the directories of a path it
/// quotes — a warning may name a file.
///
/// Only what starts as a path from a root, a home or the current directory
/// is one here: prose has its own slashes, `768 kb/s`. Nothing says where a
/// path with a space in it ends, so it is taken to go on to the last
/// separator of its part of the summary; words may be lost with it, never a
/// directory kept.
fn published_summary(summary: &str) -> String {
    summary
        .split("; ")
        .map(|part| {
            let Some(start) = path_start(part) else {
                return part.to_string();
            };
            let end = part.rfind(SEPARATORS).map_or(start, |at| at + 1);
            format!("{}{}", &part[..start], &part[end.max(start)..])
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Where the first path of a sentence starts.
fn path_start(text: &str) -> Option<usize> {
    let mut before = ' ';
    for (at, c) in text.char_indices() {
        let begins = before.is_whitespace() || "'\"`([<=:,".contains(before);
        before = c;
        if !begins || c.is_whitespace() {
            continue;
        }
        let word = text[at..].split(char::is_whitespace).next().unwrap_or("");
        let after = word[c.len_utf8()..].trim_start_matches('.');
        let path = match c {
            '/' | '\\' => word.len() > 1,
            '.' => after.starts_with(SEPARATORS),
            '~' => word.contains(SEPARATORS) && !after.starts_with(|c: char| c.is_ascii_digit()),
            c if c.is_ascii_alphabetic() => after
                .strip_prefix(':')
                .is_some_and(|rest| rest.starts_with(SEPARATORS)),
            _ => false,
        };
        if path {
            return Some(at);
        }
    }
    None
}

/// Now, as `2026-09-21T18:04:05Z`.
pub fn utc_now() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    utc(seconds)
}

/// A count of seconds since 1970 as a UTC date and time. The civil date is
/// Howard Hinnant's days-from-epoch algorithm, which is exact over the whole
/// proleptic Gregorian calendar and needs no table.
fn utc(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let second_of_day = seconds % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        second_of_day / 3_600,
        second_of_day / 60 % 60,
        second_of_day % 60
    )
}

/// The five characters XML reserves.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IamfCodec;

    #[test]
    fn a_count_of_seconds_is_the_calendar_date() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(1_790_013_845), "2026-09-21T18:04:05Z");
        assert_eq!(utc(4_107_542_399), "2100-02-28T23:59:59Z");
    }

    #[test]
    fn a_track_carries_the_options_of_its_own_encoder_only() {
        let mut manifest = crate::job::tests::manifest();
        manifest.iamf_opts = "--codec opus".into();
        let tag: Value =
            serde_json::from_str(&published(&manifest, Encoder::Iamf).unwrap()).unwrap();
        assert_eq!(tag["encoder"], "iamf");
        assert_eq!(tag["iamf_opts"], "--codec opus");
        assert!(tag.get("hz_opts").is_none(), "{tag}");
        assert!(tag.get("done").is_none(), "{tag}");
        assert_eq!(tag["source"], "Some.Film.mkv");
        let tag: Value = serde_json::from_str(&published(&manifest, Encoder::Hz).unwrap()).unwrap();
        assert_eq!(tag["hz_opts"], "--presentations");
        assert!(tag.get("iamf_opts").is_none(), "{tag}");
        // The mode is the encoder the track records, with the same options.
        let tag: Value =
            serde_json::from_str(&published(&manifest, Encoder::IamfBed).unwrap()).unwrap();
        assert_eq!(tag["encoder"], "iamf-bed");
        assert_eq!(tag["iamf_opts"], "--codec opus");
        assert!(tag.get("hz_opts").is_none(), "{tag}");
    }

    #[test]
    fn a_track_carries_its_iamf_codec_and_an_opus_bitrate_only() {
        let mut manifest = crate::job::tests::manifest();
        let tag: Value =
            serde_json::from_str(&published(&manifest, Encoder::Iamf).unwrap()).unwrap();
        assert_eq!(tag["iamf_codec"], "flac");
        assert!(tag.get("iamf_bitrate").is_none(), "{tag}");
        manifest.iamf_codecs = IamfCodec::Opus.into();
        manifest.iamf_bitrate = 48;
        let tag: Value =
            serde_json::from_str(&published(&manifest, Encoder::Iamf).unwrap()).unwrap();
        assert_eq!(tag["iamf_codec"], "opus");
        assert_eq!(tag["iamf_bitrate"], 48);
        let tag: Value = serde_json::from_str(&published(&manifest, Encoder::Hz).unwrap()).unwrap();
        assert!(tag.get("iamf_codec").is_none(), "{tag}");
        assert!(tag.get("iamf_bitrate").is_none(), "{tag}");
    }

    #[test]
    fn each_codec_of_an_iamf_carries_its_own() {
        let mut manifest = crate::job::tests::manifest();
        manifest.encoders = Encoder::Iamf.into();
        manifest.iamf_codecs = "flac,opus".parse().unwrap();
        manifest.iamf_bits = Some(16);
        let tags: Vec<Value> = manifest
            .tracks()
            .into_iter()
            .map(|track| serde_json::from_str(&published(&manifest, track).unwrap()).unwrap())
            .collect();
        assert_eq!(tags[0]["iamf_codec"], "flac");
        assert_eq!(tags[0]["iamf_bits"], 16);
        assert!(tags[0].get("iamf_bitrate").is_none());
        assert_eq!(tags[1]["iamf_codec"], "opus");
        assert_eq!(tags[1]["iamf_bitrate"], 64);
        assert!(tags[1].get("iamf_bits").is_none());
        // Free options that say what to code with are what the tag says,
        // not the settings they push aside.
        for (free, codec, bitrate, bits) in [
            ("--codec opus --bitrate 48", "opus", Some(48), None),
            ("--codec opus", "opus", Some(96), None),
            ("--codec flac", "flac", None, None),
            ("--codec lpcm --bits 32", "lpcm", None, Some(32)),
        ] {
            manifest.iamf_opts = free.into();
            let [track] = manifest.tracks()[..] else {
                panic!("one track: {free}");
            };
            let tag: Value = serde_json::from_str(&published(&manifest, track).unwrap()).unwrap();
            assert_eq!(tag["iamf_codec"], codec, "{free}");
            assert_eq!(tag.get("iamf_bitrate").and_then(Value::as_i64), bitrate);
            assert_eq!(tag.get("iamf_bits").and_then(Value::as_i64), bits);
        }
    }

    #[test]
    fn each_track_of_a_run_with_several_encoders_carries_its_own() {
        let mut manifest = crate::job::tests::manifest();
        manifest.encoders = "hz,iamf".parse().unwrap();
        manifest.iamf_opts = "--overlay-cost 0".into();
        manifest.iamf_bits = Some(16);
        let encoded = |encoder: Encoder, stream: &str, depth| crate::job::EncodeState {
            encoder,
            codec: None,
            stream: stream.into(),
            summary: format!("by {}", encoder.code()),
            depth,
            options: Some(manifest.encoder_options(encoder)),
            outside: None,
        };
        manifest.encodes = vec![
            encoded(Encoder::Hz, "3.master/vf.thd", Some(24)),
            encoded(Encoder::Iamf, "3.master/vf.mka", None),
        ];
        let tag = |encoder| -> Value {
            serde_json::from_str(&published(&manifest, encoder).unwrap()).unwrap()
        };
        // The shape a run with that one encoder gives: a reader of the tag
        // is told of one encoder, the track's.
        let hz = tag(Encoder::Hz);
        assert_eq!(hz["encoder"], "hz");
        assert_eq!(hz["encode"]["encoder"], "hz");
        assert_eq!(hz["encode"]["summary"], "by hz");
        assert_eq!(hz["encode"]["depth"], 24);
        assert!(hz["encode"].get("stream").is_none(), "{hz}");
        // What the encoder was handed is said once, as the track's options.
        assert!(hz["encode"].get("options").is_none(), "{hz}");
        // A depth asked of IAMF is nothing of a TrueHD track's.
        assert!(hz.get("iamf_bits").is_none(), "{hz}");
        assert_eq!(hz["hz_opts"], "--presentations");
        assert!(hz.get("iamf_opts").is_none(), "{hz}");
        let iamf = tag(Encoder::Iamf);
        assert_eq!(iamf["encoder"], "iamf");
        assert_eq!(iamf["encode"]["summary"], "by iamf");
        assert_eq!(iamf["iamf_opts"], "--overlay-cost 0");
        assert!(iamf.get("hz_opts").is_none(), "{iamf}");
        for other in ["joc_opts", "dts_opts"] {
            assert!(hz.get(other).is_none() && iamf.get(other).is_none());
        }
        let joc = tag(Encoder::Joc);
        assert_eq!(joc["encoder"], "joc");
        assert_eq!(joc["joc_opts"], "--bitrate 768");
        assert!(joc.get("hz_opts").is_none() && joc.get("dts_opts").is_none());
        assert!(joc.get("encode").is_none(), "{joc}");
        let dtsx = tag(Encoder::Dtsx);
        assert_eq!(dtsx["dts_opts"], "");
        assert!(dtsx.get("joc_opts").is_none() && dtsx.get("iamf_codec").is_none());
    }

    /// The options `encoder` reads, in a manifest and in the tag.
    fn options_of(manifest: &mut Manifest, encoder: Encoder) -> (&'static str, &mut String) {
        match encoder {
            Encoder::Hz => ("hz_opts", &mut manifest.hz_opts),
            Encoder::Joc => ("joc_opts", &mut manifest.joc_opts),
            Encoder::Dtsx => ("dts_opts", &mut manifest.dts_opts),
            _ => ("iamf_opts", &mut manifest.iamf_opts),
        }
    }

    #[test]
    fn a_path_in_the_options_is_published_as_its_file_name() {
        let cases = [
            // A value of its own, from a root, a home, or where it ran.
            ("--config /elsewhere/x.yaml", "--config x.yaml"),
            ("--config ./x.yaml", "--config x.yaml"),
            ("--config ../x.yaml", "--config x.yaml"),
            ("--config sub/x.yaml", "--config x.yaml"),
            ("--config ~/x.yaml", "--config x.yaml"),
            ("--config ~someone/x.yaml", "--config x.yaml"),
            (r"--config C:\Dir\x.yaml", "--config x.yaml"),
            ("--config C:/Dir/x.yaml", "--config x.yaml"),
            (r"--config ..\x.yaml", "--config x.yaml"),
            (r"--config \\server\share\x.yaml", "--config x.yaml"),
            // Attached to its option.
            ("--config=/elsewhere/x.yaml", "--config=x.yaml"),
            ("--config=./x.yaml", "--config=x.yaml"),
            ("--config=../x.yaml", "--config=x.yaml"),
            ("--config=sub/x.yaml", "--config=x.yaml"),
            ("--config=~/x.yaml", "--config=x.yaml"),
            (r"--config=C:\Dir\x.yaml", "--config=x.yaml"),
            ("--config=C:/Dir/x.yaml", "--config=x.yaml"),
            (r"--config=..\x.yaml", "--config=x.yaml"),
            ("-c/elsewhere/x.yaml", "-cx.yaml"),
            // Quoted: still one word, with its space.
            (
                r#"--config "/else where/my x.yaml" --bits 24"#,
                r#"--config "my x.yaml" --bits 24"#,
            ),
            (
                r#"--config='C:\Else Where\my x.yaml'"#,
                r#""--config=my x.yaml""#,
            ),
            (r#""--config=/else where/x.yaml""#, "--config=x.yaml"),
            // What the encoder is told to write, a directory, a home alone.
            (
                "--overlay-report /elsewhere/r.json",
                "--overlay-report r.json",
            ),
            ("--out-dir /elsewhere/reports/", "--out-dir reports"),
            ("--out-dir ~someone", "--out-dir ~"),
            // Not a path, but nothing tells it from one: the safe side.
            ("--ratio 1/2", "--ratio 2"),
            // No separator, no path: as typed, spacing and quotes included.
            (
                "--bitrate 768  --layout=7.1.4",
                "--bitrate 768  --layout=7.1.4",
            ),
            (
                "--config 'x.yaml' --codec opus",
                "--config 'x.yaml' --codec opus",
            ),
            ("", ""),
        ];
        for encoder in [Encoder::Hz, Encoder::Joc, Encoder::Dtsx, Encoder::Iamf] {
            for (given, expected) in cases {
                let mut manifest = crate::job::tests::manifest();
                let (key, options) = options_of(&mut manifest, encoder);
                *options = given.into();
                let before = manifest.clone();
                let tag: Value =
                    serde_json::from_str(&published(&manifest, encoder).unwrap()).unwrap();
                assert_eq!(tag[key], expected, "{key}: {given}");
                // The same words but for the directories.
                let words = |text: &str| split(text).unwrap().len();
                assert_eq!(words(expected), words(given), "{given}");
                // The encoder, and the run that resumes, get what was typed.
                assert_eq!(manifest, before);
                assert!(
                    manifest.encoder_options(encoder).ends_with(given),
                    "{given}"
                );
            }
        }
    }

    #[test]
    fn a_summary_keeps_its_slashes_and_no_directory() {
        for (said, expected) in [
            (
                "E-AC-3 at 768 kb/s; 15 carried",
                "E-AC-3 at 768 kb/s; 15 carried",
            ),
            ("~3 dB, 5.1 / 7.1", "~3 dB, 5.1 / 7.1"),
            (
                "at 768 kb/s; cannot read `/else where/job/x.wav`; -27 LKFS",
                "at 768 kb/s; cannot read `x.wav`; -27 LKFS",
            ),
            (r"no C:\Else Where\x.yaml here", "no x.yaml here"),
            ("no  ~/dir/x.yaml", "no  x.yaml"),
            ("no ../dir/x.yaml", "no x.yaml"),
            ("é /elsewhere/é.wav", "é é.wav"),
        ] {
            assert_eq!(published_summary(said), expected);
        }
    }

    #[test]
    fn a_track_says_what_its_stems_were_made_with() {
        use crate::config::Inference;
        use crate::job::MadeWith;
        let state = |batch_size| {
            Some(SeparateState {
                signature: String::new(),
                elements: vec!["0".into(), "1".into()],
                made_with: vec![
                    MadeWith {
                        inference: Inference::default(),
                        elements: vec!["0".into()],
                    },
                    MadeWith {
                        inference: Inference {
                            batch_size,
                            ..Inference::default()
                        },
                        elements: vec!["1".into()],
                    },
                ],
                unrecorded: None,
                lkfs: -27.0,
                identical: None,
            })
        };
        let mut manifest = crate::job::tests::manifest();
        let tag = |manifest: &Manifest| -> Value {
            serde_json::from_str(&published(manifest, Encoder::Hz).unwrap()).unwrap()
        };
        manifest.separate_original = state(4);
        // Of the dub nothing is known: the run's settings are the best word.
        assert_eq!(tag(&manifest)["inference"]["batch_size"], 1);
        manifest.separate_dub = state(4);
        manifest.inference.batch_size = 2;
        let four = tag(&manifest);
        assert!(four.get("inference").is_none(), "{four}");
        for separated in ["separate_original", "separate_dub"] {
            let made = &four[separated]["made_with"];
            assert_eq!(made[0]["batch_size"], 1);
            assert_eq!(made[1]["batch_size"], 4);
            assert_eq!(made[1]["elements"], serde_json::json!(["1"]));
        }
        manifest.separate_original = state(1);
        assert_ne!(tag(&manifest), four);
    }

    #[test]
    fn no_directory_of_the_machine_reaches_the_tag() {
        use crate::job::{EncodeState, MasterState};
        // Every field that can hold a path holds one under `private`.
        let mut manifest = crate::job::tests::manifest();
        manifest.source = "/private/films/Some.Film.mkv".into();
        manifest.out_dir = Some("/private/out".into());
        manifest.outputs = vec!["/private/out/Some.Film.mka".into()];
        manifest.model_original.checkpoint = "/private/models/vo.ckpt".into();
        manifest.model_dub.checkpoint = r"C:\private\models\vf.ckpt".into();
        for options in [
            &mut manifest.hz_opts,
            &mut manifest.joc_opts,
            &mut manifest.dts_opts,
            &mut manifest.iamf_opts,
        ] {
            *options = "--config /private/x.yaml --overlay-report=/private/r.json".into();
        }
        let separated = SeparateState {
            signature: "/private/films/Some.Film.mkv|/private/models/vo.ckpt".into(),
            elements: vec!["0".into()],
            made_with: Vec::new(),
            unrecorded: None,
            lkfs: -27.0,
            identical: None,
        };
        manifest.separate_original = Some(separated.clone());
        manifest.separate_dub = Some(separated);
        manifest.master = Some(MasterState {
            voices: 1,
            gain_db: 0.0,
            frames: 48_000,
            inputs: vec!["/private/job/2.stems/0.wav".into()],
            clipped: 0,
            duplicates: None,
        });
        manifest.extra.insert(
            "tools".into(),
            serde_json::json!({"harlettizer": "/private/bin/harlettizer"}),
        );
        let encoders = [
            Encoder::Hz,
            Encoder::Dee,
            Encoder::Joc,
            Encoder::Dtsx,
            Encoder::Iamf,
            Encoder::IamfBed,
        ];
        manifest.encodes = encoders
            .map(|encoder| EncodeState {
                encoder,
                codec: None,
                stream: "/private/job/3.master/vf".into(),
                summary: "FLAC; cannot write /private/r.json".into(),
                depth: None,
                options: Some(manifest.encoder_options(encoder)),
                outside: None,
            })
            .to_vec();
        for encoder in encoders {
            let tag = published(&manifest, encoder).unwrap();
            assert!(!tag.contains("private"), "{tag}");
            let tag: Value = serde_json::from_str(&tag).unwrap();
            assert_eq!(tag["source"], "Some.Film.mkv");
            assert_eq!(tag["model_dub"]["checkpoint"], "vf.ckpt");
            assert_eq!(tag["encode"]["summary"], "FLAC; cannot write r.json");
        }
        // The other tag that names the checkpoints, of the catalogue or not.
        let listed = models(&manifest, &Catalogue::embedded().unwrap());
        assert!(
            listed.contains("[vo.ckpt]") && !listed.contains("private"),
            "{listed}"
        );
        let unlisted = models(&manifest, &Catalogue { models: Vec::new() });
        assert_eq!(unlisted, "objets: vo.ckpt ; voix: vf.ckpt");
    }

    #[test]
    fn reserved_characters_are_escaped() {
        assert_eq!(
            escape(r#"a<b & "c">'d'"#),
            "a&lt;b &amp; &quot;c&quot;&gt;&apos;d&apos;"
        );
    }
}
