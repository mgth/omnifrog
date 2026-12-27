//! The re-voiced master set, encoded: as TrueHD Atmos by harlettizer or by
//! Dee, or as IAMF by harlettizer.
//!
//! The two TrueHD encoders read the same master set and write the same kind
//! of stream; they differ in what they do with it.
//!
//! **harlettizer**, the open encoder, runs as an *overlay*: the original's
//! elements are kept exactly as they were — their metadata element for
//! element, their samples copied wherever no voice reaches them — and only
//! the voices are panned onto them. The one thing to decide besides the
//! number of voices is how deep to round the few elements a voice was mixed
//! into, and that is measured on the original ([`crate::depth`]). Every
//! other option is harlettizer's own, passed through as the configuration's
//! `hz_opts` says: a new option of the encoder asks nothing of this program.
//! An overlay that falls outside one of its bounds is refused, its stream
//! written and whole: it is kept, and the run warns of what is wrong with it
//! and where ([`crate::outside`]) — there is no fallback to a mode nobody
//! chose.
//!
//! **Dee** re-clusters the whole scene into twelve, fourteen or sixteen
//! elements, as a delivered stream carries. It runs under Wine on Linux, it
//! cannot open a path with an accent in it, and under memory pressure it can
//! hit an access violation after which it stops making progress without ever
//! exiting: that line is watched for, and Dee is killed with a message that
//! says why.
//!
//! **IAMF** is the open format a browser or a television decodes, and
//! harlettizer writes it straight into an `.mka` of one track — the remux
//! takes that as it would take a raw stream. It never goes through TrueHD:
//! harlettizer reads the master set and codes IAMF v2.0 objects from it,
//! with no bound of sixteen. Two ways to carry the voices:
//!
//! - **`iamf`**, the overlay: the original's elements kept as they are, and
//!   the voices panned onto them exactly as the TrueHD overlay pans them —
//!   the same objects, the same projection, the same guards, refused the
//!   same way;
//! - **`iamf-bed`**: the voices put on the fixed bed, and the original's
//!   other objects left independent.
//!
//! Every other option is harlettizer's own, passed through as `iamf_opts`
//! says.
//!
//! **E-AC-3 with joint object coding** (`encoder: joc`) and **DTS:X**
//! (`encoder: dtsx`) are harlettizer's too, and neither is an overlay: each
//! reads the re-voiced master set — the original's elements and the voices,
//! objects among the others — and makes of the whole scene what its format
//! carries. `harlettizer ac3 --eac3 --joc` renders a 5.1 core and codes the
//! elements beside it as objects, fifteen at most, a master with more
//! folded into them; it writes a raw stream. `harlettizer dts` renders the
//! scene to the fixed 7.1.4 of the DTS:X standard profile and codes it
//! losslessly beside a 5.1 core, into an `.mka` of one track that says how
//! much of its last frame is padding. Their options are `joc_opts` and
//! `dts_opts`.
//!
//! Dee reads the master set's interleaved CAF, which is built from the mono
//! waveforms just before and removed once the stream is written: it is
//! twenty-odd gigabytes a film, and the waveforms it is made of are still
//! there. A harlettizer that has `--mono-prefix` reads those waveforms where
//! they are, linked under one prefix, and no CAF is written at all; one that
//! has not gets the CAF too.

mod batch;
pub(crate) use batch::Batch;

use crate::config::{
    Coded, Config, DTS_X_LAYOUT, Encoder, IamfCodec, Track, dee_clusters, has_switch,
    iamf_bits_for, names_codec, option_value,
};
use crate::job::{Job, Manifest};
use crate::master::{REVOICED, Revoiced};
use crate::outside::Outside;
use crate::progress::{Event, Progress};
use crate::run::{self, Stream};
use crate::tools::{self, Tool};
use crate::{Error, Result, caf, depth, gpu};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// What an encode left.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// `3.master/vf.thd`, or `3.master/vf.mka` for IAMF; see [`stream`].
    pub stream: PathBuf,
    /// The command, then everything the encoder said.
    pub log: PathBuf,
    /// The line worth reading without opening the log.
    pub summary: String,
    /// What the mixed elements were rounded to, harlettizer's overlay only.
    pub depth: Option<u32>,
    /// What the encoder found wrong with the stream, harlettizer's overlay
    /// only.
    pub outside: Option<Outside>,
}

/// The most elements a TrueHD stream carries, and so the most an overlay can
/// keep the original's elements as.
pub const MOST_ELEMENTS: usize = 16;

/// Whether harlettizer can overlay voices onto an original of `elements`
/// waveforms, and if not, what to do instead.
///
/// An overlay keeps every element of the original as it is, so the stream
/// has as many as the original — and a TrueHD stream holds sixteen. A DTS:X
/// 7.1.4 with five objects decodes to seventeen, and cannot be overlaid; it
/// is not the kind of thing a quiet fallback to a fold should decide, so
/// the run stops and says what would work.
pub fn overlay_fits(elements: usize) -> Result<()> {
    if elements <= MOST_ELEMENTS {
        return Ok(());
    }
    Err(Error::msg(format!(
        "the original has {elements} elements and a TrueHD stream carries {MOST_ELEMENTS}, so \
         harlettizer cannot keep them all and overlay the voices onto them. Encode with Dee \
         (`--encoder dee`), which re-clusters the whole scene into {MOST_ELEMENTS}, or as IAMF \
         (`--encoder iamf`), which has no such bound; the extraction is kept."
    )))
}

/// The stream's path inside `3.master/`: a raw TrueHD stream, or the `.mka`
/// harlettizer writes IAMF into. Each encoder has a name of its own —
/// `vf-dee.thd` for Dee, `vf-bed.mka` with the voices on the bed — so the
/// streams of a run that names several sit beside one another; so has the
/// Opus IAMF, `vf-opus.mka`, beside the FLAC one.
pub fn stream(job: &Job, track: impl Into<Track>) -> PathBuf {
    job.master_dir().join(stream_name(track.into()))
}

fn stream_name(track: Track) -> String {
    let codec = track.codec_part();
    match track.encoder {
        Encoder::Hz => format!("{REVOICED}.thd"),
        Encoder::Dee => format!("{REVOICED}-dee.thd"),
        Encoder::Joc => format!("{REVOICED}.ec3"),
        Encoder::Dtsx => format!("{REVOICED}-dts.mka"),
        Encoder::Iamf => format!("{REVOICED}{codec}.mka"),
        Encoder::IamfBed => format!("{REVOICED}-bed{codec}.mka"),
    }
}

/// Where an earlier version wrote the stream of `track` when it is not where
/// [`stream`] says: 0.1.0, which knew one encoder a run, had Dee's at
/// `vf.thd`, now harlettizer's alone; and an IAMF of another codec was where
/// the FLAC one is while a run had one codec. A job it finished still
/// records it there.
pub(crate) fn former_stream(job: &Job, track: Track) -> Option<PathBuf> {
    match (track.encoder, track.codec) {
        (Encoder::Dee, _) => Some(stream(job, Encoder::Hz)),
        (encoder, Some(IamfCodec::Opus | IamfCodec::Lpcm)) => Some(stream(job, encoder)),
        _ => None,
    }
}

/// The option of `harlettizer iamf` that says what becomes of the voices:
/// `--overlay` panned onto the master's objects, `--voices-to-bed` put on
/// the bed. `None` for an encoder that is not IAMF.
pub(crate) fn voices_flag(encoder: Encoder) -> Option<&'static str> {
    match encoder {
        Encoder::Iamf => Some("--overlay"),
        Encoder::IamfBed => Some("--voices-to-bed"),
        Encoder::Hz | Encoder::Dee | Encoder::Joc | Encoder::Dtsx => None,
    }
}

/// The flags this program gives harlettizer itself whatever the free
/// options of `encoder` say, and which those cannot hold too: one given
/// twice is refused, and so are the two ways of placing an IAMF's voices
/// together. `--objects`, `--fold-depth` and an IAMF's `--bits` are not
/// among them, being left to the options that have them.
pub fn supplied(encoder: Encoder) -> &'static [&'static str] {
    match encoder {
        Encoder::Hz => &["--overlay", "--out", "--progress", "--mono-prefix"],
        Encoder::Joc => &["--eac3", "--joc", "--out", "--progress", "--mono-prefix"],
        Encoder::Dtsx => &["--out", "--progress", "--mono-prefix"],
        Encoder::Iamf | Encoder::IamfBed => &[
            "--overlay",
            "--voices-to-bed",
            "--out",
            "--progress",
            "--mono-prefix",
        ],
        Encoder::Dee => &[],
    }
}

/// The command of harlettizer's that writes what `encoder` asks for by
/// rendering the whole scene, the flags that make it that format, and what
/// its `--help` has to offer for it; `None` for an encoder that is not one
/// of the two.
fn render(encoder: Encoder) -> Option<(&'static str, &'static [&'static str], &'static str)> {
    match encoder {
        Encoder::Joc => Some(("ac3", &["--eac3", "--joc"], "--joc")),
        // The layout is left to harlettizer: 7.1.4, the DTS:X profile.
        Encoder::Dtsx => Some(("dts", &[], "--layout")),
        _ => None,
    }
}

/// Whether `harlettizer dts` handed these options writes the DTS:X profile:
/// it does unless they ask for another `--layout` — `7.1` or `5.1`, which
/// are DTS-HD Master Audio and nothing more. Options that cannot be split
/// name no layout; the encode refuses them itself.
pub fn dts_is_x(options: &str) -> bool {
    dts_layout(options).is_none()
}

/// The layout `harlettizer dts` handed these options renders to in place of
/// the DTS:X profile's 7.1.4; `None` when it writes that profile.
fn dts_layout(options: &str) -> Option<String> {
    option_value(options, "--layout").filter(|layout| layout != DTS_X_LAYOUT)
}

/// What `encoder` writes in a run with these `dts_opts`, as a person names
/// it: [`Encoder::describe`], unless the options ask `dtsx` for a layout
/// without the extension.
pub fn described(track: impl Into<Track>, dts_opts: &str) -> String {
    let track = track.into();
    match dts_layout(dts_opts) {
        Some(layout) if track.encoder == Encoder::Dtsx => {
            format!("DTS-HD Master Audio {layout} by harlettizer")
        }
        _ => track.describe(),
    }
}

/// What `harlettizer ac3 --help` or `dts --help` says, or why this
/// harlettizer cannot encode what `encoder` asks: it has no such command,
/// or one from before the format — an `ac3` without joint object coding.
pub(crate) fn render_help(program: &Path, encoder: Encoder, within: Duration) -> Result<String> {
    let Some((command, _, offered)) = render(encoder) else {
        return Ok(String::new());
    };
    let help = help(program, command, within)?;
    renders(program, command, offered, help.as_deref(), encoder)?;
    Ok(help.unwrap_or_default())
}

/// How long harlettizer may take to say what a command of its takes, when a
/// run cannot do without: it is a fraction of a second, a program that hangs
/// apart.
pub(crate) const HELP: Duration = Duration::from_secs(60);

/// What the `--help` of harlettizer's `command` says; `None` when it fails,
/// as it does for a command it does not have.
fn help(program: &Path, command: &str, within: Duration) -> Result<Option<String>> {
    let mut asked = crate::run::command(program);
    asked.args([command, "--help"]);
    let said = crate::run::answer(asked, within)?;
    Ok(said.status.success().then_some(said.stdout))
}

/// Whether the `--help` of harlettizer's `command` — `None` when it has no
/// such command — offers what `encoder` asks of it, and if not the reason.
fn renders(
    program: &Path,
    command: &str,
    offered: &str,
    help: Option<&str>,
    encoder: Encoder,
) -> Result<()> {
    let Some(help) = help.filter(|help| help.contains("--out")) else {
        return Err(Error::msg(format!(
            "{} has no `{command}` command; encoder: {} needs a newer harlettizer",
            program.display(),
            encoder.code()
        )));
    };
    if !offers(help, offered) {
        return Err(Error::msg(format!(
            "{}: its `{command}` has no {offered}; encoder: {} needs a newer harlettizer",
            program.display(),
            encoder.code()
        )));
    }
    Ok(())
}

/// The harlettizer a run encodes E-AC-3 with joint object coding or DTS:X
/// with, refused with the reason when it cannot: asked before a run starts,
/// as [`require_iamf`] is.
pub fn require_render(config: &Config, encoder: Encoder) -> Result<PathBuf> {
    let program = tools::require(config, Tool::Harlettizer)?;
    render_help(&program, encoder, HELP)?;
    Ok(program)
}

/// Refuse a run whose options have harlettizer compute on a GPU it cannot
/// use ([`crate::gpu`]), every format at once; `encoders` are those the run
/// has a stream to make with. Nothing is asked of anything when none of
/// them wants a GPU.
pub fn require_gpu(config: &Config, manifest: &Manifest, encoders: &[Encoder]) -> Result<()> {
    let wanted: Vec<(Encoder, String)> = encoders
        .iter()
        .map(|encoder| (*encoder, manifest.encoder_options(*encoder)))
        .filter(|(encoder, options)| gpu::asked(*encoder, options).is_some())
        .collect();
    if wanted.is_empty() {
        return Ok(());
    }
    refuse_gpu(&gpu::Gpus::here(config), &wanted)
}

fn refuse_gpu(gpus: &gpu::Gpus, wanted: &[(Encoder, String)]) -> Result<()> {
    let refused: Vec<String> = wanted
        .iter()
        .filter_map(|(encoder, options)| gpus.refusal(*encoder, options))
        .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(Error::msg(refused.join("\n")))
}

/// Encode with harlettizer by rendering the whole scene: E-AC-3 with joint
/// object coding (`encoder: joc`), a raw stream, or DTS-HD Master Audio
/// with the DTS:X extension (`encoder: dtsx`), an `.mka` of one track.
pub fn rendered(
    config: &Config,
    job: &Job,
    revoiced: &Revoiced,
    encoder: Encoder,
    options: &str,
    progress: Progress,
) -> Result<Encoded> {
    let program = tools::require(config, Tool::Harlettizer)?;
    let help = render_help(&program, encoder, HELP)?;
    let split_options = split(options)?;
    let out = stream(job, encoder);
    let log = job
        .master_dir()
        .join(format!("harlettizer_{}_{REVOICED}.log", encoder.code()));
    let audio = if help.contains("--mono-prefix") {
        progress(Event::message(
            "harlettizer reads the waveforms where they are (--mono-prefix): no CAF is written",
        ));
        Audio::Mono(link_waveforms(job, revoiced)?)
    } else {
        Audio::Interleaved(interleave(job, revoiced, progress)?)
    };
    let _ = fs::remove_file(&out);
    let command = render_command(
        &program,
        &revoiced.header,
        encoder,
        &out,
        &audio,
        &split_options,
    );
    let what = match encoder {
        Encoder::Joc => "harlettizer ac3, E-AC-3 with joint object coding",
        _ if dts_is_x(options) => "harlettizer dts, DTS-HD Master Audio with DTS:X",
        _ => "harlettizer dts, DTS-HD Master Audio",
    };
    progress(Event::message(if options.trim().is_empty() {
        what.to_string()
    } else {
        format!("{what}, {}", options.trim())
    }));
    let (said, result) = run_harlettizer(command, &log, progress, None)?;
    if let Ended::Failed(e) | Ended::Cut(e) = result {
        return Err(said.failure(e, &log));
    }
    wrote(&out)?;
    audio.discard(config);
    Ok(Encoded {
        stream: out,
        log,
        summary: render_summary(&said.lines),
        depth: None,
        outside: None,
    })
}

/// `harlettizer ac3 <master> --eac3 --joc --out <ec3> --progress
/// [--mono-prefix <p>] <options>`, or `harlettizer dts <master> --out <mka>
/// --progress [--mono-prefix <p>] <options>`: the user's options last, as
/// they are for `encode`.
fn render_command(
    program: &Path,
    header: &Path,
    encoder: Encoder,
    out: &Path,
    audio: &Audio,
    options: &[String],
) -> Command {
    let (name, flags, _) = render(encoder).unwrap_or(("encode", &[], ""));
    let mut command = crate::run::command(program);
    command.arg(name).arg(header).args(flags);
    command.arg("--out").arg(out).arg("--progress");
    if let Audio::Mono(prefix) = audio {
        command.arg("--mono-prefix").arg(prefix);
    }
    command.args(options);
    command
}

/// Encode with harlettizer, as an overlay of the voices onto the original.
pub fn harlettizer(
    config: &Config,
    job: &Job,
    revoiced: &Revoiced,
    hz_opts: &str,
    progress: Progress,
) -> Result<Encoded> {
    harlettizer_in(config, job, revoiced, hz_opts, progress, None)
}

pub(crate) fn harlettizer_in(
    config: &Config,
    job: &Job,
    revoiced: &Revoiced,
    hz_opts: &str,
    progress: Progress,
    batch: Option<&mut Batch>,
) -> Result<Encoded> {
    let program = tools::require(config, Tool::Harlettizer)?;
    overlay_fits(revoiced.inputs.len() - revoiced.voices)?;
    let options = split(hz_opts)?;
    let out = stream(job, Encoder::Hz);
    let log = job.master_dir().join(format!("harlettizer_{REVOICED}.log"));

    let depth = fold_depth(job, &options, None, progress);

    // The waveforms where they are, when this harlettizer reads them that
    // way; otherwise the CAF its header names.
    let mut batch = batch.filter(|_| {
        options
            .iter()
            .any(|a| a == "--gpu" || a.starts_with("--gpu="))
    });
    let takes = match batch.as_mut() {
        Some(series) => series.takes(&program),
        None => Takes::of(&program),
    };
    let audio = if takes.mono {
        progress(Event::message(
            "harlettizer reads the waveforms where they are (--mono-prefix): no CAF is written",
        ));
        Audio::Mono(link_waveforms(job, revoiced)?)
    } else {
        Audio::Interleaved(interleave(job, revoiced, progress)?)
    };
    let _ = fs::remove_file(&out);
    let passages = passages_list(job, Encoder::Hz.into(), takes.passages, hz_opts);
    let command = overlay_command(
        &program,
        &revoiced.header,
        revoiced.voices,
        &out,
        &audio,
        &measured(depth, None, passages.as_ref()),
        &options,
    );
    progress(Event::message(format!(
        "harlettizer encode, overlay of {} voices",
        revoiced.voices
    )));
    let (said, result) = run_harlettizer(command, &log, progress, batch)?;
    let outside = said.kept(result, &out, &log, passages.as_ref())?;
    // Of a stream it refuses for its overlay, harlettizer says nothing of
    // the presentations the options are strict about.
    if outside.is_some() && has_switch(hz_opts, "--strict-presentations") {
        said.folds_whole(&log)?;
    }
    wrote(&out)?;
    audio.discard(config);
    Ok(Encoded {
        stream: out,
        log,
        summary: overlay_summary(&said.lines),
        depth,
        outside,
    })
}

/// `harlettizer encode <master> --overlay <voices> --progress
/// [--mono-prefix <p>] <measured> <options> --out <thd>`.
fn overlay_command(
    program: &Path,
    header: &Path,
    voices: usize,
    out: &Path,
    audio: &Audio,
    measured: &[String],
    options: &[String],
) -> Command {
    let mut command = crate::run::command(program);
    command.arg("encode").arg(header);
    command.args(["--overlay", &voices.to_string(), "--progress"]);
    if let Audio::Mono(prefix) = audio {
        command.arg("--mono-prefix").arg(prefix);
    }
    command.args(measured).args(options).arg("--out").arg(out);
    command
}

/// The options this program adds to the user's, for what it measured on
/// the original, and where it reads the passages.
fn measured(depth: Option<u32>, bits: Option<u32>, passages: Option<&Listed>) -> Vec<String> {
    let listed = passages.filter(|list| list.ours);
    [
        ("--fold-depth", depth.map(|bits| bits.to_string())),
        ("--bits", bits.map(|bits| bits.to_string())),
        (PASSAGES, listed.map(|list| list.path.display().to_string())),
    ]
    .into_iter()
    .filter_map(|(flag, value)| Some([flag.to_string(), value?]))
    .flatten()
    .collect()
}

/// The command a run encodes `track` with, given these options, as if its
/// master were at `header` and everything it writes in `dir`: what is only
/// measured during the run has a likely value. `takes` is what the program
/// can be passed for this track.
pub(crate) fn command_for(
    program: &Path,
    takes: Takes,
    track: Track,
    options: &[String],
    header: &Path,
    dir: &Path,
) -> Command {
    let encoder = track.encoder;
    let audio = match takes.mono {
        true => Audio::Mono(dir.join("wave")),
        false => Audio::Interleaved(dir.join("wave.caf")),
    };
    let listed = Listed {
        path: dir.join("passages.tsv"),
        ours: true,
    };
    let overlaid = matches!(encoder, Encoder::Hz | Encoder::Iamf);
    let depth = (overlaid && !gives_fold_depth(options)).then_some(24);
    let bits = depth_is_measured(track, options).then_some(24);
    let passages = overlaid && takes.passages && option_value(&join(options), PASSAGES).is_none();
    let measured = measured(depth, bits, passages.then_some(&listed));
    let out = dir.join(stream_name(track));
    match encoder {
        Encoder::Hz => overlay_command(program, header, 1, &out, &audio, &measured, options),
        Encoder::Iamf | Encoder::IamfBed => {
            let options: Vec<String> = measured.iter().chain(options).cloned().collect();
            iamf_command(program, header, encoder, 1, &out, &audio, &options)
        }
        _ => render_command(program, header, encoder, &out, &audio, options),
    }
}

/// Whether the options say what the mixed elements are rounded to.
fn gives_fold_depth(options: &[String]) -> bool {
    options.iter().any(|o| o.starts_with("--fold-depth"))
}

/// Whether `track` is a FLAC whose depth nothing chose.
fn depth_is_measured(track: Track, options: &[String]) -> bool {
    track.codec == Some(IamfCodec::Flac) && !names_codec(&options.join(" "))
}

/// The depth the elements an overlay mixes a voice into are rounded to:
/// the original's, measured, unless the options already say it — they are
/// the user's, and a flag given twice is an error rather than a preference.
/// Never finer than `coded`, the depth of a lossless stream when it is known:
/// harlettizer rounds no finer than it codes, and the record says what it did.
fn fold_depth(
    job: &Job,
    options: &[String],
    coded: Option<u32>,
    progress: Progress,
) -> Option<u32> {
    if gives_fold_depth(options) {
        return None;
    }
    let (bits, why) = depth::of_original(&job.extract_dir());
    if let Some(coded) = coded.filter(|coded| *coded < bits) {
        progress(Event::message(format!(
            "mixed elements are rounded to the {coded} bits the stream is coded at"
        )));
        return Some(coded);
    }
    progress(Event::message(match why {
        None => {
            format!("the original is mastered at {bits} bits; mixed elements are rounded to it")
        }
        Some(why) => format!("{why}: mixed elements are rounded to {bits} bits"),
    }));
    Some(bits)
}

/// The depth a FLAC stream is coded at when nothing chose it: from the
/// original's, as measured on its waveforms. `None` when the track's codec
/// is not FLAC, when a depth was chosen or the free options say what to code
/// with (it is among `options` then), or when the original cannot tell —
/// harlettizer then codes 24.
fn flac_depth(job: &Job, track: Track, options: &[String], progress: Progress) -> Option<u32> {
    if !depth_is_measured(track, options) {
        return None;
    }
    match depth::measured(&job.extract_dir()) {
        Ok(original) => {
            let bits = iamf_bits_for(original);
            progress(Event::message(format!(
                "FLAC at {bits} bits: the original is mastered at {original}"
            )));
            Some(bits)
        }
        Err(why) => {
            progress(Event::message(format!(
                "{why}: FLAC at harlettizer's 24 bits"
            )));
            None
        }
    }
}

/// Encode with harlettizer as IAMF objects, into an `.mka` of one track:
/// the voices panned onto the master's objects (`encoder: iamf`) or put on
/// the bed (`encoder: iamf-bed`). No TrueHD anywhere, and no bound of
/// sixteen. The overlay rounds what it mixes to the original's depth, as the
/// TrueHD one does, so that the two carry the same scene.
pub fn iamf(
    config: &Config,
    job: &Job,
    revoiced: &Revoiced,
    track: Track,
    iamf_opts: &str,
    progress: Progress,
) -> Result<Encoded> {
    let encoder = track.encoder;
    let program = tools::require(config, Tool::Harlettizer)?;
    let help = iamf_help(&program, HELP)?;
    iamf_mode(&program, &help, encoder)?;
    let options = split(iamf_opts)?;
    let taken = job.manifest.iamf_opts_of(track);
    if taken != job.manifest.iamf_opts {
        progress(Event::message(format!(
            "of iamf_opts, {} takes `{taken}`: the rest is the other codec's",
            track.describe()
        )));
    }
    let out = stream(job, track);
    let log = job
        .master_dir()
        .join(format!("harlettizer_{}_{REVOICED}.log", track.code()));
    let flac_bits = flac_depth(job, track, &options, progress);
    let depth = match encoder {
        Encoder::Iamf => {
            let coded = flac_bits.or(Coded::of(iamf_opts).bits);
            fold_depth(job, &options, coded, progress)
        }
        _ => None,
    };
    let passages = match encoder {
        Encoder::Iamf => passages_list(job, track, help.contains(PASSAGES), iamf_opts),
        _ => None,
    };
    let options: Vec<String> = measured(depth, flac_bits, passages.as_ref())
        .into_iter()
        .chain(options)
        .collect();
    let audio = if help.contains("--mono-prefix") {
        progress(Event::message(
            "harlettizer reads the waveforms where they are (--mono-prefix): no CAF is written",
        ));
        Audio::Mono(link_waveforms(job, revoiced)?)
    } else {
        Audio::Interleaved(interleave(job, revoiced, progress)?)
    };
    let _ = fs::remove_file(&out);
    let command = iamf_command(
        &program,
        &revoiced.header,
        encoder,
        revoiced.voices,
        &out,
        &audio,
        &options,
    );
    let what = match encoder {
        Encoder::IamfBed => format!("{} voices on the bed", revoiced.voices),
        _ => format!("overlay of {} voices", revoiced.voices),
    };
    progress(Event::message(if iamf_opts.trim().is_empty() {
        format!("harlettizer iamf, {what}")
    } else {
        format!("harlettizer iamf, {what}, {}", iamf_opts.trim())
    }));
    let (said, result) = run_harlettizer(command, &log, progress, None)?;
    // The overlay's guards are the TrueHD overlay's, and say so the same way.
    let outside = said.kept(result, &out, &log, passages.as_ref())?;
    wrote(&out)?;
    audio.discard(config);
    let summary = match encoder {
        Encoder::Iamf => [overlay_summary(&said.lines), iamf_summary(&said.lines)]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join("; "),
        _ => iamf_summary(&said.lines),
    };
    Ok(Encoded {
        stream: out,
        log,
        summary,
        depth,
        outside,
    })
}

/// `harlettizer iamf <master> --objects --overlay|--voices-to-bed <voices>
/// --out <mka> --progress [--mono-prefix <p>] <options>`: the options last
/// — the depth this program measured, then the user's, as they are for
/// `encode`. `--objects` is left to them when they already give it — a
/// flag given twice is an error, not a preference.
fn iamf_command(
    program: &Path,
    header: &Path,
    encoder: Encoder,
    voices: usize,
    out: &Path,
    audio: &Audio,
    options: &[String],
) -> Command {
    let mut command = crate::run::command(program);
    command.arg("iamf").arg(header);
    if !options.iter().any(|o| o == "--objects") {
        command.arg("--objects");
    }
    if let Some(flag) = voices_flag(encoder) {
        command.args([flag, &voices.to_string()]);
    }
    command.arg("--out").arg(out).arg("--progress");
    if let Audio::Mono(prefix) = audio {
        command.arg("--mono-prefix").arg(prefix);
    }
    command.args(options);
    command
}

/// What `harlettizer iamf --help` says, or why this harlettizer cannot
/// encode IAMF into an `.mka`: it has no `iamf` at all, or one that writes
/// only a standalone `.iamf`. Asked of the binary, as [`Takes::of`] asks.
pub(crate) fn iamf_help(program: &Path, within: Duration) -> Result<String> {
    let help = help(program, "iamf", within)?.unwrap_or_default();
    if !help.contains("--out") {
        return Err(Error::msg(format!(
            "{} has no `iamf` command; encoder: iamf needs a harlettizer that writes IAMF into \
             Matroska (.mka)",
            program.display()
        )));
    }
    if !into_matroska(&help) {
        return Err(Error::msg(format!(
            "{} writes IAMF only as a standalone .iamf stream; encoder: iamf needs a newer \
             harlettizer, one that writes it into Matroska (.mka)",
            program.display()
        )));
    }
    Ok(help)
}

/// Whether an `iamf --help` offers Matroska output.
fn into_matroska(help: &str) -> bool {
    help.contains(".mka") || help.to_ascii_lowercase().contains("matroska")
}

/// Whether an `iamf --help` offers what `encoder` asks of it, and if not
/// the reason: `--overlay` for `iamf`, `--voices-to-bed` for `iamf-bed`.
pub(crate) fn iamf_mode(program: &Path, help: &str, encoder: Encoder) -> Result<()> {
    let Some(flag) = voices_flag(encoder) else {
        return Ok(());
    };
    if offers(help, flag) {
        return Ok(());
    }
    Err(Error::msg(format!(
        "{}: its `iamf` has no {flag}; encoder: {} needs a harlettizer that {}",
        program.display(),
        encoder.code(),
        match encoder {
            Encoder::IamfBed => "puts the voices on the bed of an IAMF stream",
            _ => "overlays the voices onto the master's objects in an IAMF stream",
        }
    )))
}

/// Whether a `--help` names `flag` as an option of its own, not as the head
/// of a longer one (`--overlay` is not `--overlay-cost`).
fn offers(help: &str, flag: &str) -> bool {
    help.match_indices(flag).any(|(at, _)| {
        !help[at + flag.len()..]
            .chars()
            .next()
            .is_some_and(|c| c == '-' || c.is_ascii_alphanumeric())
    })
}

/// The harlettizer an IAMF run encodes with, refused with the reason when
/// it cannot: asked before a run starts as well as by the encode, so hours
/// of separation are not spent to learn it at the end.
pub fn require_iamf(config: &Config, encoder: Encoder) -> Result<PathBuf> {
    let program = tools::require(config, Tool::Harlettizer)?;
    let help = iamf_help(&program, HELP)?;
    iamf_mode(&program, &help, encoder)?;
    Ok(program)
}

/// The Dee a run encodes with, and the Wine that runs it when it is a
/// Windows program on another system.
fn require_dee(config: &Config) -> Result<(PathBuf, Option<PathBuf>)> {
    let program =
        tools::require(config, Tool::Dee).map_err(|why| needed(Encoder::Dee, Tool::Dee, why))?;
    let wine = if tools::needs_wine(&program) {
        let wine = tools::require(config, Tool::Wine)
            .map_err(|why| needed(Encoder::Dee, Tool::Wine, why))?;
        Some(wine)
    } else {
        None
    };
    Ok((program, wine))
}

/// Refuse a directory Dee cannot work in: it opens no path with a character
/// outside ASCII. The job's own name is made plain; the work directory
/// above it is the user's.
fn dee_opens(dir: &Path) -> Result<()> {
    if dir.to_string_lossy().is_ascii() {
        return Ok(());
    }
    Err(Error::msg(format!(
        "{}: Dee cannot open a path with an accent in it; move work_dir somewhere plain",
        dir.display()
    )))
}

/// Refuse a run that has a stream of `encoder`'s to make in `job` when what
/// makes it is missing, cannot run or cannot work where the job is, saying
/// what to set and where: asked before the run starts, so hours of
/// separation are not spent to learn it at the end.
pub fn require(config: &Config, job: &Job, encoder: Encoder) -> Result<()> {
    let starts =
        |path: &Path, tool| tools::starts(path, tool).map_err(|why| needed(encoder, tool, why));
    match encoder {
        Encoder::Hz => {
            let tool = Tool::Harlettizer;
            let program = tools::require(config, tool).map_err(|why| needed(encoder, tool, why))?;
            starts(&program, tool)?;
            overlays(&program).map_err(|why| needed(encoder, tool, why))
        }
        Encoder::Iamf | Encoder::IamfBed => require_iamf(config, encoder)
            .map(|_| ())
            .map_err(|why| needed(encoder, Tool::Harlettizer, why)),
        Encoder::Joc | Encoder::Dtsx => require_render(config, encoder)
            .map(|_| ())
            .map_err(|why| needed(encoder, Tool::Harlettizer, why)),
        Encoder::Dee => {
            let (program, wine) = require_dee(config)?;
            dee_opens(&job.master_dir())?;
            starts(&program, Tool::Dee)?;
            wine.map_or(Ok(()), |wine| starts(&wine, Tool::Wine))
        }
    }
}

/// Whether the harlettizer found has the `encode` a TrueHD run asks of it,
/// with the overlay of the voices, and if not the reason. Starting is not
/// enough: a program that starts and then fails — another program under
/// that name, one that lacks a library — or a harlettizer from before the
/// overlay would be found out at the encode, as the other formats' commands
/// are not.
fn overlays(program: &Path) -> Result<()> {
    let lacks = match help(program, "encode", HELP)? {
        None => "it has no `encode` command",
        Some(help) if !offers(&help, "--overlay") => "its `encode` has no --overlay",
        Some(_) => return Ok(()),
    };
    Err(Error::msg(format!(
        "`{}`: {} — {lacks}; encoder: hz needs a harlettizer that overlays the voices",
        Tool::Harlettizer.name(),
        program.display()
    )))
}

/// `why` a tool is no use, with which encoder of the run needs it and where
/// its path is set.
fn needed(encoder: Encoder, tool: Tool, why: Error) -> Error {
    let (code, name) = (encoder.code(), tool.name());
    Error::msg(format!(
        "{why}. This run has a stream to make with encoder: {code}, which needs {name}: set its \
         path on the window's Setup tab, or as `tools: {{ {name}: … }}` in the configuration file"
    ))
}

/// Everything harlettizer said, sorted the way a failure is reported.
struct Said {
    /// Every line that was not a progress report, for the log.
    lines: Vec<String>,
    /// Its `error:` lines.
    errors: Vec<String>,
    /// Its last line on stderr that was neither an error nor a note.
    last_complaint: Option<String>,
    /// The line it ends a failure with, `harlettizer: <file>: <why>`.
    conclusion: Option<String>,
}

/// How harlettizer ended.
#[derive(Debug)]
enum Ended {
    Well,
    /// By its own account: it ran to its end, and says why it failed.
    Failed(Error),
    /// Any other way: killed, crashed, not started, gone without an answer.
    /// What it had said until then is no account of the stream.
    Cut(Error),
}

/// Run harlettizer for one job, in a process of its own.
fn alone(command: Command, line: impl FnMut(Stream, &str)) -> Ended {
    let program = command.get_program().to_string_lossy().into_owned();
    let (status, tail) = match run::lines_status(command, line) {
        Ok(ran) => ran,
        Err(e) => return Ended::Cut(e),
    };
    let failure = Error::Command {
        program,
        status: status.to_string(),
        detail: tail.join("\n"),
    };
    match status.code() {
        Some(0) => Ended::Well,
        // What it returns with its own `harlettizer: <why>`; a panic, a
        // crash or options it cannot read are other codes.
        Some(1) => Ended::Failed(failure),
        _ => Ended::Cut(failure),
    }
}

impl Said {
    /// The overlay's refusals among its errors, `error: overlay: …`.
    fn refusals(&self) -> Vec<&String> {
        self.errors
            .iter()
            .filter(|e| e.starts_with("error: overlay:"))
            .collect()
    }

    /// The error a failed run ends with: harlettizer's own words, those of
    /// a refused overlay last, which alone would not have failed it.
    fn failure(&self, e: Error, log: &Path) -> Error {
        let other = self
            .errors
            .iter()
            .find(|e| !e.starts_with("error: overlay:"));
        match other.or(self.last_complaint.as_ref()) {
            Some(why) => Error::msg(format!("harlettizer failed: {why} (see {})", log.display())),
            None => e,
        }
    }

    /// Whether the overlay's refusals are all that harlettizer has against
    /// the stream: it concludes with them, and with nothing after — it adds
    /// there that the list of the passages could not be written.
    fn only_refused(&self) -> bool {
        self.errors.iter().all(|e| e.starts_with("error: overlay:"))
            && self.conclusion.as_ref().is_some_and(|why| {
                why.contains("the overlay is outside ") && why.ends_with("see docs/encode.md")
            })
    }

    /// How a run of an overlay ended: `None` when it ended well, and what is
    /// wrong with its stream when harlettizer refused it — which it does
    /// once the stream is written and whole, so it is kept. Any other
    /// failure is one, with a refusal or without.
    fn kept(
        &self,
        ended: Ended,
        out: &Path,
        log: &Path,
        passages: Option<&Listed>,
    ) -> Result<Option<Outside>> {
        let refusals = self.refusals();
        let e = match ended {
            Ended::Well => return Ok(None),
            // The refusals are not why it stopped, and it had no time to
            // say what is.
            Ended::Cut(e) if !refusals.is_empty() => {
                return Err(Error::msg(format!("{e} (see {})", log.display())));
            }
            Ended::Cut(e) => return Err(self.failure(e, log)),
            Ended::Failed(e) => e,
        };
        let whole = fs::metadata(out).is_ok_and(|m| m.len() > 0);
        if refusals.is_empty() || !self.only_refused() || !whole {
            return Err(self.failure(e, log));
        }
        // The options can name a pipe or a device, and reading one could
        // wait for ever: those have no list to read again.
        let list = passages
            .filter(|list| list.path.is_file())
            .and_then(|list| fs::read_to_string(&list.path).ok());
        Ok(Some(Outside::new(&refusals, list.as_deref())))
    }

    /// An error unless the summary says that every interval carries the
    /// folds `--presentations` asks for, or that there are none to carry.
    fn folds_whole(&self, log: &Path) -> Result<()> {
        let told = self
            .lines
            .iter()
            .find_map(|line| line.trim_start().strip_prefix("presentations "));
        if told.is_some_and(|it| it.starts_with("the folds themselves") || it.starts_with("none")) {
            return Ok(());
        }
        Err(Error::msg(format!(
            "harlettizer failed: `--strict-presentations`: {} (see {})",
            told.unwrap_or("it does not say what the presentations carry"),
            log.display()
        )))
    }
}

/// Run harlettizer with `--progress`, report how far it got, and write the
/// command and everything it said to `log`: what it said, and how it ended.
fn run_harlettizer(
    command: Command,
    log: &Path,
    progress: Progress,
    batch: Option<&mut Batch>,
) -> Result<(Said, Ended)> {
    let line = describe(&command);
    let mut lines = Vec::new();
    let mut errors = Vec::new();
    let mut last_complaint = None;
    let mut conclusion = None;
    let on_line = |stream, text: &str| {
        if let Some(percent) = percentage(text, "progress") {
            progress(Event::ratio("encoding", percent));
            return;
        }
        if stream == Stream::Stderr {
            if text.starts_with("error:") {
                errors.push(text.to_string());
            } else if !text.starts_with("note:") && !text.trim().is_empty() {
                // A failure that is not a refusal says so on its own line,
                // `harlettizer: <file>: <why>`; the notes before it are not
                // the reason.
                last_complaint = Some(text.to_string());
                if text.starts_with("harlettizer: ") {
                    conclusion = last_complaint.clone();
                }
            }
        }
        if !text.trim().is_empty() {
            lines.push(text.to_string());
        }
    };
    let result = match batch {
        Some(batch) => batch.lines(command, on_line),
        None => alone(command, on_line),
    };
    write_log(log, &line, &lines)?;
    let said = Said {
        lines,
        errors,
        last_complaint,
        conclusion,
    };
    Ok((said, result))
}

/// A run that ended well wrote its file, or says it did not.
fn wrote(out: &Path) -> Result<()> {
    if out.is_file() {
        return Ok(());
    }
    Err(Error::msg(format!(
        "harlettizer ended well but wrote no {}",
        out.display()
    )))
}

/// Encode with Dee: the whole scene re-clustered into `clusters` elements
/// — twelve, fourteen or sixteen, the nearest at or above the count given:
/// the one chosen, or what the original carried.
pub fn dee(
    config: &Config,
    job: &Job,
    revoiced: &Revoiced,
    clusters: usize,
    progress: Progress,
) -> Result<Encoded> {
    let (program, wine) = require_dee(config)?;
    let dir = job.master_dir();
    dee_opens(&dir)?;
    let clusters = dee_clusters(clusters);
    let out = stream(job, Encoder::Dee);
    let log = dir.join(format!("dee_{REVOICED}.log"));
    let xml = dir.join(format!("dee_{REVOICED}.xml"));
    let temporary = dir.join("_dee_tmp");
    fs::create_dir_all(&temporary).map_err(|e| Error::io(&temporary, e))?;
    let audio = interleave(job, revoiced, progress)?;
    let _ = fs::remove_file(&out);
    fs::write(
        &xml,
        job_xml(
            &file_name(&revoiced.header),
            &dir,
            &file_name(&out),
            &dir,
            &temporary,
            clusters as usize,
        ),
    )
    .map_err(|e| Error::io(&xml, e))?;

    let mut command = if let Some(wine) = wine {
        let mut c = crate::run::command(wine);
        c.arg(&program);
        c
    } else {
        crate::run::command(&program)
    };
    command
        .arg("--xml")
        .arg(&xml)
        .arg("--progress")
        .arg("--log-file")
        .arg(&log)
        .arg("--stdout");
    progress(Event::message(format!("Dee, {clusters} spatial clusters")));

    let mut violation = false;
    let finished = run::lines_until(command, |_, text| {
        if text.to_ascii_lowercase().contains("access violation") {
            violation = true;
            return false;
        }
        if let Some(percent) = percentage(text, "Overall progress:") {
            progress(Event::ratio("encoding", percent));
        }
        true
    });
    let _ = fs::remove_dir_all(&temporary);
    if violation {
        return Err(Error::msg(format!(
            "Dee hit an access violation and was stopped — under Wine it hangs after one instead \
             of exiting. It is most often memory pressure: close what can be closed and run again. \
             Its log: {}",
            log.display()
        )));
    }
    finished?;
    if !out.is_file() {
        return Err(Error::msg(format!(
            "Dee ended well but wrote no {}; its log: {}",
            out.display(),
            log.display()
        )));
    }
    discard(config, &audio);
    Ok(Encoded {
        stream: out,
        log,
        summary: format!("Dee, {clusters} spatial clusters"),
        depth: None,
        outside: None,
    })
}

/// The master set's interleaved CAF, built from its waveforms unless one of
/// the right size is already there.
fn interleave(job: &Job, revoiced: &Revoiced, progress: Progress) -> Result<PathBuf> {
    let audio = job.master_dir().join(format!("{REVOICED}.atmos.audio"));
    // 8 file header + 44 desc + 12 data header + 4 edit count.
    let expected = 68 + revoiced.frames * revoiced.inputs.len() as u64 * 3;
    if fs::metadata(&audio).is_ok_and(|m| m.len() == expected) {
        return Ok(audio);
    }
    progress(Event::message(format!(
        "interleaving {} waveforms into {}",
        revoiced.inputs.len(),
        audio.display()
    )));
    let temporary = audio.with_extension("audio.part");
    caf::interleave(
        &revoiced.inputs,
        &temporary,
        revoiced.frames,
        48000.0,
        progress,
    )?;
    fs::rename(&temporary, &audio).map_err(|e| Error::io(&audio, e))?;
    Ok(audio)
}

/// Drop the interleaved CAF an earlier encode left: the master set is about
/// to be made again, and [`interleave`] takes a CAF of the right size for
/// the one it would write — which another gain on the voices does not
/// change. One that cannot be deleted — open in another program on Windows
/// — is an error for the same reason: left there, it would be encoded as
/// the new master.
pub(crate) fn forget_interleaved(job: &Job) -> Result<()> {
    let audio = job.master_dir().join(format!("{REVOICED}.atmos.audio"));
    for file in [audio.with_extension("audio.part"), audio] {
        match fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(Error::io(&file, e)),
            _ => {}
        }
    }
    Ok(())
}

/// The CAF goes once the stream is written, unless the job is to be kept
/// whole: it is the largest file of the job and the cheapest to rebuild.
fn discard(config: &Config, audio: &Path) {
    if !config.keep_work {
        let _ = fs::remove_file(audio);
    }
}

/// How the encoder is handed the master's audio.
enum Audio {
    /// The CAF the header names.
    Interleaved(PathBuf),
    /// `<prefix>_<n>.wav`, one per waveform, linked to where they already
    /// are.
    Mono(PathBuf),
}

impl Audio {
    fn discard(&self, config: &Config) {
        match self {
            Audio::Interleaved(path) => discard(config, path),
            Audio::Mono(prefix) => {
                if !config.keep_work {
                    let _ = unlink_waveforms(prefix);
                }
            }
        }
    }
}

/// What this harlettizer's command can be passed. Asked of the binary
/// rather than inferred from a version: it is what the binary says it takes
/// that decides.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Takes {
    /// A master's waveforms from their own files.
    mono: bool,
    /// Where to list the passages past a bound.
    passages: bool,
}

impl Takes {
    fn of(program: &Path) -> Self {
        Self::asked(program, Encoder::Hz, HELP).unwrap_or_default()
    }

    /// For the command that writes `encoder`'s tracks.
    pub(crate) fn asked(program: &Path, encoder: Encoder, within: Duration) -> Result<Self> {
        let help = match encoder {
            Encoder::Hz => help(program, "encode", within)?.unwrap_or_default(),
            Encoder::Iamf | Encoder::IamfBed => iamf_help(program, within)?,
            _ => render_help(program, encoder, within)?,
        };
        Ok(Self {
            mono: help.contains("--mono-prefix"),
            passages: help.contains(PASSAGES),
        })
    }
}

/// The option that has harlettizer list every passage past a bound.
const PASSAGES: &str = "--overlay-passages";

/// Where harlettizer lists the passages of a stream.
#[derive(Debug, PartialEq)]
struct Listed {
    path: PathBuf,
    /// Whether the run has to ask for it: the free options do not.
    ours: bool,
}

/// Where harlettizer lists the passages of `track`: where the free options
/// say, or beside its log; `None` when it cannot.
fn passages_list(job: &Job, track: Track, takes: bool, free: &str) -> Option<Listed> {
    let path = job
        .master_dir()
        .join(format!("passages_{}_{REVOICED}.tsv", track.code()));
    let _ = fs::remove_file(&path);
    if let Some(theirs) = option_value(free, PASSAGES) {
        return Some(Listed {
            path: theirs.into(),
            ours: false,
        });
    }
    takes.then_some(Listed { path, ours: true })
}

/// Link the master's waveforms, in its order, under one prefix — the names
/// `--mono-prefix` reads. A hard link where the filesystem allows it (it
/// always does inside one job), a copy where it does not. A hard link shares
/// its file, which is safe because no step here rewrites a waveform in
/// place: each writes a new file and renames it over the old, and a link
/// keeps what it was made to.
fn link_waveforms(job: &Job, revoiced: &Revoiced) -> Result<PathBuf> {
    let prefix = job.master_dir().join("wave");
    unlink_waveforms(&prefix)?;
    for (n, input) in revoiced.inputs.iter().enumerate() {
        let link = waveform(&prefix, n);
        if fs::hard_link(input, &link).is_err() {
            fs::copy(input, &link).map_err(|e| Error::io(&link, e))?;
        }
    }
    Ok(prefix)
}

fn unlink_waveforms(prefix: &Path) -> Result<()> {
    let mut n = 0;
    loop {
        let path = waveform(prefix, n);
        if !path.exists() {
            return Ok(());
        }
        fs::remove_file(&path).map_err(|e| Error::io(&path, e))?;
        n += 1;
    }
}

/// `<prefix>_<n>.wav`, the convention `harletty decode --mono-prefix` writes
/// and `harlettizer encode --mono-prefix` reads.
fn waveform(prefix: &Path, n: usize) -> PathBuf {
    let mut name = prefix.as_os_str().to_owned();
    name.push(format!("_{n}.wav"));
    PathBuf::from(name)
}

/// `progress 42%` from harlettizer, `Overall progress: 42.9.` from Dee.
fn percentage(line: &str, label: &str) -> Option<f64> {
    let rest = line.trim().strip_prefix(label)?.trim_start();
    let number: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == ',')
        .collect();
    let number = number.trim_end_matches(['.', ',']).replace(',', ".");
    let value: f64 = number.parse().ok()?;
    Some((value / 100.0).clamp(0.0, 1.0))
}

/// What an overlay says of itself, in one line: how much of the original
/// went through untouched, how far the voices ended up from their places,
/// and any reservation the encoder had. The whole account is in the log.
fn overlay_summary(said: &[String]) -> String {
    let field = |key: &str| field(said, key);
    // The head of a line, up to the first of its separators: the tails are
    // useful and long, and belong in the log.
    let head = |text: String, cuts: &[&str]| {
        let end = cuts
            .iter()
            .filter_map(|cut| text.find(cut))
            .filter(|at| *at > 0)
            .min()
            .unwrap_or(text.len());
        text[..end].trim().to_string()
    };
    let mut parts = Vec::new();
    if let Some(what) = field("overlay") {
        parts.push(what);
    }
    if let Some(untouched) = field("untouched") {
        parts.push(head(untouched, &[" ("]));
    }
    if let Some(drift) = field("drift") {
        parts.push(head(drift, &[","]));
    }
    if let Some(fell_back) = field("fell back") {
        parts.push(format!(
            "put on the bed outright: {}",
            head(fell_back, &[" ("])
        ));
    }
    if let Some(stranded) = field("stranded") {
        parts.push(format!("with nowhere to go: {}", head(stranded, &[" —"])));
    }
    let notes = said
        .iter()
        .filter(|line| line.starts_with("  note "))
        .count();
    if notes > 0 {
        parts.push(format!(
            "{notes} reservation{} of the encoder's, in the log",
            if notes > 1 { "s" } else { "" }
        ));
    }
    parts.join("; ")
}

/// What an IAMF encode says of itself, in one line: what the programme
/// became, how it was coded, how loud it measured, and any warning. The
/// rest is in the log.
fn iamf_summary(said: &[String]) -> String {
    let mut parts = Vec::new();
    parts.extend(field(said, "programme"));
    // `<units> temporal units of <n>, <samples> samples, <coding>[, …]`.
    parts.extend(
        field(said, "encoded").and_then(|encoded| encoded.split(", ").nth(2).map(str::to_string)),
    );
    parts.extend(field(said, "loudness"));
    // The voices on the bed: their element and how far a listener may move
    // it, then their own loudness — the heads of the `dialogue` and
    // `anchored` lines.
    parts.extend(field(said, "dialogue").map(|line| head(&line, ";")));
    parts.extend(field(said, "anchored").map(|line| head(&line, ",")));
    parts.extend(
        said.iter()
            .filter_map(|line| line.strip_prefix("warning: "))
            .map(str::to_string),
    );
    parts.join("; ")
}

/// The depth a lossless IAMF stream was coded at, from its summary, where
/// harlettizer says it: `FLAC 16-bit`.
pub(crate) fn coded_depth(summary: &str) -> Option<u32> {
    summary
        .split("; ")
        .filter_map(|part| part.strip_suffix("-bit")?.rsplit_once(' '))
        .find(|(codec, _)| ["FLAC", "LPCM"].contains(codec))
        .and_then(|(_, bits)| bits.parse().ok())
}

/// What a rendered encode says of itself, in one line: how it was coded —
/// the rate, or the layers — and for joint object coding how many objects
/// carry the scene and what was folded into them; then the loudness, and
/// any warning. The rest is in the log.
fn render_summary(said: &[String]) -> String {
    let mut parts = Vec::new();
    // `<n> syncframes, <samples> samples, <coding>` or
    // `<n> frames, <samples> samples: <coding>`.
    parts.extend(
        field(said, "encoded").map(|encoded| match encoded.split_once(" samples") {
            Some((_, coding)) => coding.trim_start_matches([',', ':', ' ']).to_string(),
            None => encoded,
        }),
    );
    parts.extend(field(said, "objects").map(|line| head(&line, ";")));
    parts.extend(field(said, "loudness"));
    parts.extend(
        said.iter()
            .filter_map(|line| line.strip_prefix("warning: "))
            .map(str::to_string),
    );
    parts.join("; ")
}

/// `line` up to the first `separator`, or all of it.
fn head(line: &str, separator: &str) -> String {
    line.split(separator)
        .next()
        .unwrap_or(line)
        .trim()
        .to_string()
}

/// The value of a line of harlettizer's summary, `  <key>  <value>`.
fn field(said: &[String], key: &str) -> Option<String> {
    said.iter().find_map(|line| {
        line.strip_prefix("  ")
            .and_then(|rest| rest.strip_prefix(key))
            .filter(|rest| rest.starts_with(' '))
            .map(|rest| rest.trim().to_string())
    })
}

fn write_log(log: &Path, command: &str, said: &[String]) -> Result<()> {
    let mut text =
        String::with_capacity(command.len() + said.iter().map(|l| l.len() + 1).sum::<usize>() + 2);
    text.push_str(command);
    text.push_str("\n\n");
    for line in said {
        text.push_str(line);
        text.push('\n');
    }
    fs::write(log, text).map_err(|e| Error::io(log, e))
}

/// The command as a person would type it, for the head of the log: a log
/// that does not say how the stream was made is no use six months later.
fn describe(command: &Command) -> String {
    let quote = |text: &str| {
        if text.is_empty() || text.contains(|c: char| c.is_whitespace() || c == '"' || c == '\'') {
            format!("'{}'", text.replace('\'', "'\\''"))
        } else {
            text.to_string()
        }
    };
    std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|part| quote(&part.to_string_lossy()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether two option strings hand the encoder the same words, however they
/// are spaced and quoted.
pub(crate) fn same_options(a: &str, b: &str) -> bool {
    a == b
        || match (split(a), split(b)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
}

/// Split an option string as a shell would at its simplest: on whitespace,
/// with single or double quotes around anything that holds some.
pub fn split(text: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut started = false;
    for c in text.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => current.push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                started = true;
            }
            None if c.is_whitespace() => {
                if started {
                    out.push(std::mem::take(&mut current));
                    started = false;
                }
            }
            None => {
                current.push(c);
                started = true;
            }
        }
    }
    if quote.is_some() {
        return Err(Error::msg(format!(
            "unbalanced quote in the options `{text}`"
        )));
    }
    if started {
        out.push(current);
    }
    Ok(out)
}

/// Words as an option string [`split`] reads back as the same words. It
/// knows no escape, so a word that holds both quotes is written in pieces,
/// each between the quotes it does not hold.
pub(crate) fn join(words: &[String]) -> String {
    let quote = |word: &String| {
        if !word.is_empty() && !word.contains(|c: char| c.is_whitespace() || c == '"' || c == '\'')
        {
            return word.clone();
        }
        word.split('"')
            .map(|piece| format!("\"{piece}\""))
            .collect::<Vec<_>>()
            .join("'\"'")
    };
    words.iter().map(quote).collect::<Vec<_>>().join(" ")
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The job Dee runs: the official `encode_to_dthd` template of Dee 5.2.1,
/// its defaults kept (film_light DRC, 1770-4 loudness with dialogue
/// intelligence), the spatial clusters set to the original's.
fn job_xml(
    input: &str,
    input_dir: &Path,
    output: &str,
    output_dir: &Path,
    temporary: &Path,
    clusters: usize,
) -> String {
    format!(
        r#"<?xml version="1.0"?>
<job_config>
  <input>
    <audio>
      <atmos_mezz version="1">
        <file_name>{input}</file_name>
        <timecode_frame_rate>not_indicated</timecode_frame_rate>
        <offset>auto</offset>
        <ffoa>auto</ffoa>
        <storage>
          <local>
            <path>{input_dir}</path>
          </local>
        </storage>
      </atmos_mezz>
    </audio>
  </input>
  <filter>
    <audio>
      <encode_to_dthd version="1">
        <loudness_measurement>
          <metering_mode>1770-4</metering_mode>
          <dialogue_intelligence>true</dialogue_intelligence>
          <speech_threshold>15</speech_threshold>
        </loudness_measurement>
        <timecode_frame_rate>not_indicated</timecode_frame_rate>
        <start>first_frame_of_action</start>
        <end>end_of_file</end>
        <time_base>file_position</time_base>
        <prepend_silence_duration>0</prepend_silence_duration>
        <append_silence_duration>0</append_silence_duration>
        <atmos_presentation>
          <drc_profile>film_light</drc_profile>
          <spatial_clusters>{clusters}</spatial_clusters>
          <legacy_authoring_compatibility>true</legacy_authoring_compatibility>
        </atmos_presentation>
        <presentation_8ch>
          <drc_profile>film_light</drc_profile>
          <surround_3db_attenuation>true</surround_3db_attenuation>
        </presentation_8ch>
        <presentation_6ch>
          <drc_profile>film_light</drc_profile>
          <surround_3db_attenuation>true</surround_3db_attenuation>
        </presentation_6ch>
        <presentation_2ch>
          <drc_profile>film_light</drc_profile>
          <drc_default_on>true</drc_default_on>
          <format>stereo</format>
        </presentation_2ch>
        <optimize_data_rate>false</optimize_data_rate>
        <embedded_timecodes>
          <starting_timecode>off</starting_timecode>
          <frame_rate>auto</frame_rate>
        </embedded_timecodes>
        <log_format>txt</log_format>
      </encode_to_dthd>
    </audio>
  </filter>
  <output>
    <mlp version="1">
      <file_name>{output}</file_name>
      <storage>
        <local>
          <path>{output_dir}</path>
        </local>
      </storage>
    </mlp>
  </output>
  <misc>
    <temp_dir>
      <clean_temp>true</clean_temp>
      <path>{temporary}</path>
    </temp_dir>
  </misc>
</job_config>
"#,
        input_dir = input_dir.display(),
        output_dir = output_dir.display(),
        temporary = temporary.display(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The options can have the passages listed into a pipe: what went
    /// through it is gone, and the run does not wait for more.
    #[cfg(unix)]
    #[test]
    fn a_list_written_to_a_pipe_is_not_read_again() {
        use crate::outside::tests::COST;
        let dir = std::env::temp_dir().join(format!("omnifrog-pipe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (out, path) = (dir.join("vf.thd"), dir.join("list"));
        fs::write(&out, b"stream").unwrap();
        assert!(
            crate::run::command("mkfifo")
                .arg(&path)
                .status()
                .unwrap()
                .success()
        );
        let said = Said {
            lines: Vec::new(),
            errors: vec![COST.into()],
            last_complaint: Some(VERDICT.into()),
            conclusion: Some(VERDICT.into()),
        };
        // Beside the test, which fails where the run would wait.
        let (done, ended) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let list = Listed { path, ours: false };
            let failed = Ended::Failed(Error::msg("exit status: 1"));
            let _ = done.send(said.kept(failed, &out, Path::new("log"), Some(&list)));
        });
        let kept = ended.recv_timeout(std::time::Duration::from_secs(10));
        let outside = kept.expect("an answer").unwrap().expect("a warning");
        assert_eq!((outside.refusals.len(), outside.passages.len()), (1, 0));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// How harlettizer concludes on an overlay it refused.
    const VERDICT: &str = "harlettizer: vf.thd: refused: the overlay is outside 1 of its bounds; \
                           the stream was written and left in place so that it can be heard, and \
                           every bound is a flag that turns it off — see docs/encode.md";

    /// The folds are asked about when the overlay's refusal is what
    /// harlettizer ended on: it says no more of them then.
    #[test]
    fn strict_presentations_hold_for_a_refused_overlay() {
        let says = |lines: &[&str]| {
            Said {
                lines: lines.iter().map(|line| line.to_string()).collect(),
                errors: Vec::new(),
                last_complaint: None,
                conclusion: None,
            }
            .folds_whole(Path::new("log"))
        };
        for whole in [
            "  presentations the folds themselves, in every one of 12 restart intervals",
            "  presentations none: the programme is no wider than the widest fold, so the \
             leading elements are its presentations",
        ] {
            says(&["  elements     15", whole]).unwrap();
        }
        let missing = "  presentations the folds in 0 of 12 restart intervals; the other 12 carry \
                       the leading elements — 12 had rows no cascade could write — see HZ_FOLD=1";
        let why = says(&[missing]).unwrap_err().to_string();
        assert!(why.contains("the folds in 0 of 12"), "{why}");
        // Nor is it taken for granted.
        assert!(says(&[]).is_err());
    }

    /// Only an end of its own is harlettizer's word on the stream.
    #[cfg(unix)]
    #[test]
    fn a_harlettizer_that_was_stopped_is_told_from_one_that_failed() {
        let ended = |script: &str| {
            let mut command = crate::run::command("sh");
            command.args(["-c", script]);
            alone(command, |_, _| {})
        };
        assert!(matches!(ended("exit 0"), Ended::Well));
        assert!(matches!(ended("exit 1"), Ended::Failed(_)));
        assert!(matches!(ended("exit 101"), Ended::Cut(_)));
        let Ended::Cut(why) = ended("kill -TERM $$") else {
            panic!("it was stopped")
        };
        assert!(why.to_string().contains("signal: 15"), "{why}");
    }

    #[test]
    fn a_refused_overlay_is_kept_with_what_is_wrong_with_it() {
        use crate::outside::tests::{COST, DRIFT, LIST};
        let dir = std::env::temp_dir().join(format!("omnifrog-refused-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (out, log) = (dir.join("vf.thd"), dir.join("log"));
        let list = Listed {
            path: dir.join("list.tsv"),
            ours: true,
        };
        fs::write(&list.path, LIST).unwrap();
        let concluding = |errors: &[&str], conclusion: &str| Said {
            lines: Vec::new(),
            errors: errors.iter().map(|e| e.to_string()).collect(),
            last_complaint: Some(conclusion.into()),
            conclusion: Some(conclusion.into()),
        };
        let said = |errors: &[&str]| concluding(errors, VERDICT);
        let failed = || Ended::Failed(Error::msg("exit status: 1"));
        // Nothing to keep when no stream was left.
        let refused = said(&[DRIFT, COST]);
        assert!(refused.kept(failed(), &out, &log, Some(&list)).is_err());
        fs::write(&out, b"").unwrap();
        assert!(refused.kept(failed(), &out, &log, Some(&list)).is_err());
        fs::write(&out, b"stream").unwrap();
        let outside = refused.kept(failed(), &out, &log, Some(&list)).unwrap();
        let outside = outside.expect("a warning");
        assert_eq!((outside.refusals.len(), outside.passages.len()), (2, 2));
        // The list is not needed to keep the stream.
        let outside = refused.kept(failed(), &out, &log, None).unwrap();
        assert!(outside.expect("a warning").passages.is_empty());
        // A failure of another kind is one, whatever is on disk, and is the
        // one that is told.
        let why = |said: Said, ended| said.kept(ended, &out, &log, None).unwrap_err().to_string();
        assert!(said(&[]).kept(failed(), &out, &log, None).is_err());
        for errors in [&["error: disk full"][..], &[COST, "error: disk full"]] {
            let why = why(said(errors), failed());
            assert!(why.contains("disk full"), "{why}");
        }
        // So is one harlettizer adds to its verdict, or ends with instead.
        let unwritten = format!(
            "{VERDICT}. Nor could the list of its passages be written: missing/list.tsv: no such \
             file"
        );
        for conclusion in [unwritten.as_str(), "harlettizer: vf.thd: no space left"] {
            let why = why(concluding(&[COST], conclusion), failed());
            assert!(why.contains(conclusion), "{why}");
        }
        // And an encoder that was stopped after its refusal.
        let why = why(said(&[COST]), Ended::Cut(Error::msg("signal: 15")));
        assert!(why.contains("signal: 15"), "{why}");
        assert_eq!(said(&[]).kept(Ended::Well, &out, &log, None).unwrap(), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_overlay_needs_the_original_to_fit_a_stream() {
        assert!(overlay_fits(12).is_ok());
        assert!(overlay_fits(16).is_ok());
        let e = overlay_fits(17).unwrap_err().to_string();
        assert!(
            e.contains("17 elements") && e.contains("--encoder dee"),
            "{e}"
        );
    }

    #[test]
    fn waveforms_are_linked_under_the_names_mono_prefix_reads() {
        let dir = std::env::temp_dir().join(format!("omnifrog-link-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("wave");
        assert_eq!(waveform(&prefix, 3), dir.join("wave_3.wav"));
        for n in 0..3 {
            fs::write(waveform(&prefix, n), b"x").unwrap();
        }
        unlink_waveforms(&prefix).unwrap();
        assert!(!waveform(&prefix, 0).exists());
        assert!(!waveform(&prefix, 2).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn options_split_as_a_shell_would() {
        assert_eq!(
            split("--presentations --overlay-cost 0").unwrap(),
            ["--presentations", "--overlay-cost", "0"]
        );
        assert_eq!(
            split(r#"--config "/a path/c.yaml"  --fast"#).unwrap(),
            ["--config", "/a path/c.yaml", "--fast"]
        );
        assert_eq!(split("  ").unwrap(), Vec::<String>::new());
        assert_eq!(split("''").unwrap(), [""]);
        assert!(split(r#"--config "unfinished"#).is_err());
    }

    #[test]
    fn progress_is_read_off_either_encoder() {
        assert_eq!(percentage("progress 42%", "progress"), Some(0.42));
        assert_eq!(percentage("progress 100%", "progress"), Some(1.0));
        let dee = percentage("Overall progress: 42.9.", "Overall progress:").unwrap();
        assert!((dee - 0.429).abs() < 1e-9);
        assert_eq!(percentage("wrote vf.thd", "progress"), None);
    }

    #[test]
    fn an_overlay_summary_is_the_heads_of_its_lines() {
        let said: Vec<String> = [
            "  overlay      21 elements kept, 5 sources panned onto them",
            "  untouched    96.3 % of the element-blocks copied through, neither mixed nor rounded (934 of 970); 40.0 % of the programme's blocks touched nothing at all",
            "  drift        3.12° mean between where a source asked to be and where its carriers put it, 19.96° at its worst, over 2.00 audible sources a block",
            "  beds         7 of 21 elements are bed channels, all 7 declared by the master",
            "  note         a source reached 19.9° from where it asked to be",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let summary = overlay_summary(&said);
        assert_eq!(
            summary,
            "21 elements kept, 5 sources panned onto them; \
             96.3 % of the element-blocks copied through, neither mixed nor rounded; \
             3.12° mean between where a source asked to be and where its carriers put it; \
             1 reservation of the encoder's, in the log"
        );
    }

    #[test]
    fn the_dee_job_names_what_it_reads_and_writes() {
        let xml = job_xml(
            "vf.atmos",
            Path::new("/job/3.master"),
            "vf.thd",
            Path::new("/job/3.master"),
            Path::new("/job/3.master/_dee_tmp"),
            16,
        );
        assert!(xml.contains("<file_name>vf.atmos</file_name>"));
        assert!(xml.contains("<spatial_clusters>16</spatial_clusters>"));
        assert!(xml.contains("<path>/job/3.master/_dee_tmp</path>"));
        assert!(xml.starts_with("<?xml"));
    }

    #[test]
    fn the_iamf_command_says_the_mode_and_puts_the_users_options_last() {
        let command = |encoder, audio: &Audio, options: &str| {
            describe(&iamf_command(
                Path::new("harlettizer"),
                Path::new("/job/3.master/vf.atmos"),
                encoder,
                5,
                Path::new("/job/3.master/vf.mka"),
                audio,
                &split(options).unwrap(),
            ))
        };
        let mono = Audio::Mono(PathBuf::from("/job/3.master/wave"));
        assert_eq!(
            command(
                Encoder::Iamf,
                &mono,
                "--fold-depth 20 --codec opus --bitrate 48"
            ),
            "harlettizer iamf /job/3.master/vf.atmos --objects --overlay 5 \
             --out /job/3.master/vf.mka --progress --mono-prefix /job/3.master/wave \
             --fold-depth 20 --codec opus --bitrate 48"
        );
        assert_eq!(
            command(Encoder::IamfBed, &mono, ""),
            "harlettizer iamf /job/3.master/vf.atmos --objects --voices-to-bed 5 \
             --out /job/3.master/vf.mka --progress --mono-prefix /job/3.master/wave"
        );
        // No prefix for a harlettizer that reads the CAF, and `--objects`
        // once when the options already give it.
        let caf = Audio::Interleaved(PathBuf::from("/job/3.master/vf.atmos.audio"));
        assert_eq!(
            command(
                Encoder::Iamf,
                &caf,
                "--fold-depth 20 --objects --codec lpcm"
            ),
            "harlettizer iamf /job/3.master/vf.atmos --overlay 5 --out /job/3.master/vf.mka \
             --progress --fold-depth 20 --objects --codec lpcm"
        );
    }

    #[test]
    fn joint_object_coding_and_dtsx_render_the_master_with_their_own_commands() {
        let line = |encoder, audio: &Audio, options: &str| {
            describe(&render_command(
                Path::new("harlettizer"),
                Path::new("/job/3.master/vf.atmos"),
                encoder,
                // Written whole: a path joined here would take the
                // separator of the system the test runs on.
                Path::new(match encoder {
                    Encoder::Joc => "/job/3.master/vf.ec3",
                    _ => "/job/3.master/vf-dts.mka",
                }),
                audio,
                &split(options).unwrap(),
            ))
        };
        let mono = Audio::Mono("/job/3.master/wave".into());
        let caf = Audio::Interleaved("/job/3.master/vf.atmos.audio".into());
        assert_eq!(
            line(Encoder::Joc, &mono, "--bitrate 768"),
            "harlettizer ac3 /job/3.master/vf.atmos --eac3 --joc --out /job/3.master/vf.ec3 \
             --progress --mono-prefix /job/3.master/wave --bitrate 768"
        );
        // No option of ours says the layout: harlettizer's is the DTS:X
        // profile, and the user's own takes its place without a clash.
        assert_eq!(
            line(Encoder::Dtsx, &caf, ""),
            "harlettizer dts /job/3.master/vf.atmos --out /job/3.master/vf-dts.mka --progress"
        );
        assert_eq!(
            line(Encoder::Dtsx, &mono, "--layout 7.1 --bits 16"),
            "harlettizer dts /job/3.master/vf.atmos --out /job/3.master/vf-dts.mka --progress \
             --mono-prefix /job/3.master/wave --layout 7.1 --bits 16"
        );
    }

    /// [`supplied`] names every flag the commands are built with, but for
    /// the ones left to the options.
    #[test]
    fn the_flags_given_by_this_program_are_the_commands_own() {
        let (program, header) = (Path::new("harlettizer"), Path::new("vf.atmos"));
        let (out, audio) = (Path::new("out"), Audio::Mono("wave".into()));
        for encoder in [Encoder::Joc, Encoder::Dtsx, Encoder::Iamf, Encoder::IamfBed] {
            let command = if encoder.is_iamf() {
                iamf_command(program, header, encoder, 2, out, &audio, &[])
            } else {
                render_command(program, header, encoder, out, &audio, &[])
            };
            for arg in command.get_args().map(|arg| arg.to_str().unwrap()) {
                if arg.starts_with("--") && arg != "--objects" {
                    assert!(supplied(encoder).contains(&arg), "{encoder:?} {arg}");
                }
            }
        }
    }

    #[test]
    fn a_master_set_made_again_takes_the_interleaved_audio_with_it() {
        let dir = std::env::temp_dir().join(format!("omnifrog-forget-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let config = Config {
            work_dir: Some(dir.clone()),
            ..Config::default()
        };
        let job = Job::new(&config, crate::job::tests::manifest());
        fs::create_dir_all(job.master_dir()).unwrap();
        let audio = job.master_dir().join("vf.atmos.audio");
        let part = job.master_dir().join("vf.atmos.audio.part");
        let header = job.master_dir().join("vf.atmos");
        for file in [&audio, &part, &header] {
            fs::write(file, b"x").unwrap();
        }
        forget_interleaved(&job).unwrap();
        assert!(!audio.exists() && !part.exists());
        assert!(header.exists());
        // Nothing to forget is no error.
        forget_interleaved(&job).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn interleaved_audio_that_cannot_be_deleted_is_an_error() {
        let dir = std::env::temp_dir().join(format!("omnifrog-stuck-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let config = Config {
            work_dir: Some(dir.clone()),
            ..Config::default()
        };
        let job = Job::new(&config, crate::job::tests::manifest());
        // A directory is what no platform deletes as a file.
        for name in ["vf.atmos.audio", "vf.atmos.audio.part"] {
            let stuck = job.master_dir().join(name);
            fs::create_dir_all(&stuck).unwrap();
            let e = forget_interleaved(&job).unwrap_err().to_string();
            assert!(e.contains(&stuck.display().to_string()), "{e}");
            fs::remove_dir(&stuck).unwrap();
        }
        forget_interleaved(&job).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_dts_layout_of_the_users_is_dts_hd_alone() {
        for x in ["", "--adpcm", "--layout 7.1.4", "--layout=7.1.4 --adpcm"] {
            assert!(dts_is_x(x), "{x}");
        }
        for plain in [
            "--layout 7.1",
            "--layout=5.1 --bits 16",
            "--adpcm --layout 5.1",
        ] {
            assert!(!dts_is_x(plain), "{plain}");
        }
    }

    #[test]
    fn a_harlettizer_from_before_a_format_is_refused_for_it() {
        let program = Path::new("/opt/harlettizer");
        let asked = |encoder: Encoder, help: Option<&str>| {
            let (command, _, offered) = render(encoder).unwrap();
            renders(program, command, offered, help, encoder).map_err(|e| e.to_string())
        };
        // An `ac3` that codes the core alone, and no `dts` at all.
        let ac3 = "  --out <OUT>\n  --layout <LAYOUT>\n  --bitrate <KBPS>\n  --eac3\n";
        let why = asked(Encoder::Joc, Some(ac3)).unwrap_err();
        assert!(why.contains("`ac3` has no --joc"), "{why}");
        assert!(why.contains("encoder: joc"), "{why}");
        let why = asked(Encoder::Dtsx, None).unwrap_err();
        assert!(why.contains("no `dts` command"), "{why}");
        assert!(why.contains("encoder: dtsx"), "{why}");
        // With them, both go.
        let joc = format!("{ac3}  --joc\n          With `--eac3` and 5.1\n");
        assert_eq!(asked(Encoder::Joc, Some(&joc)), Ok(()));
        let dts =
            "  --out <OUT>\n  --layout <LAYOUT>\n          `7.1.4`, the DTS:X standard profile\n";
        assert_eq!(asked(Encoder::Dtsx, Some(dts)), Ok(()));
        // The others are not rendered, and ask nothing here.
        assert!(render(Encoder::Hz).is_none() && render(Encoder::Iamf).is_none());
    }

    #[test]
    fn a_rendered_encode_is_summed_up_in_a_line() {
        let said = |lines: &[&str]| lines.iter().map(|l| l.to_string()).collect::<Vec<_>>();
        let joc = said(&[
            "note: the set's frame rate is not carried: ADM times are absolute",
            "  programme    16 objects, 1 bed channel routed to their speakers, rendered to 7.1",
            "  encoded      926 syncframes, 1420400 samples, E-AC-3 at 768 kb/s",
            "  objects      15 carried by joint object coding, the master's 16 elements folded \
             into them, fitted to the core a decoder plays; every Evolution frame 364 bytes",
            "  loudness     -28.5 LKFS on 5.1, the stream stating a dialnorm of -31",
            "  wrote        /job/3.master/vf.ec3, 2844672 bytes",
        ]);
        assert_eq!(
            render_summary(&joc),
            "E-AC-3 at 768 kb/s; 15 carried by joint object coding, the master's 16 elements \
             folded into them, fitted to the core a decoder plays; -28.5 LKFS on 5.1, the stream \
             stating a dialnorm of -31"
        );
        let dts = said(&[
            "  encoded      2775 frames, 1420400 samples: DTS-HD MA + DTS:X, the 7.1.4 heights \
             folded into a lossless 24-bit 7.1 at −3 dB, a 2012-byte 5.1 core; lossless layer \
             5847 kb/s",
            "warning: the limiter acted in 3 blocks",
        ]);
        assert_eq!(
            render_summary(&dts),
            "DTS-HD MA + DTS:X, the 7.1.4 heights folded into a lossless 24-bit 7.1 at −3 dB, a \
             2012-byte 5.1 core; lossless layer 5847 kb/s; the limiter acted in 3 blocks"
        );
        assert_eq!(render_summary(&[]), "");
    }

    #[test]
    fn an_encoder_is_described_as_its_options_make_it() {
        for x in ["", "--layout 7.1.4", "--layout=7.1.4 --bits 16"] {
            let said = described(Encoder::Dtsx, x);
            assert_eq!(said, Encoder::Dtsx.describe(), "{x}");
            assert!(said.contains("DTS:X 7.1.4"), "{said}");
        }
        for (plain, layout) in [
            ("--layout 7.1", "7.1"),
            ("--layout=5.1", "5.1"),
            ("--bits 16 --layout '5.1'", "5.1"),
        ] {
            assert_eq!(
                described(Encoder::Dtsx, plain),
                format!("DTS-HD Master Audio {layout} by harlettizer")
            );
            // Those options are no other encoder's.
            for other in [Encoder::Hz, Encoder::Joc, Encoder::Iamf] {
                assert_eq!(described(other, plain), other.describe());
            }
        }
    }

    #[test]
    fn joined_words_split_into_the_same_words() {
        let words = [
            "--config=my settings.yaml",
            "",
            "it's",
            r#"a "b" 'c'"#,
            "\"",
            r"a\b",
            "plain",
        ]
        .map(String::from);
        assert_eq!(split(&join(&words)).unwrap(), words);
        assert_eq!(join(&split("--bitrate  768").unwrap()), "--bitrate 768");
    }

    #[test]
    fn every_encoder_has_a_stream_of_its_own() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let job = Job::new(&config, crate::job::tests::manifest());
        let master = job.master_dir();
        assert_eq!(stream(&job, Encoder::Hz), master.join("vf.thd"));
        assert_eq!(stream(&job, Encoder::Dee), master.join("vf-dee.thd"));
        assert_eq!(stream(&job, Encoder::Joc), master.join("vf.ec3"));
        assert_eq!(stream(&job, Encoder::Dtsx), master.join("vf-dts.mka"));
        assert_eq!(stream(&job, Encoder::Iamf), master.join("vf.mka"));
        assert_eq!(stream(&job, Encoder::IamfBed), master.join("vf-bed.mka"));
    }

    #[test]
    fn a_harlettizer_without_the_mode_is_refused_for_it() {
        let both = "  --objects\n  --overlay <VOICES>  ...\n  --overlay-cost <X>\n  \
                    --voices-to-bed <VOICES>  ...\n  --out <OUT>  .mka";
        let program = Path::new("harlettizer");
        assert!(iamf_mode(program, both, Encoder::Iamf).is_ok());
        assert!(iamf_mode(program, both, Encoder::IamfBed).is_ok());
        // `--overlay-cost` alone is not `--overlay`.
        let guards_only = "  --overlay-cost <X>\n  --out <OUT>  .mka";
        let e = iamf_mode(program, guards_only, Encoder::Iamf)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("no --overlay") && e.contains("encoder: iamf"),
            "{e}"
        );
        let e = iamf_mode(program, guards_only, Encoder::IamfBed)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("no --voices-to-bed") && e.contains("encoder: iamf-bed"),
            "{e}"
        );
        // Nothing to ask for the TrueHD encoders.
        assert!(iamf_mode(program, "", Encoder::Hz).is_ok());
        assert!(offers("--overlay\n", "--overlay"));
        assert!(offers("--overlay <N>", "--overlay"));
        assert!(!offers("--overlay-drift", "--overlay"));
    }

    #[test]
    fn only_a_harlettizer_that_writes_matroska_encodes_iamf() {
        assert!(!into_matroska(
            "The output is a standalone `.iamf` stream; `docs/iamf.md` has the FFmpeg line"
        ));
        assert!(into_matroska(
            "--out <OUT>  Write the stream here; a name ending in .mka"
        ));
        assert!(into_matroska("written into Matroska, one track"));
    }

    #[test]
    fn an_iamf_summary_is_the_programme_and_its_loudness() {
        let said: Vec<String> = [
            "  programme    12 bed channels, 11 objects, rendered to 7.1.4 on the room's cube",
            "  encoded      3515 temporal units of 4096, 14395520 samples, FLAC 24-bit, 7 substreams",
            "  loudness     -27.4 LKFS on 7.1.4, -25.9 LKFS on stereo",
            "  headroom     0 samples clipped, the bed peaking at 0.71 of full scale before the codec's integers",
            "  wrote        /job/3.master/vf.mka, 1 bytes, 1 kbit/s",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            iamf_summary(&said),
            "12 bed channels, 11 objects, rendered to 7.1.4 on the room's cube; FLAC 24-bit; \
             -27.4 LKFS on 7.1.4, -25.9 LKFS on stereo"
        );
        assert_eq!(coded_depth(&iamf_summary(&said)), Some(24));
        assert_eq!(coded_depth("5 objects; Opus 64 kbit/s; -27.4 LKFS"), None);
        let mut clipped = said.clone();
        clipped.push("warning: the render clipped 3 samples".into());
        assert!(iamf_summary(&clipped).ends_with("; the render clipped 3 samples"));
    }

    #[test]
    fn the_voices_on_the_bed_say_where_they_went_and_how_loud() {
        let said: Vec<String> = [
            "  programme    11 objects, the bed as an LFE element, a 7.1 dialogue element: 13 elements, 20 channels, IAMF v2.0 advanced-2",
            "  encoded      235 temporal units of 4096, 960000 samples, FLAC 24-bit",
            "  dialogue     the last 5 objects rendered into a 7.1 element of their own on the room's cube, the smallest layout that holds where they go; a listener may move it 12 dB either way",
            "  loudness     -18.2 LKFS on 7.1.4, -16.1 LKFS on stereo",
            "  anchored     the dialogue element alone at -36.1 LKFS on 7.1.4, -36.0 LKFS on stereo, stated as the loudness anchored on dialogue",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            iamf_summary(&said),
            "11 objects, the bed as an LFE element, a 7.1 dialogue element: 13 elements, 20 channels, \
             IAMF v2.0 advanced-2; FLAC 24-bit; -18.2 LKFS on 7.1.4, -16.1 LKFS on stereo; the last 5 \
             objects rendered into a 7.1 element of their own on the room's cube, the smallest layout \
             that holds where they go; the dialogue element alone at -36.1 LKFS on 7.1.4"
        );
    }

    #[test]
    fn a_logged_command_can_be_pasted_back() {
        let mut c = crate::run::command("harlettizer");
        c.args(["encode", "/a b/vf.atmos", "--overlay", "5"]);
        assert_eq!(
            describe(&c),
            "harlettizer encode '/a b/vf.atmos' --overlay 5"
        );
    }
}
