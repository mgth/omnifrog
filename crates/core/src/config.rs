//! The user's configuration: one YAML file, every key optional.
//!
//! Only what this machine decides lives here — where the work goes, which
//! Python runs the inference, where the tools are, which two models to use.
//! What a *programme* decides (its tracks, its range) is a command-line
//! argument, and what the output must carry is written into the track.
//!
//! Keys this version does not know are kept and written back, so a file
//! edited for a newer version survives an older one.

use crate::tls::Tls;
use crate::{Error, NAME, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Environment variable naming the configuration file, for a second profile
/// or a test run.
pub const ENV_CONFIG: &str = "OMNIFROG_CONFIG";

/// Environment variable naming the data directory (venv, MSST, models,
/// worker, work), for the same reasons.
pub const ENV_DATA: &str = "OMNIFROG_DATA";

/// One model window at a time on each device unless configured otherwise.
pub const DEFAULT_BATCH_SIZE: u32 = 1;

/// The harlettizer options a fresh configuration passes: real 2.0/5.1/7.1
/// folds for a decoder that stops before the objects, as a delivered stream
/// carries and as Dee always writes.
pub const DEFAULT_HZ_OPTS: &str = "--presentations";

/// The options a fresh configuration passes for E-AC-3 with joint object
/// coding: 768 kb/s, the rate such streams are delivered at. harlettizer's
/// own default is the 448 of a plain 5.1, which leaves the core little
/// once the objects' payload has taken its share of each frame.
pub const DEFAULT_JOC_OPTS: &str = "--bitrate 768";

/// Kilobits a second for each channel of an Opus IAMF stream, harlettizer's
/// own default: a 7.1.4 bed at about 720 kbit/s.
pub const DEFAULT_IAMF_BITRATE: u32 = 64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    /// Where the jobs' temporaries go: 30 to 45 GB per film. ASCII only when
    /// Dee encodes, which cannot open a path with an accent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_dir: Option<PathBuf>,
    /// Checkpoints, their configs and their replacement modules.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<PathBuf>,
    /// The Python of the venv that has torch and the MSST dependencies;
    /// `setup` fills it in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub python: Option<PathBuf>,
    /// The MSST checkout (`inference.py` at its root); `setup` fills it in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub msst_dir: Option<PathBuf>,
    pub tools: Tools,
    pub models: Selection,
    /// How the elements are handed to the models, which are stereo: two by
    /// two rather than each one alone on both sides.
    pub pairs: Pairs,
    /// What runs the models.
    pub inference: Inference,
    /// What a run encodes with: one encoder (`encoder: hz`), or several
    /// (`encoder: [hz, iamf]`), each writing a track of its own from the
    /// same re-voiced master set.
    #[serde(rename = "encoder", alias = "encoders")]
    pub encoders: Encoders,
    /// Options passed verbatim to `harlettizer encode`, after the ones this
    /// program sets itself (`--overlay`, `--fold-depth`, `--progress`, `--out`).
    pub hz_opts: String,
    /// How many elements Dee re-clusters the scene into (`encoder: dee`):
    /// 12, 14 or 16. Absent, the nearest at or above what the original has.
    #[serde(
        deserialize_with = "dee_elements",
        skip_serializing_if = "Option::is_none"
    )]
    pub dee_elements: Option<u32>,
    /// Options passed verbatim to `harlettizer ac3 --eac3 --joc` (`encoder:
    /// joc`), after the ones this program sets itself (`--out`,
    /// `--progress`, `--mono-prefix`): `--bitrate`, `--dialnorm`.
    pub joc_opts: String,
    /// Options passed verbatim to `harlettizer dts` (`encoder: dtsx`), after
    /// the ones this program sets itself (`--out`, `--progress`,
    /// `--mono-prefix`). Empty is the DTS:X standard profile, 7.1.4;
    /// `--layout 7.1` or `5.1` is DTS-HD Master Audio without it, and the
    /// track is named for what it is.
    pub dts_opts: String,
    /// Options passed verbatim to `harlettizer iamf` (`encoder: iamf` or
    /// `iamf-bed`), after the ones this program sets itself (`--objects`,
    /// `--overlay` or `--voices-to-bed`, `--out`, `--progress`,
    /// `--mono-prefix`, the codec below). Empty is harlettizer's own
    /// choice for everything else.
    pub iamf_opts: String,
    /// What the IAMF stream is coded with: FLAC, lossless, or Opus, lossy —
    /// or both (`iamf_codec: [flac, opus]`), a track of each from one run.
    #[serde(rename = "iamf_codec", alias = "iamf_codecs")]
    pub iamf_codecs: IamfCodecs,
    /// Opus only: kilobits a second for each channel; a coupled pair takes
    /// twice it and the LFE a quarter.
    pub iamf_bitrate: u32,
    /// FLAC only: 16 or 24 bits a sample; absent, the original's own depth
    /// decides — 16 for a source mastered at 16 or fewer, 24 otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iamf_bits: Option<u32>,
    /// Cancel the duplicates between the original and the dub: the dub's
    /// voices moved onto the original's clock, and the original's music and
    /// effects they still carry taken out (see [`crate::duplicates`]).
    pub cancel_duplicates: bool,
    /// Keep the job directory after a successful run.
    pub keep_work: bool,
    /// Other machines whose GPU separates beside this one's, over SSH; see
    /// [`crate::remote`].
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remotes: Vec<Remote>,
    /// What the downloads offer in TLS; see [`crate::tls`]. Left out of the
    /// file while it is the built-in choice.
    #[serde(skip_serializing_if = "Tls::is_default")]
    pub tls: Tls,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_yaml_ng::Value>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            work_dir: None,
            models_dir: None,
            python: None,
            msst_dir: None,
            tools: Tools::default(),
            models: Selection::default(),
            pairs: Pairs::default(),
            inference: Inference::default(),
            encoders: Encoders::default(),
            hz_opts: DEFAULT_HZ_OPTS.to_string(),
            dee_elements: None,
            joc_opts: DEFAULT_JOC_OPTS.to_string(),
            dts_opts: String::new(),
            iamf_opts: String::new(),
            iamf_codecs: IamfCodecs::default(),
            iamf_bitrate: DEFAULT_IAMF_BITRATE,
            iamf_bits: None,
            cancel_duplicates: true,
            keep_work: false,
            remotes: Vec::new(),
            tls: Tls::default(),
            extra: BTreeMap::new(),
        }
    }
}

/// Another machine that takes separation passes, over SSH: omnifrog
/// installed and set up there, and a key that lets `ssh` in without asking.
///
/// In the file, a bare host is enough (`remotes: [user@gpu-box]`);
/// the full form names the other settings:
///
/// ```yaml
/// remotes:
///   - host: user@gpu-box
///     command: OMNIFROG_DATA=/srv/omnifrog /opt/omnifrog/omnifrog
///     idle_below_gib: 1.0
/// ```
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(from = "RemoteEntry")]
pub struct Remote {
    /// What `ssh` is given: `user@host`, or a `Host` of `~/.ssh/config`.
    pub host: String,
    /// The omnifrog there, as that machine's shell is given it: a path, or
    /// a command line with its environment in front.
    pub command: String,
    /// Its worker starts only while the other programs there hold less than
    /// this much of its GPU's memory, in GiB, and then keeps the GPU for the
    /// rest of the step. 0 = taken whatever is on it.
    pub idle_below_gib: f64,
    /// Independent of the batch size of the machine sending the work.
    /// A zero explicitly delegates to the catalogue or model.
    pub batch_size: u32,
}

impl Remote {
    pub const DEFAULT_COMMAND: &str = "omnifrog";
    pub const DEFAULT_IDLE_BELOW_GIB: f64 = 1.0;

    pub fn inference(&self, local: Inference) -> Inference {
        Inference {
            batch_size: self.batch_size,
            ..local
        }
    }

    pub fn new(host: impl Into<String>) -> Self {
        Self {
            host: host.into(),
            command: Self::DEFAULT_COMMAND.to_string(),
            idle_below_gib: Self::DEFAULT_IDLE_BELOW_GIB,
            batch_size: DEFAULT_BATCH_SIZE,
        }
    }
}

/// How a remote is written: a bare host, or the full form.
#[derive(Deserialize)]
#[serde(untagged)]
enum RemoteEntry {
    Host(String),
    Full {
        host: String,
        #[serde(default)]
        command: Option<String>,
        #[serde(default)]
        idle_below_gib: Option<f64>,
        #[serde(default)]
        batch_size: Option<u32>,
    },
}

impl From<RemoteEntry> for Remote {
    fn from(entry: RemoteEntry) -> Self {
        match entry {
            RemoteEntry::Host(host) => Remote::new(host),
            RemoteEntry::Full {
                host,
                command,
                idle_below_gib,
                batch_size,
            } => Remote {
                batch_size: batch_size.unwrap_or(DEFAULT_BATCH_SIZE),
                command: command
                    .filter(|c| !c.trim().is_empty())
                    .unwrap_or_else(|| Remote::DEFAULT_COMMAND.to_string()),
                idle_below_gib: idle_below_gib.unwrap_or(Remote::DEFAULT_IDLE_BELOW_GIB),
                host,
            },
        }
    }
}

/// Explicit paths to the external programs; an absent one is looked for
/// beside the executable, then on `PATH`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Tools {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ffmpeg: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ffprobe: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mkvmerge: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub harletty: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub harlettizer: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dee: Option<PathBuf>,
    /// Linux only: the Wine that runs a `dee.exe`; empty = the system's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wine: Option<PathBuf>,
}

/// Which separations hand the models two elements at once.
///
/// Our elements are mono and the models are stereo: alone, an element is
/// written on both sides and the model sees a perfectly centred mix. Two
/// elements side by side is half the passes, and where they carry the same
/// voice — a panner spreads a line over neighbouring objects — the model
/// sees what it was trained on, a voice panned in a stereo mix, and leaves
/// less of it in the music and effects. Measured: a whole film came out in
/// 1 h 38 instead of 4 h 38 with every switch on.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(default)]
pub struct Pairs {
    /// The original's elements two by two: spatial neighbours, starting at
    /// the most central one, which the dialogue is usually around.
    pub original: bool,
    /// The dub's channels left with right (L+R, Lss+Rss, Lrs+Rrs), the
    /// centre alone.
    pub dub: bool,
    /// With `dub`: the centre separated twice, beside L and beside R, and
    /// the two averaged. L and R come out of the same two passes, so it
    /// costs no pass.
    pub centre_twice: bool,
}

impl Pairs {
    /// Every switch on.
    pub const ALL: Pairs = Pairs {
        original: true,
        dub: true,
        centre_twice: true,
    };

    /// What the switches really do: the centre is only separated twice when
    /// the dub's channels are paired at all.
    pub fn effective(self) -> Self {
        Self {
            centre_twice: self.centre_twice && self.dub,
            ..self
        }
    }

    /// Parse the command line's list: `original`, `dub`, `centre`, `all`
    /// or `none`, separated by commas.
    pub fn parse(list: &str) -> std::result::Result<Self, String> {
        let mut pairs = Pairs::default();
        for word in list.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match word {
                "original" | "vo" => pairs.original = true,
                "dub" | "vf" => pairs.dub = true,
                "centre" | "center" => {
                    pairs.dub = true;
                    pairs.centre_twice = true;
                }
                "all" => pairs = Pairs::ALL,
                "none" => pairs = Pairs::default(),
                other => {
                    return Err(format!("{other}: one of original, dub, centre, all, none"));
                }
            }
        }
        Ok(pairs)
    }

    /// What a manifest, a tag and a progress line call it.
    pub fn describe(self) -> String {
        let self_ = self.effective();
        let mut words = Vec::new();
        if self_.original {
            words.push("original");
        }
        if self_.dub {
            words.push(if self_.centre_twice {
                "dub+centre"
            } else {
                "dub"
            });
        }
        if words.is_empty() {
            "none".to_string()
        } else {
            words.join(",")
        }
    }
}

/// pymss's block when the configuration does not say: five minutes, 2.7 GiB
/// reserved by torch for Fullness V3 or Kim FT2 at 25 %, against 2.9 GiB for
/// ten, in the same time and an output 61 dB below the signal of the one at
/// ten (`bench-vram`, 7900 XTX, equal blocks): see the README.
pub const DEFAULT_BLOCK_SECONDS: u32 = 300;

/// What runs the models: MSST's own inference, or pymss on the very same
/// checkpoints and configs.
///
/// pymss keeps a whole element on the device and lets the windows overlap
/// by a chosen share. Measured on five minutes of a film (7900 XTX,
/// warm): HyperACE v2 Voc 25.9 s under MSST, 16.3 s at MSST's step, 10.7 s
/// at 25 %, 8.3 s at 5 %; Big Beta 7 22.0, 12.2, 8.4, 6.5 s. At MSST's step
/// the output is MSST's within 50 dB; at 25 % or 5 % it moves (about
/// -30 dB), yet against a ground truth — clean lines mixed into an
/// element with no speech — voice SI-SDR and M&E SDR stay within 0.04 dB.
/// A whole 1 h 57 element took 277 s, the device at most 72 % full.
///
/// The worker falls back to MSST, and says so, when pymss is not in the
/// venv, cannot load the model (unwa's Large Inst) or the model asks for
/// shifted passes. Like a catalogue overlap, the engine is not part of a
/// separation's signature: stems already made are kept.
///
/// pymss at 25 % is the default: three times MSST's speed for the same
/// score, and Kim FT2 Bleedless, published at MSST's slowest step (eight
/// passes), would otherwise be the longest part of a run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Inference {
    pub engine: Engine,
    /// With pymss: the percentage of a window its neighbour computes again;
    /// 0 = MSST's step (the catalogue's `overlap`, else the config's).
    pub overlap: u32,
    /// With pymss: the seconds of an element handed over at once. pymss
    /// keeps a whole block on the device, so this is what its memory grows
    /// with; outside the fades between blocks the output does not depend on
    /// it, to rounding. It is never taken shorter than four of the model's
    /// windows; an element is cut into blocks of that plus one window (the
    /// fade) and a last one of what is left, by its length alone, so that a
    /// block can be made while the extraction is still writing it.
    pub block_seconds: u32,
    /// Windows computed at once, replacing the model's published
    /// `inference.batch_size`; 0 = the model's. Larger batches use more VRAM.
    pub batch_size: u32,
}

impl Default for Inference {
    fn default() -> Self {
        Self {
            engine: Engine::Pymss,
            overlap: 25,
            block_seconds: DEFAULT_BLOCK_SECONDS,
            batch_size: DEFAULT_BATCH_SIZE,
        }
    }
}

impl Inference {
    /// What ran before there was a choice: MSST.
    pub fn msst() -> Self {
        Self {
            engine: Engine::Msst,
            ..Self::default()
        }
    }

    /// What a manifest, a tag and a progress line call it.
    pub fn describe(self) -> String {
        let mut text = match self.engine {
            Engine::Msst => "msst".to_string(),
            Engine::Pymss if self.overlap == 0 => "pymss, MSST's step".to_string(),
            Engine::Pymss => format!("pymss, {} % overlap", self.overlap.min(90)),
        };
        if self.engine == Engine::Pymss && self.block_seconds != DEFAULT_BLOCK_SECONDS {
            text.push_str(&format!(", blocks of {} s", self.block_seconds));
        }
        if self.batch_size > 0 {
            text.push_str(&format!(", batches of {}", self.batch_size));
        }
        text
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    Msst,
    #[default]
    Pymss,
}

/// The two models a run uses, by catalogue key: Gabox's Fullness V3 for the
/// original, which keeps the most of the music and effects, and Kim FT2
/// Bleedless for the dub, which lets the least of them into the voices.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Selection {
    /// Removes the dialogue from the original's elements.
    pub vo: String,
    /// Extracts the dialogue from the dubbed track's channels.
    pub vf: String,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            vo: "gfu3".to_string(),
            vf: "kf2b".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Encoder {
    /// harlettizer, the open encoder: the original's elements kept as they
    /// are and the dubbed voices panned onto them.
    #[default]
    Hz,
    /// Dee, an encoder the user supplies, which re-clusters the whole scene.
    Dee,
    /// harlettizer's E-AC-3 with joint object coding: the lossy Atmos a
    /// streaming service or a television's own player carries. A 5.1 core
    /// and the scene's elements beside it as objects — fifteen at most, a
    /// master with more folded into them.
    #[serde(alias = "eac3-joc", alias = "ac3-joc")]
    Joc,
    /// harlettizer's DTS-HD Master Audio with the DTS:X extension's standard
    /// profile: the scene rendered to a fixed 7.1.4, lossless, beside a 5.1
    /// core. Channels, not objects.
    #[serde(alias = "dts-x", alias = "dts")]
    Dtsx,
    /// harlettizer's IAMF, in Matroska: the open format browsers and
    /// televisions decode. The master's elements carried as IAMF v2.0
    /// objects, as they are, and the voices panned onto them exactly as the
    /// TrueHD overlay pans them: the same objects, the same projection.
    Iamf,
    /// harlettizer's IAMF, in Matroska, the voices put on the fixed bed
    /// rather than panned onto the objects; the master's other objects stay
    /// independent.
    #[serde(rename = "iamf-bed", alias = "iamf-lit")]
    IamfBed,
}

impl Encoder {
    /// The short code in the output name and the manifest.
    pub fn code(self) -> &'static str {
        match self {
            Self::Hz => "hz",
            Self::Dee => "dee",
            Self::Joc => "joc",
            Self::Dtsx => "dtsx",
            Self::Iamf => "iamf",
            Self::IamfBed => "iamf-bed",
        }
    }

    /// What the encoder writes, as a person names it: what it is in
    /// general, its options left alone. What a run or a configuration writes
    /// with it is [`crate::encode::described`], which knows them.
    pub fn describe(self) -> &'static str {
        match self {
            Self::Hz => "TrueHD Atmos by harlettizer",
            Self::Dee => "TrueHD Atmos by Dee",
            Self::Joc => "E-AC-3 with joint object coding (Atmos) by harlettizer",
            Self::Dtsx => "DTS-HD Master Audio with DTS:X 7.1.4 by harlettizer",
            Self::Iamf => "IAMF by harlettizer, the voices panned onto the objects",
            Self::IamfBed => "IAMF by harlettizer, the voices on the bed",
        }
    }

    /// Whether it writes IAMF, in either mode: harlettizer's `iamf`, handed
    /// `iamf_opts`.
    pub fn is_iamf(self) -> bool {
        matches!(self, Self::Iamf | Self::IamfBed)
    }

    /// The encoder a file or a command names: its code, or a spelling it
    /// used to have — the names the configuration reads.
    pub fn named(name: &str) -> std::result::Result<Self, String> {
        use serde::de::IntoDeserializer;
        let name: serde::de::value::StrDeserializer<serde::de::value::Error> =
            name.into_deserializer();
        Self::deserialize(name).map_err(|e| format!("encoder: {e}"))
    }

    /// Where it stands among the encoders: TrueHD first, then the other
    /// disc and streaming formats, then IAMF.
    fn rank(self) -> u8 {
        match self {
            Self::Hz => 0,
            Self::Dee => 1,
            Self::Joc => 2,
            Self::Dtsx => 3,
            Self::Iamf => 4,
            Self::IamfBed => 5,
        }
    }
}

/// What a run encodes with: one encoder, or several. Each writes a track of
/// its own from the same re-voiced master set, so a film gets its TrueHD
/// Atmos track and its IAMF one out of a single run — the hours of
/// separation done once, where a second run would do them again unless the
/// job was kept.
///
/// Never empty, and no encoder twice. The order is the tracks': the first
/// is the default track of an `.mkv` that carries them all. In a file one
/// encoder is its name, as it always was (`encoder: hz`), and several are a
/// list (`encoder: [hz, iamf]`) or their names in one string (`hz,iamf`,
/// `hz+iamf`), which is also what `--encoder` takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoders(Vec<Encoder>);

impl Default for Encoders {
    fn default() -> Self {
        Self::one(Encoder::default())
    }
}

impl From<Encoder> for Encoders {
    fn from(encoder: Encoder) -> Self {
        Self::one(encoder)
    }
}

impl Encoders {
    /// A run with one encoder.
    pub fn one(encoder: Encoder) -> Self {
        Self(vec![encoder])
    }

    /// The encoders of a run, in the order given; refused when there is
    /// none, or one of them twice.
    pub fn new(list: impl IntoIterator<Item = Encoder>) -> std::result::Result<Self, String> {
        let mut encoders = Vec::new();
        for encoder in list {
            if encoders.contains(&encoder) {
                return Err(format!(
                    "encoder {} is named twice: each one writes one track",
                    encoder.code()
                ));
            }
            encoders.push(encoder);
        }
        if encoders.is_empty() {
            return Err("no encoder is named: a run writes at least one track".to_string());
        }
        Ok(Self(encoders))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Encoder> + '_ {
        self.0.iter().copied()
    }

    pub fn as_slice(&self) -> &[Encoder] {
        &self.0
    }

    /// How many tracks a run writes.
    #[allow(clippy::len_without_is_empty)] // never empty
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The first track's encoder, or the only one.
    pub fn first(&self) -> Encoder {
        self.0[0]
    }

    pub fn contains(&self, encoder: Encoder) -> bool {
        self.0.contains(&encoder)
    }

    /// Whether any of them writes IAMF.
    pub fn any_iamf(&self) -> bool {
        self.0.iter().any(|encoder| encoder.is_iamf())
    }

    /// Add `encoder` or take it out, for a front end's switch; whether
    /// anything changed. The last one stays: a run writes at least one
    /// track. One added takes its place in the encoders' own order —
    /// TrueHD first, IAMF last — which is the order a front end shows them
    /// in. A list written in another order is somebody's choice of the
    /// film's default track, the first: it is left as it is, and the new
    /// one goes last.
    pub fn set(&mut self, encoder: Encoder, on: bool) -> bool {
        match (self.contains(encoder), on) {
            (false, true) => {
                let at = if self.0.is_sorted_by_key(|encoder| encoder.rank()) {
                    self.0
                        .partition_point(|there| there.rank() < encoder.rank())
                } else {
                    self.0.len()
                };
                self.0.insert(at, encoder);
                true
            }
            (true, false) if self.0.len() > 1 => {
                self.0.retain(|kept| *kept != encoder);
                true
            }
            _ => false,
        }
    }

    /// Put `new` where `old` stands, for a front end's choice between two
    /// modes of one format; whether anything changed. Nothing does when
    /// `old` is not named or `new` already is.
    pub fn replace(&mut self, old: Encoder, new: Encoder) -> bool {
        if self.contains(new) {
            return false;
        }
        match self.0.iter_mut().find(|there| **there == old) {
            Some(there) => {
                *there = new;
                true
            }
            None => false,
        }
    }

    /// Their codes, joined as the name of an `.mkv` that carries every
    /// track joins them: `hz+iamf`.
    pub fn codes(&self) -> String {
        self.0
            .iter()
            .map(|encoder| encoder.code())
            .collect::<Vec<_>>()
            .join("+")
    }
}

impl std::str::FromStr for Encoders {
    type Err = String;

    /// `hz`, or several apart by a comma or a plus: `hz,iamf`, `hz+iamf-bed`.
    fn from_str(names: &str) -> std::result::Result<Self, String> {
        let mut encoders = Vec::new();
        for name in names.split([',', '+']) {
            encoders.push(Encoder::named(name.trim())?);
        }
        Self::new(encoders)
    }
}

impl Serialize for Encoders {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        // One encoder as it was always written, so a file with one is the
        // file an earlier version reads.
        match self.0.as_slice() {
            [one] => one.serialize(serializer),
            several => several.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for Encoders {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Shape;
        impl<'de> serde::de::Visitor<'de> for Shape {
            type Value = Encoders;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an encoder (hz, dee, joc, dtsx, iamf, iamf-bed) or a list of them")
            }

            fn visit_str<E: serde::de::Error>(
                self,
                names: &str,
            ) -> std::result::Result<Encoders, E> {
                names.parse().map_err(E::custom)
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut list: A,
            ) -> std::result::Result<Encoders, A::Error> {
                let mut encoders = Vec::new();
                while let Some(encoder) = list.next_element::<Encoder>()? {
                    encoders.push(encoder);
                }
                Encoders::new(encoders).map_err(serde::de::Error::custom)
            }
        }
        deserializer.deserialize_any(Shape)
    }
}

/// The codec of an IAMF stream.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum IamfCodec {
    /// Lossless, about half the size of the samples: harlettizer's own
    /// default, and what passes no option at all.
    #[default]
    Flac,
    /// Lossy, at a chosen bitrate: what a browser or a streaming service is
    /// sent. Needs a harlettizer built with its `opus` feature.
    Opus,
    /// The samples as they are. No setting offers it: only free options
    /// (`--codec lpcm`) ask for it.
    Lpcm,
}

impl IamfCodec {
    /// Those a configuration chooses from, in the order their tracks are
    /// written.
    pub const ALL: [IamfCodec; 2] = [IamfCodec::Flac, IamfCodec::Opus];

    /// Its name, as a person writes it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Flac => "FLAC",
            Self::Opus => "Opus",
            Self::Lpcm => "LPCM",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::Flac => "flac",
            Self::Opus => "opus",
            Self::Lpcm => "lpcm",
        }
    }

    /// The options of `harlettizer iamf` that ask for this codec, put before
    /// the free ones: `--codec opus --bitrate` for Opus, `--bits` for FLAC at
    /// a depth chosen by hand, nothing for FLAC at the original's depth —
    /// that one is measured at the encode. None either when the free options
    /// already name the codec, the bitrate or the depth: an option given
    /// twice is an error, and what was typed by hand is the more deliberate
    /// choice. A bitrate alone names Opus, the one codec that has one, and
    /// harlettizer is told so.
    pub fn options(self, bitrate: u32, bits: Option<u32>, free: &str) -> String {
        let structured = match self {
            _ if names_codec(free) => match option_value(free, "--codec") {
                None if option_value(free, "--bitrate").is_some() => "--codec opus".to_string(),
                _ => String::new(),
            },
            Self::Opus => format!("--codec opus --bitrate {bitrate}"),
            Self::Flac => bits.map(|b| format!("--bits {b}")).unwrap_or_default(),
            Self::Lpcm => "--codec lpcm".to_string(),
        };
        [structured.as_str(), free.trim()]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Of free options given to a run of both codecs, those this one takes:
    /// harlettizer refuses `--opus-batch` for a FLAC, and for an Opus a
    /// `--frame-size` that is none of its own.
    pub fn taken(self, free: &str) -> String {
        let mut taken = free.to_string();
        let flag = match self {
            Self::Flac if option_value(free, "--opus-batch").is_some() => "--opus-batch",
            Self::Opus
                if option_value(free, "--frame-size")
                    .and_then(|size| size.parse().ok())
                    .is_some_and(|size: u32| !OPUS_FRAMES.contains(&size)) =>
            {
                "--frame-size"
            }
            _ => return taken,
        };
        set_option(&mut taken, flag, None);
        taken
    }
}

/// The samples a frame of Opus may hold, of those IAMF takes.
const OPUS_FRAMES: [u32; 4] = [480, 960, 1920, 2880];

/// What an IAMF stream is *really* coded with, read off the options its
/// encode is handed ([`IamfCodec::options`]): free options that name the
/// codec, the bitrate or the depth take the place of the structured choice
/// there, and what tells a track from another — its stream's path, its
/// record, its output's name, its tags — has to follow them. What they do
/// not say is then the encoder's own default, FLAC — Opus where they give a
/// bitrate — and 96 kbit/s a channel for Opus, not the structured value they
/// pushed aside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coded {
    /// The codec's name, one this program does not know included.
    pub name: String,
    /// Opus only: kbit/s a channel.
    pub bitrate: Option<u32>,
    /// A depth asked for, where the codec has one.
    pub bits: Option<u32>,
}

impl Coded {
    pub fn of(options: &str) -> Self {
        let number = |flag| option_value(options, flag).and_then(|v| v.parse().ok());
        let unnamed = match option_value(options, "--bitrate") {
            Some(_) => IamfCodec::Opus,
            None => IamfCodec::Flac,
        };
        let name = option_value(options, "--codec")
            .unwrap_or_else(|| unnamed.code().to_string())
            .to_ascii_lowercase();
        let opus = name == IamfCodec::Opus.code();
        Self {
            bitrate: opus.then(|| number("--bitrate").unwrap_or(ENCODER_OPUS_BITRATE)),
            bits: if opus { None } else { number("--bits") },
            name,
        }
    }

    pub fn codec(&self) -> Option<IamfCodec> {
        [IamfCodec::Flac, IamfCodec::Opus, IamfCodec::Lpcm]
            .into_iter()
            .find(|codec| codec.code() == self.name)
    }

    /// What the output's name says of it: nothing for a FLAC,
    /// `opus<bitrate>` for Opus, the codec's own name otherwise.
    pub fn name_part(&self) -> String {
        match self.bitrate {
            Some(bitrate) => format!("{}{bitrate}", self.name),
            None if self.name == IamfCodec::Flac.code() => String::new(),
            None => self.name.clone(),
        }
    }
}

/// The codecs a run codes its IAMF in: one, or both, each a track of its
/// own. Never empty, none twice, and always FLAC before Opus. In a file one
/// codec is its name, as it always was (`iamf_codec: opus`), and both are a
/// list (`[flac, opus]`) or one string (`flac,opus`), which is also what
/// `--iamf-codec` takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IamfCodecs(Vec<IamfCodec>);

impl Default for IamfCodecs {
    fn default() -> Self {
        IamfCodec::default().into()
    }
}

impl From<IamfCodec> for IamfCodecs {
    fn from(codec: IamfCodec) -> Self {
        Self(vec![codec])
    }
}

impl IamfCodecs {
    fn new(list: Vec<IamfCodec>) -> std::result::Result<Self, String> {
        if list.contains(&IamfCodec::Lpcm) {
            return Err(
                "IAMF codec \"lpcm\": flac, opus, or both; LPCM is asked for in \
                        iamf_opts, `--codec lpcm`"
                    .to_string(),
            );
        }
        let codecs: Vec<IamfCodec> = IamfCodec::ALL
            .into_iter()
            .filter(|codec| list.contains(codec))
            .collect();
        if codecs.is_empty() {
            return Err("no IAMF codec is named: flac, opus, or both".to_string());
        }
        if codecs.len() < list.len() {
            return Err("an IAMF codec is named twice: each one writes one track".to_string());
        }
        Ok(Self(codecs))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = IamfCodec> + '_ {
        self.0.iter().copied()
    }

    pub fn contains(&self, codec: IamfCodec) -> bool {
        self.0.contains(&codec)
    }

    pub fn first(&self) -> IamfCodec {
        self.0[0]
    }

    /// The codec, when there is only one.
    pub fn only(&self) -> Option<IamfCodec> {
        match self.0.as_slice() {
            [one] => Some(*one),
            _ => None,
        }
    }

    /// Add `codec` or take it out, for a front end's switch; whether
    /// anything changed. The last one stays.
    pub fn set(&mut self, codec: IamfCodec, on: bool) -> bool {
        let list = IamfCodec::ALL
            .into_iter()
            .filter(|c| if *c == codec { on } else { self.contains(*c) })
            .collect::<Vec<_>>();
        if list.is_empty() || list == self.0 {
            return false;
        }
        self.0 = list;
        true
    }
}

impl std::str::FromStr for IamfCodecs {
    type Err = String;

    /// `flac`, `opus`, or both apart by a comma or a plus.
    fn from_str(names: &str) -> std::result::Result<Self, String> {
        let mut list = Vec::new();
        for name in names.split([',', '+']).map(str::trim) {
            list.push(
                IamfCodec::ALL
                    .into_iter()
                    .find(|codec| codec.code() == name)
                    .ok_or_else(|| format!("IAMF codec {name:?}: flac, opus, or both"))?,
            );
        }
        Self::new(list)
    }
}

impl Serialize for IamfCodecs {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        // One codec as it was always written.
        match self.0.as_slice() {
            [one] => one.serialize(serializer),
            both => both.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for IamfCodecs {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Shape {
            Names(String),
            List(Vec<IamfCodec>),
        }
        match Shape::deserialize(deserializer)? {
            Shape::Names(names) => names.parse(),
            Shape::List(list) => Self::new(list),
        }
        .map_err(serde::de::Error::custom)
    }
}

/// One track a run writes: the encoder that makes it and, for IAMF, the
/// codec it is really coded with ([`Coded`]). `codec` is `None` for every
/// other encoder, and for a codec this program does not know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Track {
    pub encoder: Encoder,
    pub codec: Option<IamfCodec>,
}

impl From<Encoder> for Track {
    fn from(encoder: Encoder) -> Self {
        Self {
            encoder,
            codec: None,
        }
    }
}

impl Track {
    /// The tracks of a run, in its encoders' order. Free options that say
    /// themselves what to code the IAMF with say it once: there is one track
    /// then, of that codec, whatever codecs are chosen.
    pub fn of(encoders: &Encoders, codecs: &IamfCodecs, iamf_opts: &str) -> Vec<Self> {
        let codecs: Vec<Option<IamfCodec>> = if names_codec(iamf_opts) {
            vec![Coded::of(iamf_opts).codec()]
        } else {
            codecs.iter().map(Some).collect()
        };
        let mut tracks = Vec::new();
        for encoder in encoders.iter() {
            if encoder.is_iamf() {
                tracks.extend(codecs.iter().map(|&codec| Self { encoder, codec }));
            } else {
                tracks.push(encoder.into());
            }
        }
        tracks
    }

    /// What it takes of an IAMF's free options: in a run of both codecs,
    /// not the other's.
    pub fn iamf_opts(self, codecs: &IamfCodecs, free: &str) -> String {
        match self.codec {
            Some(codec) if codecs.only().is_none() && !names_codec(free) => codec.taken(free),
            _ => free.to_string(),
        }
    }

    /// What tells its files from another track's in the job's directory:
    /// the encoder's code, and the codec of an IAMF that is not FLAC,
    /// `iamf-opus`.
    pub fn code(self) -> String {
        format!("{}{}", self.encoder.code(), self.codec_part())
    }

    /// `-opus` or `-lpcm`; nothing for FLAC, whose files keep the names
    /// they always had.
    pub fn codec_part(self) -> String {
        match self.codec {
            None | Some(IamfCodec::Flac) => String::new(),
            Some(codec) => format!("-{}", codec.code()),
        }
    }

    /// What it is, as a person names it.
    pub fn describe(self) -> String {
        match self.codec {
            Some(codec) => format!("{}, {}", self.encoder.describe(), codec.label()),
            None => self.encoder.describe().to_string(),
        }
    }
}

/// What `harlettizer iamf` codes Opus at when no `--bitrate` reaches it, in
/// kbit/s a channel.
const ENCODER_OPUS_BITRATE: u32 = 96;

/// Whether a word is a flag of its own, `--curves`, and so not the value of
/// the one before it, which has none then. `-27` is a value.
pub fn is_flag(word: &str) -> bool {
    word.strip_prefix("--")
        .is_some_and(|name| name.starts_with(|c: char| c.is_ascii_alphabetic()))
}

/// The value free options give a flag, written `--flag value` or
/// `--flag=value`; the last one, as the encoder would read it.
pub fn option_value(free: &str, flag: &str) -> Option<String> {
    let mut words = words(free).into_iter().peekable();
    let mut found = None;
    while let Some(word) = words.next() {
        if word == flag {
            found = words.next_if(|next| !is_flag(next)).or(found);
        } else if let Some(value) = word.strip_prefix(flag).and_then(|w| w.strip_prefix('=')) {
            found = Some(value.to_string());
        }
    }
    found
}

/// Whether free options hold a flag that takes no value.
pub fn has_switch(free: &str, flag: &str) -> bool {
    words(free).iter().any(|word| word == flag)
}

/// Give a flag of free options this value, or take the flag out; every other
/// option stays as it is, in its place. This is how a front end's controls
/// and the options typed by hand are one and the same setting. A flag left
/// without its value takes nothing of the next one's with it. Options that
/// cannot be split (an unbalanced quote) are left alone.
pub fn set_option(free: &mut String, flag: &str, value: Option<&str>) {
    let new = value.map(|value| vec![flag.to_string(), value.to_string()]);
    replace(free, flag, true, new);
}

/// Put a flag that takes no value in free options, or take it out, as
/// [`set_option`] does.
pub fn set_switch(free: &mut String, flag: &str, on: bool) {
    replace(free, flag, false, on.then(|| vec![flag.to_string()]));
}

fn replace(free: &mut String, flag: &str, valued: bool, mut new: Option<Vec<String>>) {
    let Ok(old) = crate::encode::split(free) else {
        return;
    };
    let glued = format!("{flag}=");
    let mut kept = Vec::new();
    let mut old = old.into_iter().peekable();
    while let Some(word) = old.next() {
        if word == flag {
            if valued {
                old.next_if(|next| !is_flag(next));
            }
        } else if !(valued && word.starts_with(&glued)) {
            kept.push(word);
            continue;
        }
        // Where the flag was first; a second one goes.
        kept.extend(new.take().unwrap_or_default());
    }
    kept.extend(new.unwrap_or_default());
    *free = crate::encode::join(&kept);
}

/// The rate an E-AC-3 is coded at with these options, as the output's name
/// says it: nothing at the 768 kbit/s of a fresh configuration, so those
/// keep the name they always had, and the rate at any other, the encoder's
/// own included, so that one is written beside them and not over them.
pub fn rate_part(options: &str) -> String {
    let rate = match option_value(options, "--bitrate") {
        Some(rate) => rate.parse().ok(),
        None => Some(ENCODER_JOC_BITRATE),
    };
    match rate {
        Some(rate) if rate != DEFAULT_JOC_BITRATE => rate.to_string(),
        _ => String::new(),
    }
}

/// The rate in [`DEFAULT_JOC_OPTS`].
const DEFAULT_JOC_BITRATE: u32 = 768;

/// What `harlettizer ac3` codes a 5.1, the core of every `joc`, at when no
/// `--bitrate` reaches it.
const ENCODER_JOC_BITRATE: u32 = 448;

/// What a DTS stream made with these options puts in the output's name:
/// `dtsx` for the profile harlettizer writes when it is asked for nothing,
/// `dts-<layout>` for one without the extension, and the depth when it is
/// not the usual one. Each is then written beside the others and not over
/// them. The layout goes without its dot, `dts-51`: the name holds one.
pub fn dts_part(options: &str) -> String {
    let mut part = match option_value(options, "--layout") {
        Some(layout) if layout != DTS_X_LAYOUT => {
            let plain = |c: &char| c.is_ascii_alphanumeric();
            format!("dts-{}", layout.chars().filter(plain).collect::<String>())
        }
        _ => "dtsx".to_string(),
    };
    let bits = option_value(options, "--bits").and_then(|bits| bits.parse::<u32>().ok());
    if let Some(bits) = bits.filter(|bits| *bits != ENCODER_DTS_BITS) {
        part.push_str(&format!("-{bits}bit"));
    }
    part
}

/// The layout of the DTS:X profile, what `harlettizer dts` renders to when
/// no `--layout` reaches it.
pub(crate) const DTS_X_LAYOUT: &str = "7.1.4";

/// The depth `harlettizer dts` codes at when no `--bits` reaches it.
const ENCODER_DTS_BITS: u32 = 24;

/// The element counts Dee re-clusters a scene into.
pub const DEE_ELEMENTS: [u32; 3] = [12, 14, 16];

/// The count Dee makes of `elements`: the nearest it has at or above, and
/// its largest for more.
pub fn dee_clusters(elements: usize) -> u32 {
    DEE_ELEMENTS
        .into_iter()
        .find(|count| *count as usize >= elements)
        .unwrap_or(DEE_ELEMENTS[DEE_ELEMENTS.len() - 1])
}

/// A count chosen by hand is one Dee has: another would be rounded to one
/// at the encode, and the track would say what it was not made with.
fn dee_elements<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<u32>, D::Error> {
    let elements = Option::<u32>::deserialize(deserializer)?;
    match elements {
        Some(n) if !DEE_ELEMENTS.contains(&n) => Err(serde::de::Error::custom(format!(
            "dee_elements: {n}: 12, 14 or 16, or left out for the nearest at or above the \
             original's count, 16 at most"
        ))),
        _ => Ok(elements),
    }
}

/// Free options as the words the encoder is handed: split the very way the
/// encode splits them, quotes taken off. Read any other way, `--bitrate '48'`
/// would be a bitrate for the encoder and not for whoever names the output.
/// Options the encode cannot split (an unbalanced quote) stop it before
/// anything is named; they are read on whitespace here, for want of better.
fn words(free: &str) -> Vec<String> {
    crate::encode::split(free)
        .unwrap_or_else(|_| free.split_whitespace().map(str::to_string).collect())
}

/// Whether free `harlettizer iamf` options say what to code with: the
/// codec, its bitrate or its depth.
pub fn names_codec(free: &str) -> bool {
    words(free).iter().any(|word| {
        ["--codec", "--bitrate", "--bits"]
            .iter()
            .any(|flag| word == *flag || word.starts_with(&format!("{flag}=")))
    })
}

/// The depths a lossless IAMF stream is offered at: what FLAC decoders read.
pub const IAMF_BITS: [u32; 2] = [16, 24];

/// The depth a lossless IAMF stream is coded at, from the original's: 16 for
/// a master at 16 bits or fewer, 24 for anything finer — FLAC drops the
/// bits no sample sets, so 24 costs a 20-bit master nothing.
pub fn iamf_bits_for(original: u32) -> u32 {
    if original <= 16 { 16 } else { 24 }
}

impl Config {
    /// The options harlettizer is handed for `track`, as
    /// [`crate::job::Manifest::encoder_options`] says them of a job; none
    /// for Dee, which takes none.
    pub fn encoder_options(&self, track: Track) -> String {
        match track.encoder {
            Encoder::Hz => self.hz_opts.clone(),
            Encoder::Joc => self.joc_opts.clone(),
            Encoder::Dtsx => self.dts_opts.clone(),
            Encoder::Iamf | Encoder::IamfBed => {
                let codec = track.codec.unwrap_or(self.iamf_codecs.first());
                let free = track.iamf_opts(&self.iamf_codecs, &self.iamf_opts);
                codec.options(self.iamf_bitrate, self.iamf_bits, &free)
            }
            Encoder::Dee => String::new(),
        }
    }

    /// Where the configuration file is: `$OMNIFROG_CONFIG`, else the
    /// platform's configuration directory.
    pub fn path() -> PathBuf {
        if let Some(p) = std::env::var_os(ENV_CONFIG) {
            return PathBuf::from(p);
        }
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(NAME)
            .join("config.yaml")
    }

    /// The user's own additions to the model catalogue, beside the config.
    pub fn user_catalogue_path() -> PathBuf {
        Self::path().with_file_name("models.yaml")
    }

    /// Load the file, or the defaults when there is none.
    pub fn load() -> Result<Self> {
        Self::load_from(&Self::path())
    }

    /// The defaults only when there is no file: one that is there but
    /// cannot be read (a directory that denies access, say) is an error,
    /// not a silent return to the defaults.
    fn load_from(path: &Path) -> Result<Self> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(Error::io(path, e)),
        };
        serde_yaml_ng::from_str(&text).map_err(|e| Error::Yaml {
            path: path.to_path_buf(),
            source: e,
        })
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::path())
    }

    fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
        }
        let text = serde_yaml_ng::to_string(self).map_err(|e| Error::Yaml {
            path: path.to_path_buf(),
            source: e,
        })?;
        fs::write(path, text).map_err(|e| Error::io(path, e))
    }

    /// Write `change` into the file as it is now, not as it was read: for
    /// what a long job (setup) found, so what was edited in the file while
    /// it ran stays. A file that no longer reads is an error, left as it
    /// is. The configuration written is returned.
    pub fn update(change: impl FnOnce(&mut Self)) -> Result<Self> {
        Self::update_at(&Self::path(), change)
    }

    fn update_at(path: &Path, change: impl FnOnce(&mut Self)) -> Result<Self> {
        let mut config = Self::load_from(path)?;
        change(&mut config);
        config.save_to(path)?;
        Ok(config)
    }

    /// Where this program keeps what it installs (venv, MSST, models, worker)
    /// when the configuration does not say otherwise.
    pub fn data_dir() -> PathBuf {
        if let Some(p) = std::env::var_os(ENV_DATA) {
            return PathBuf::from(p);
        }
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(NAME)
    }

    /// The free options `encoder` is handed; Dee takes none.
    pub fn encoder_opts(&self, encoder: Encoder) -> &str {
        match encoder {
            Encoder::Hz => &self.hz_opts,
            Encoder::Dee => "",
            Encoder::Joc => &self.joc_opts,
            Encoder::Dtsx => &self.dts_opts,
            Encoder::Iamf | Encoder::IamfBed => &self.iamf_opts,
        }
    }

    pub fn work_dir(&self) -> PathBuf {
        self.work_dir
            .as_deref()
            .map(expand)
            .unwrap_or_else(|| Self::data_dir().join("work"))
    }

    pub fn models_dir(&self) -> PathBuf {
        self.models_dir
            .as_deref()
            .map(expand)
            .unwrap_or_else(|| Self::data_dir().join("models"))
    }

    pub fn msst_dir(&self) -> PathBuf {
        self.msst_dir
            .as_deref()
            .map(expand)
            .unwrap_or_else(|| Self::data_dir().join("msst"))
    }

    /// The venv `setup` creates.
    pub fn venv_dir() -> PathBuf {
        Self::data_dir().join("venv")
    }

    /// The interpreter inside a venv directory.
    pub fn venv_python(venv: &Path) -> PathBuf {
        if cfg!(windows) {
            venv.join("Scripts").join("python.exe")
        } else {
            venv.join("bin").join("python")
        }
    }

    /// The Python that runs the inference: the configured one, else the venv's.
    pub fn python(&self) -> PathBuf {
        self.python
            .as_deref()
            .map(expand)
            .unwrap_or_else(|| Self::venv_python(&Self::venv_dir()))
    }
}

/// `~` and `~/…` to the home directory; anything else unchanged.
pub fn expand(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    if text == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\"))
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_pairs_are_named_on_the_command_line() {
        assert_eq!(Pairs::parse("none").unwrap(), Pairs::default());
        assert_eq!(Pairs::parse("all").unwrap(), Pairs::ALL);
        assert_eq!(
            Pairs::parse("original, dub").unwrap(),
            Pairs {
                original: true,
                dub: true,
                centre_twice: false
            }
        );
        // The centre twice needs the dub's pairs, and brings them.
        assert_eq!(
            Pairs::parse("centre").unwrap(),
            Pairs {
                original: false,
                dub: true,
                centre_twice: true
            }
        );
        assert!(Pairs::parse("stereo").is_err());
        assert_eq!(Pairs::ALL.describe(), "original,dub+centre");
        assert_eq!(Pairs::default().describe(), "none");
        let lone = Pairs {
            centre_twice: true,
            ..Pairs::default()
        };
        assert_eq!(lone.effective(), Pairs::default());
        assert_eq!(lone.describe(), "none");
    }

    #[test]
    fn a_configuration_without_pairs_runs_every_element_alone() {
        let config: Config = serde_yaml_ng::from_str("keep_work: true\n").unwrap();
        assert_eq!(config.pairs, Pairs::default());
        let config: Config =
            serde_yaml_ng::from_str("pairs:\n  original: true\n  dub: true\n").unwrap();
        assert!(config.pairs.original && config.pairs.dub && !config.pairs.centre_twice);
    }

    use super::*;

    #[test]
    fn an_update_keeps_what_was_edited_since_and_leaves_a_broken_file_alone() {
        let dir =
            std::env::temp_dir().join(format!("omnifrog-config-update-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.yaml");
        fs::write(&path, "keep_work: true\n").unwrap();
        let read_at_start = Config::load_from(&path).unwrap();
        // Edited while a long job ran on `read_at_start`.
        fs::write(&path, "keep_work: true\nmodels_dir: /mnt/models\n").unwrap();
        let written =
            Config::update_at(&path, |c| c.python = Some("/venv/bin/python".into())).unwrap();
        assert!(read_at_start.models_dir.is_none());
        let back = Config::load_from(&path).unwrap();
        assert_eq!(back, written);
        assert_eq!(back.models_dir, Some(PathBuf::from("/mnt/models")));
        assert_eq!(back.python, Some(PathBuf::from("/venv/bin/python")));
        assert!(back.keep_work);

        let broken = "models_dir: /mnt/models\ntls: {group: [X25519]}\n";
        fs::write(&path, broken).unwrap();
        assert!(Config::update_at(&path, |c| c.python = None).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), broken);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_a_missing_file_means_the_defaults() {
        let dir =
            std::env::temp_dir().join(format!("omnifrog-config-access-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            Config::load_from(&dir.join("config.yaml")).unwrap(),
            Config::default()
        );
        // There but not readable as a file: an error, not the defaults.
        let there = dir.join("there.yaml");
        fs::create_dir_all(&there).unwrap();
        assert!(Config::load_from(&there).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_keys_survive_a_round_trip() {
        let text = "encoder: dee\nfuture_key: 42\nmodels:\n  vo: ulin\n";
        let config: Config = serde_yaml_ng::from_str(text).unwrap();
        assert_eq!(config.encoders.first(), Encoder::Dee);
        assert_eq!(config.models.vo, "ulin");
        assert_eq!(config.models.vf, "kf2b");
        assert_eq!(config.hz_opts, DEFAULT_HZ_OPTS);
        assert_eq!(config.iamf_opts, "");
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert!(back.contains("future_key: 42"), "{back}");
    }

    #[test]
    fn the_engine_is_pymss_until_told_otherwise() {
        let config: Config = serde_yaml_ng::from_str("keep_work: true\n").unwrap();
        assert_eq!(config.inference.engine, Engine::Pymss);
        assert_eq!(config.inference.overlap, 25);
        assert_eq!(config.inference.batch_size, 1);
        assert_eq!(
            config.inference.describe(),
            "pymss, 25 % overlap, batches of 1"
        );
        let config: Config = serde_yaml_ng::from_str("inference:\n  engine: msst\n").unwrap();
        assert_eq!(config.inference.describe(), "msst, batches of 1");
        let config: Config =
            serde_yaml_ng::from_str("inference: { block_seconds: 120, batch_size: 1 }\n").unwrap();
        assert_eq!(config.inference.engine, Engine::Pymss);
        assert_eq!(
            config.inference.describe(),
            "pymss, 25 % overlap, blocks of 120 s, batches of 1"
        );
        let config: Config =
            serde_yaml_ng::from_str("inference: { engine: pymss, overlap: 0 }\n").unwrap();
        assert_eq!(
            config.inference.describe(),
            "pymss, MSST's step, batches of 1"
        );
    }

    #[test]
    fn duplicates_are_cancelled_until_told_otherwise() {
        let config: Config = serde_yaml_ng::from_str("keep_work: true\n").unwrap();
        assert!(config.cancel_duplicates);
        let config: Config = serde_yaml_ng::from_str("cancel_duplicates: false\n").unwrap();
        assert!(!config.cancel_duplicates);
    }

    #[test]
    fn iamf_is_a_third_encoder_with_options_of_its_own() {
        let config: Config =
            serde_yaml_ng::from_str("encoder: iamf\niamf_opts: --codec opus --bitrate 48\n")
                .unwrap();
        assert_eq!(config.encoders.first(), Encoder::Iamf);
        assert_eq!(config.encoders.first().code(), "iamf");
        assert_eq!(config.iamf_opts, "--codec opus --bitrate 48");
        assert_eq!(config.hz_opts, DEFAULT_HZ_OPTS);
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert!(back.contains("encoder: iamf"), "{back}");
        assert!(config.encoders.first().is_iamf());
    }

    #[test]
    fn iamf_with_the_voices_on_the_bed_is_an_encoder_of_its_own() {
        let config: Config =
            serde_yaml_ng::from_str("encoder: iamf-bed\niamf_opts: --codec opus\n").unwrap();
        assert_eq!(config.encoders.first(), Encoder::IamfBed);
        assert_eq!(config.encoders.first().code(), "iamf-bed");
        assert!(config.encoders.first().is_iamf());
        assert_eq!(config.iamf_opts, "--codec opus");
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert!(back.contains("encoder: iamf-bed"), "{back}");
        let again: Config = serde_yaml_ng::from_str(&back).unwrap();
        assert_eq!(again, config);
        assert!(!Encoder::Hz.is_iamf() && !Encoder::Dee.is_iamf());
        // The French spelling it had before still reads.
        let old: Config = serde_yaml_ng::from_str("encoder: iamf-lit\n").unwrap();
        assert_eq!(old.encoders.first(), Encoder::IamfBed);
    }

    #[test]
    fn a_run_can_name_several_encoders() {
        // A list, in the order of the tracks; one is still written as its
        // name alone, the file an earlier version reads.
        let config: Config = serde_yaml_ng::from_str("encoder: [hz, iamf]\n").unwrap();
        assert_eq!(config.encoders.as_slice(), [Encoder::Hz, Encoder::Iamf]);
        assert!(config.encoders.any_iamf());
        assert_eq!(config.encoders.codes(), "hz+iamf");
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert!(back.contains("encoder:\n- hz\n- iamf\n"), "{back}");
        assert_eq!(serde_yaml_ng::from_str::<Config>(&back).unwrap(), config);
        let one = serde_yaml_ng::to_string(&Config::default()).unwrap();
        assert!(one.contains("encoder: hz\n"), "{one}");
        // Their names in one string, as `--encoder` takes them, an old
        // spelling among them; and the key in the plural.
        for text in ["encoder: iamf-lit, dee\n", "encoders: iamf-bed+dee\n"] {
            let config: Config = serde_yaml_ng::from_str(text).unwrap();
            assert_eq!(
                config.encoders.as_slice(),
                [Encoder::IamfBed, Encoder::Dee],
                "{text}"
            );
        }
        // None, one twice, or a name that is no encoder's: refused, by name.
        let refused = |text: &str| {
            serde_yaml_ng::from_str::<Config>(text)
                .unwrap_err()
                .to_string()
        };
        assert!(refused("encoder: []\n").contains("no encoder is named"));
        assert!(refused("encoder: [iamf, hz, iamf]\n").contains("iamf is named twice"));
        assert!(refused("encoder: hz,hz\n").contains("hz is named twice"));
        let unknown = refused("encoder: [hz, flac]\n");
        assert!(
            unknown.contains("flac") && unknown.contains("iamf-bed"),
            "{unknown}"
        );
        let unknown = refused("encoder: hz,flac\n");
        assert!(
            unknown.contains("flac") && unknown.contains("iamf-bed"),
            "{unknown}"
        );
    }

    #[test]
    fn a_front_end_leaves_an_order_written_by_hand() {
        // IAMF first: the film's default track, by somebody's choice.
        let mut encoders: Encoders = "iamf,hz".parse().unwrap();
        assert!(encoders.set(Encoder::Joc, true));
        assert_eq!(encoders.codes(), "iamf+hz+joc");
        assert!(encoders.replace(Encoder::Iamf, Encoder::IamfBed));
        assert_eq!(encoders.codes(), "iamf-bed+hz+joc");
        assert!(encoders.set(Encoder::Hz, false));
        assert_eq!(encoders.codes(), "iamf-bed+joc");
        // Nothing to put in the place of one that is not there, and no
        // encoder twice.
        assert!(!encoders.replace(Encoder::Iamf, Encoder::Dee));
        assert!(!encoders.replace(Encoder::Joc, Encoder::IamfBed));
        assert_eq!(encoders.codes(), "iamf-bed+joc");
    }

    #[test]
    fn joc_and_dtsx_are_encoders_with_options_of_their_own() {
        let config: Config =
            serde_yaml_ng::from_str("encoder: [joc, dtsx]\njoc_opts: --bitrate 640\n").unwrap();
        assert_eq!(config.encoders.as_slice(), [Encoder::Joc, Encoder::Dtsx]);
        assert_eq!(config.encoders.codes(), "joc+dtsx");
        assert!(!config.encoders.any_iamf());
        assert_eq!(config.joc_opts, "--bitrate 640");
        assert_eq!(config.dts_opts, "");
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert_eq!(serde_yaml_ng::from_str::<Config>(&back).unwrap(), config);
        // A fresh configuration codes the objects at the delivered rate.
        assert_eq!(Config::default().joc_opts, "--bitrate 768");
        // The longer spellings read too.
        let spelled: Encoders = "eac3-joc,dts-x".parse().unwrap();
        assert_eq!(spelled, config.encoders);
        assert_eq!(Encoder::named("ac3-joc"), Ok(Encoder::Joc));
        assert_eq!(Encoder::named("dts"), Ok(Encoder::Dtsx));
        // Switched on from a front end, they stand between TrueHD and IAMF.
        let mut encoders: Encoders = "hz,iamf".parse().unwrap();
        encoders.set(Encoder::Dtsx, true);
        encoders.set(Encoder::Joc, true);
        assert_eq!(encoders.codes(), "hz+joc+dtsx+iamf");
    }

    #[test]
    fn a_front_end_switches_encoders_on_and_off_but_never_all_off() {
        let mut encoders = Encoders::one(Encoder::Iamf);
        // Added in the encoders' own order, whichever was there first.
        assert!(encoders.set(Encoder::Hz, true));
        assert_eq!(encoders.as_slice(), [Encoder::Hz, Encoder::Iamf]);
        assert!(!encoders.set(Encoder::Hz, true));
        assert!(encoders.set(Encoder::Iamf, false));
        assert_eq!(encoders, Encoders::one(Encoder::Hz));
        // The last one stays.
        assert!(!encoders.set(Encoder::Hz, false));
        assert_eq!(encoders.first(), Encoder::Hz);
        assert_eq!(encoders.len(), 1);
    }

    #[test]
    fn each_device_has_its_own_batch_and_keeps_the_same_window_grid() {
        let config: Config = serde_yaml_ng::from_str(
            "inference: { batch_size: 2, overlap: 35, block_seconds: 600 }
remotes:
  - user@bare
  - host: omitted
  - { host: dedicated, batch_size: 8 }
  - { host: automatic, batch_size: 0 }",
        )
        .unwrap();
        for (remote, expected) in config.remotes.iter().zip([1, 1, 8, 0]) {
            assert_eq!(
                remote.inference(config.inference),
                Inference {
                    batch_size: expected,
                    ..config.inference
                }
            );
        }
        assert_eq!(config.inference.batch_size, 2);
        let back: Config =
            serde_yaml_ng::from_str(&serde_yaml_ng::to_string(&config).unwrap()).unwrap();
        assert_eq!(back, config);
        let legacy: Config = serde_yaml_ng::from_str("inference: {batch_size: 0}").unwrap();
        assert_eq!(legacy.inference.batch_size, 0);
    }

    /// A configuration with every key a full installation sets, as the
    /// window writes it: each one is read, none is left over, and saving it
    /// changes nothing.
    #[test]
    fn a_full_configuration_is_read_whole_and_written_back() {
        let text = "\
work_dir: /work
models_dir: ~/models
python: /venv/bin/python
msst_dir: /msst
tools:
  harletty: /tools/harletty
  harlettizer: /tools/harlettizer
  dee: /tools/dee.exe
models:
  vo: gfu3
  vf: kf2b
pairs:
  original: false
  dub: false
  centre_twice: false
inference:
  engine: pymss
  overlap: 25
  block_seconds: 600
  batch_size: 1
encoder:
- hz
- dee
- joc
- dtsx
- iamf
hz_opts: --gpu hip --thorough
joc_opts: --bitrate 768 --gpu hip
dts_opts: --gpu hip
iamf_opts: ''
iamf_codec:
- flac
- opus
iamf_bitrate: 96
cancel_duplicates: true
keep_work: false
remotes:
- host: user@gpu-box
  command: omnifrog
  idle_below_gib: 1.0
  batch_size: 4
";
        let config: Config = serde_yaml_ng::from_str(text).unwrap();
        assert_eq!(config.encoders.len(), 5);
        assert_eq!(config.iamf_codecs.iter().len(), 2);
        assert_eq!(config.inference.batch_size, 1);
        assert_eq!(config.remotes[0].batch_size, 4);
        assert!(config.extra.is_empty(), "{:?}", config.extra);
        let value = |text: &str| serde_yaml_ng::from_str::<serde_yaml_ng::Value>(text).unwrap();
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert_eq!(value(&back), value(text), "{back}");
    }

    #[test]
    fn a_remote_is_a_bare_host_or_the_full_form() {
        let config: Config = serde_yaml_ng::from_str(
            "remotes:\n  - user@gpu-box\n  - host: gpu-box\n    command: OMNIFROG_DATA=/srv/o /srv/o/omnifrog\n    idle_below_gib: 0\n",
        )
        .unwrap();
        assert_eq!(config.remotes[0], Remote::new("user@gpu-box"));
        assert_eq!(config.remotes[0].command, "omnifrog");
        assert_eq!(config.remotes[0].idle_below_gib, 1.0);
        assert_eq!(config.remotes[1].host, "gpu-box");
        assert_eq!(
            config.remotes[1].command,
            "OMNIFROG_DATA=/srv/o /srv/o/omnifrog"
        );
        assert_eq!(config.remotes[1].idle_below_gib, 0.0);
        // Written back in the full form, and read again the same.
        let back = serde_yaml_ng::to_string(&config).unwrap();
        let again: Config = serde_yaml_ng::from_str(&back).unwrap();
        assert_eq!(again, config);
        // None: nothing written.
        let none = serde_yaml_ng::to_string(&Config::default()).unwrap();
        assert!(!none.contains("remotes"), "{none}");
    }

    #[test]
    fn both_iamf_codecs_are_a_list_and_one_is_its_name() {
        for text in ["iamf_codec: [opus, flac]", "iamf_codec: flac,opus"] {
            let config: Config = serde_yaml_ng::from_str(text).unwrap();
            let codecs: Vec<IamfCodec> = config.iamf_codecs.iter().collect();
            assert_eq!(codecs, IamfCodec::ALL, "{text}");
            let back = serde_yaml_ng::to_string(&config).unwrap();
            assert!(back.contains("iamf_codec:\n- flac\n- opus\n"), "{back}");
        }
        for refused in ["[]", "[flac, flac]", "lpcm", "[flac, lpcm]"] {
            let text = format!("iamf_codec: {refused}");
            assert!(serde_yaml_ng::from_str::<Config>(&text).is_err(), "{text}");
        }
        // The last one on stays.
        let mut codecs: IamfCodecs = IamfCodec::Flac.into();
        assert!(!codecs.set(IamfCodec::Flac, false));
        assert!(codecs.set(IamfCodec::Opus, true));
        assert!(codecs.set(IamfCodec::Flac, false));
        assert_eq!(codecs.only(), Some(IamfCodec::Opus));
    }

    #[test]
    fn a_run_has_a_track_for_each_codec_of_its_iamf() {
        let encoders: Encoders = "hz,iamf".parse().unwrap();
        let both: IamfCodecs = "flac,opus".parse().unwrap();
        let codes = |free: &str| -> Vec<String> {
            Track::of(&encoders, &both, free)
                .into_iter()
                .map(Track::code)
                .collect()
        };
        assert_eq!(codes("--overlay-cost 0"), ["hz", "iamf", "iamf-opus"]);
        // Options that say what to code with say it once, and the track is
        // the one a setting would make.
        assert_eq!(codes("--codec opus"), ["hz", "iamf-opus"]);
        assert_eq!(codes("--codec=flac"), ["hz", "iamf"]);
        assert_eq!(codes("--bitrate 48"), ["hz", "iamf-opus"]);
        assert_eq!(codes("--bits 16"), ["hz", "iamf"]);
        assert_eq!(codes("--codec lpcm"), ["hz", "iamf-lpcm"]);
    }

    #[test]
    fn a_rate_is_the_one_encoded_whether_or_not_the_options_say_it() {
        for options in ["--bitrate 768", "--dialnorm -27 --bitrate=768"] {
            assert_eq!(rate_part(options), "", "{options}");
        }
        // The encoder's own, said or not: never the name of a 768 one.
        for options in ["", "--dialnorm -27", "--bitrate 448"] {
            assert_eq!(rate_part(options), "448", "{options}");
        }
        assert_eq!(rate_part(DEFAULT_JOC_OPTS), "");
    }

    #[test]
    fn dee_is_asked_for_a_count_it_has() {
        for n in DEE_ELEMENTS {
            let config: Config = serde_yaml_ng::from_str(&format!("dee_elements: {n}")).unwrap();
            assert_eq!(config.dee_elements, Some(n));
        }
        for text in ["{}", "dee_elements: null"] {
            let config: Config = serde_yaml_ng::from_str(text).unwrap();
            assert_eq!(config.dee_elements, None, "{text}");
        }
        for n in [0, 11, 13, 15, 17] {
            let why = serde_yaml_ng::from_str::<Config>(&format!("dee_elements: {n}"))
                .unwrap_err()
                .to_string();
            assert!(
                why.contains(&n.to_string()) && why.contains("12, 14 or 16"),
                "{why}"
            );
        }
    }

    #[test]
    fn an_option_is_set_in_its_place_and_the_others_are_left() {
        let mut free = "--bitrate 768 --mono 'a b' --bitrate=640".to_string();
        assert_eq!(option_value(&free, "--bitrate").as_deref(), Some("640"));
        set_option(&mut free, "--bitrate", Some("448"));
        assert_eq!(free, r#"--bitrate 448 --mono "a b""#);
        set_option(&mut free, "--dialnorm", Some("-27"));
        assert_eq!(free, r#"--bitrate 448 --mono "a b" --dialnorm -27"#);
        set_option(&mut free, "--bitrate", None);
        assert_eq!(free, r#"--mono "a b" --dialnorm -27"#);
        // A switch takes nothing after it with it.
        let mut free = "--fast --gpu hip".to_string();
        set_switch(&mut free, "--fast", false);
        assert_eq!(free, "--gpu hip");
        set_switch(&mut free, "--thorough", true);
        assert!(has_switch(&free, "--thorough"));
        // A flag whose value is not there leaves the next one alone.
        for (from, flag, value, to) in [
            (
                "--bitrate --curves",
                "--bitrate",
                "640",
                "--bitrate 640 --curves",
            ),
            (
                "--layout --adpcm",
                "--layout",
                "7.1",
                "--layout 7.1 --adpcm",
            ),
            (
                "--headphones --positions polar",
                "--headphones",
                "binaural",
                "--headphones binaural --positions polar",
            ),
            (
                "--x 1 --dialnorm",
                "--dialnorm",
                "-24",
                "--x 1 --dialnorm -24",
            ),
        ] {
            assert_eq!(option_value(from, flag), None, "{from}");
            let mut free = from.to_string();
            set_option(&mut free, flag, Some(value));
            assert_eq!(free, to);
            assert_eq!(option_value(&free, flag).as_deref(), Some(value));
        }
        let mut free = "--bitrate --curves".to_string();
        set_option(&mut free, "--bitrate", None);
        assert_eq!(free, "--curves");
        // A quote goes through; one left open is not touched.
        let mut free = r#""it's" --x 1"#.to_string();
        set_option(&mut free, "--x", Some("2"));
        assert_eq!(crate::encode::split(&free).unwrap(), ["it's", "--x", "2"]);
        let mut open = "--x '1".to_string();
        set_option(&mut open, "--x", Some("2"));
        assert_eq!(open, "--x '1");
    }

    #[test]
    fn the_iamf_codec_is_flac_unless_opus_is_asked_for() {
        let config: Config = serde_yaml_ng::from_str("encoder: iamf\n").unwrap();
        assert_eq!(config.iamf_codecs, IamfCodec::Flac.into());
        assert_eq!(config.iamf_bitrate, DEFAULT_IAMF_BITRATE);
        let config: Config =
            serde_yaml_ng::from_str("iamf_codec: opus\niamf_bitrate: 48\n").unwrap();
        assert_eq!(config.iamf_codecs, IamfCodec::Opus.into());
        assert_eq!(config.iamf_bitrate, 48);
        let back = serde_yaml_ng::to_string(&config).unwrap();
        assert!(back.contains("iamf_codec: opus"), "{back}");
    }

    #[test]
    fn the_codec_goes_before_the_free_options_unless_they_name_it() {
        assert_eq!(IamfCodec::Flac.options(64, None, ""), "");
        assert_eq!(IamfCodec::Flac.options(64, Some(16), ""), "--bits 16");
        assert_eq!(
            IamfCodec::Flac.options(64, Some(24), "--overlay-cost 0"),
            "--bits 24 --overlay-cost 0"
        );
        assert_eq!(
            IamfCodec::Opus.options(48, Some(16), ""),
            "--codec opus --bitrate 48"
        );
        assert_eq!(
            IamfCodec::Opus.options(48, None, "--overlay-cost 0"),
            "--codec opus --bitrate 48 --overlay-cost 0"
        );
        // What was typed by hand wins, rather than a flag given twice.
        assert_eq!(
            IamfCodec::Opus.options(48, None, "--codec lpcm"),
            "--codec lpcm"
        );
        assert_eq!(
            IamfCodec::Flac.options(48, Some(16), "--bitrate 96"),
            "--codec opus --bitrate 96"
        );
        assert_eq!(
            IamfCodec::Opus.options(48, None, "--bitrate=96"),
            "--codec opus --bitrate=96"
        );
        assert_eq!(
            IamfCodec::Opus.options(48, None, "--bitrate 96 --codec opus"),
            "--bitrate 96 --codec opus"
        );
        assert_eq!(
            IamfCodec::Flac.options(48, Some(24), "--bits 16"),
            "--bits 16"
        );
        assert!(!names_codec("--bitsy 3 --overlay-cost 0"));
    }

    #[test]
    fn a_lossless_stream_keeps_the_originals_depth_at_16_or_24() {
        assert_eq!(iamf_bits_for(16), 16);
        assert_eq!(iamf_bits_for(14), 16);
        assert_eq!(iamf_bits_for(17), 24);
        assert_eq!(iamf_bits_for(20), 24);
        assert_eq!(iamf_bits_for(24), 24);
        let config: Config = serde_yaml_ng::from_str("iamf_bits: 16\n").unwrap();
        assert_eq!(config.iamf_bits, Some(16));
        assert_eq!(Config::default().iamf_bits, None);
        let back = serde_yaml_ng::to_string(&Config::default()).unwrap();
        assert!(!back.contains("iamf_bits"), "{back}");
    }

    #[test]
    fn an_empty_file_is_the_defaults() {
        let config: Config = serde_yaml_ng::from_str("{}").unwrap();
        assert_eq!(config, Config::default());
    }
}
