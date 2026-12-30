//! A job: its directory, its manifest, and where a second run picks up.
//!
//! One film is one job, and one job is one directory named after the film —
//! in ASCII, because Dee cannot open a path with an accent in it. Beside
//! the working directories sits `manifest.json`: every parameter the run
//! was given, and how far it got. It is what makes the pipeline resumable
//! (a film is hours of separation, and nothing is thrown away for a
//! parameter that did not change) and what the track's `OMNIFROG_MANIFEST`
//! tag carries at the end.
//!
//! The rule for picking up is one comparison per parameter: the earliest
//! step a change invalidates is the step the run restarts at. Changing the
//! model that takes the dialogue out of the original does not re-extract
//! the film; changing a track does, because everything downstream came out
//! of that track.

use crate::config::{
    Coded, Config, DEFAULT_IAMF_BITRATE, Encoder, Encoders, IamfCodec, IamfCodecs, Inference,
    Pairs, Track, dee_clusters, dts_part, rate_part,
};
use crate::encode::same_options;
use crate::models::Model;
use crate::outside::Outside;
use crate::probe::{AudioTrack, Media};
use crate::remux::LONGEST_NAME;
use crate::text;
use crate::{Error, NAME, Result, VERSION};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// The steps of a run, in order. A run reports « 2/6 » against this list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Step {
    /// One pass: the original decoded into a master set, the dub split.
    Extract,
    /// The dialogue taken out of every element of the original.
    SeparateOriginal,
    /// The dialogue taken out of every channel of the dub.
    SeparateDub,
    /// The dub's voices levelled, placed, and written as a master set.
    Master,
    /// TrueHD Atmos, by harlettizer or by Dee, or harlettizer's E-AC-3 with
    /// joint object coding, DTS:X or IAMF: one stream for each encoder the
    /// run names.
    Encode,
    /// An `.mka` for each track, or the full `.mkv` with them all, tagged.
    Remux,
}

impl Step {
    pub const ALL: [Step; 6] = [
        Step::Extract,
        Step::SeparateOriginal,
        Step::SeparateDub,
        Step::Master,
        Step::Encode,
        Step::Remux,
    ];

    /// Rank in a run, from 1.
    pub fn number(self) -> u32 {
        Self::ALL.iter().position(|s| *s == self).unwrap_or(0) as u32 + 1
    }

    pub fn label(self) -> &'static str {
        match self {
            Step::Extract => "extraction",
            Step::SeparateOriginal => "dialogue out of the original",
            Step::SeparateDub => "dialogue out of the dub",
            Step::Master => "master",
            Step::Encode => "encode",
            Step::Remux => "remux",
        }
    }

    /// The step a progress line is named after: a fraction called by a
    /// step's [`Step::label`] is that step's own, whichever step it is
    /// reported in. That is how a step started early, as the original's
    /// separation is during the extraction, shows as its own bar beside
    /// the step under way.
    pub fn labelled(what: &str) -> Option<Step> {
        Self::ALL.into_iter().find(|step| step.label() == what)
    }
}

/// One of the source's tracks, as the manifest remembers it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackRef {
    /// Rank among the audio tracks, from 1: what `--vo` / `--vf` name.
    pub index: u32,
    pub stream: u32,
    pub codec: String,
    pub channels: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// What the decoder called the scene, for the original.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spatial: Option<String>,
    /// When its first sample plays, in seconds: what the new track is
    /// shifted by, since it was decoded from a raw stream that starts at 0.
    #[serde(default)]
    pub start: f64,
}

impl TrackRef {
    pub fn of(track: &AudioTrack) -> Self {
        Self {
            index: track.index,
            stream: track.stream,
            codec: track.codec.name().to_string(),
            channels: track.channels,
            language: track.language.clone(),
            title: track.title.clone(),
            spatial: track.spatial.as_ref().map(|s| s.label.clone()),
            start: track.start,
        }
    }
}

/// The two models a run used, by key and by the code that goes in the
/// output's name. The checkpoint is recorded too: two catalogue entries can
/// share one, and the file name alone would not tell them apart.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelRef {
    pub key: String,
    pub code: String,
    pub checkpoint: String,
}

impl ModelRef {
    pub fn of(model: &Model) -> Self {
        Self {
            key: model.key.clone(),
            code: model.code.clone(),
            checkpoint: model.checkpoint.file.clone(),
        }
    }
}

/// Elements separated with the same settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MadeWith {
    #[serde(flatten)]
    pub inference: Inference,
    pub elements: Vec<String>,
}

/// What one of the two separations left behind, and what it measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeparateState {
    /// What the stems on disk were made for: a change throws them away.
    pub signature: String,
    /// The elements separated, by identifier or by channel name.
    pub elements: Vec<String>,
    /// What the models were asked to run them with, which the machines of a
    /// run and the runs of a job can differ in: the settings of the run that
    /// made each stem, not of the one that uses it. An element averaged from
    /// two passes made differently is in both.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub made_with: Vec<MadeWith>,
    /// The settings of an unfinished separation from before they were
    /// written down stem by stem: those of the stems it left. Gone once the
    /// separation is finished, its elements then being in `made_with`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unrecorded: Option<Inference>,
    /// BS.1770 loudness of the mix of voices, in LKFS; 0 = not measured,
    /// since a valid one is negative.
    pub lkfs: f64,
    /// Only for the dub: every channel is a copy of the centre, so one
    /// voice is placed rather than one per channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identical: Option<bool>,
}

impl SeparateState {
    /// What `element` was made with, by the job's own account.
    pub fn settings_of(&self, element: &str) -> Option<Inference> {
        self.made_with
            .iter()
            .find(|group| group.elements.iter().any(|e| e == element))
            .map(|group| group.inference)
            .or(self.unrecorded)
    }

    /// Whether what every element was made with is known.
    pub fn knows_its_settings(&self) -> bool {
        !self.elements.is_empty()
            && self.elements.iter().all(|e| {
                self.made_with
                    .iter()
                    .any(|group| group.elements.contains(e))
            })
    }
}

/// What the re-voiced master set is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MasterState {
    /// How many of the trailing waveforms are voices: `--overlay K`.
    pub voices: usize,
    /// What the voices were brought by before each one's share, in dB.
    pub gain_db: f64,
    pub frames: u64,
    /// Every waveform in the master set's order, relative to the job's
    /// directory so the job can move.
    pub inputs: Vec<PathBuf>,
    /// Samples of the levelled voices clipped to fit 24 bits.
    #[serde(default)]
    pub clipped: u64,
    /// What the duplicates' cancellation did, when it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicates: Option<crate::duplicates::Report>,
}

/// What one encoder wrote.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodeState {
    pub encoder: Encoder,
    /// The codec of an IAMF stream; absent for the other encoders, and from
    /// a manifest written when a run had one codec, whose options say it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<IamfCodec>,
    /// Relative to the job's directory: a raw TrueHD stream, or an `.mka`
    /// of one IAMF track.
    pub stream: PathBuf,
    /// The line worth reading without opening the encoder's log.
    pub summary: String,
    /// What harlettizer rounded the mixed elements to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<u32>,
    /// The options the encoder was handed, as
    /// [`Manifest::encoder_options`] gives them: what a later run compares
    /// its own with before it keeps the stream. Absent from a state
    /// written before a stream could be kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<String>,
    /// What the encoder found wrong with the stream, which was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outside: Option<Outside>,
}

/// What the extraction left on disk, so a later run can tell whether it is
/// still there and still whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractState {
    /// What the decoder called the original's scene.
    pub source_codec: String,
    /// The identifiers of the master set's waveforms, in its own order.
    pub elements: Vec<u32>,
    pub objects: usize,
    /// The names the dub's channels were written under.
    pub dub_channels: Vec<String>,
    /// Frames every file holds, at 48 kHz.
    pub frames: u64,
    /// Where both tracks' files begin on the film's clock, in seconds, for
    /// a run from a start point: the original's keyframe it was cut at.
    /// Absent, each track's file begins where the track does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub begin: Option<f64>,
}

impl ExtractState {
    pub fn elements(&self) -> &[u32] {
        &self.elements
    }
}

/// The batch size of a manifest that does not state one: the model's own,
/// which is what ran before 1 became the default of a new configuration.
const BATCH_BEFORE: u32 = 0;

/// What a manifest from before the settings were in it ran.
fn inference_before() -> Inference {
    Inference {
        batch_size: BATCH_BEFORE,
        ..Inference::msst()
    }
}

/// The settings as a manifest holds them, an older one without a batch size.
fn inference_of<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Inference, D::Error> {
    let mut written = serde_json::Map::deserialize(d)?;
    written
        .entry("batch_size")
        .or_insert_with(|| BATCH_BEFORE.into());
    serde_json::from_value(Value::Object(written)).map_err(D::Error::custom)
}

fn default_iamf_bitrate() -> u32 {
    DEFAULT_IAMF_BITRATE
}

/// A list written as its one element when it holds exactly one, and read
/// from either shape: what a run with one encoder left — one stream, one
/// track — is then the manifest it always was, and a manifest written
/// before a run could name several still reads.
mod one_or_many {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<T: Serialize, S: Serializer>(list: &[T], s: S) -> Result<S::Ok, S::Error> {
        match list {
            [one] => one.serialize(s),
            several => several.serialize(s),
        }
    }

    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<T>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Shape<T> {
            Several(Vec<T>),
            One(T),
        }
        Ok(match Shape::deserialize(d)? {
            Shape::Several(list) => list,
            Shape::One(one) => vec![one],
        })
    }
}

/// Every parameter of a run, and how far it got.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// The program and version that wrote it; the `OMNIFROG_TOOL` tag.
    pub tool: String,
    pub source: PathBuf,
    /// Size of the source when the job was made: a file replaced under the
    /// same name is not the same film.
    pub source_bytes: u64,
    pub duration: f64,
    pub original: TrackRef,
    pub dub: TrackRef,
    /// What the dub is called in the track's name, when it is not the one
    /// a run takes by itself ([`crate::tracks::dub_part`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dub_part: Option<String>,
    /// Only this many seconds were read, for a trial run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// Read from this point of the film, in seconds, rather than from its
    /// beginning: a trial of a scene. The run starts at the original's first
    /// keyframe at or after it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    pub model_original: ModelRef,
    pub model_dub: ModelRef,
    /// Which separations hand the models two elements at once. Absent from
    /// a manifest written before it existed, which ran every element alone.
    #[serde(default)]
    pub pairs: Pairs,
    /// What this run asks this machine to run the models with; what the
    /// stems were made with is in [`SeparateState::made_with`]. Absent from
    /// a manifest written before it existed, which ran MSST. The worker may still have fallen
    /// back to MSST for a model pymss cannot load, as its log says.
    #[serde(default = "inference_before", deserialize_with = "inference_of")]
    pub inference: Inference,
    /// What the run encodes with, a track for each: `"hz"` for one, as a
    /// manifest always said it, `["hz", "iamf"]` for several.
    #[serde(rename = "encoder")]
    pub encoders: Encoders,
    pub hz_opts: String,
    /// The elements Dee was asked for; absent, by the original's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dee_elements: Option<u32>,
    /// The options of `harlettizer ac3 --eac3 --joc`; absent from a
    /// manifest written before `joc` was an encoder, which never ran it.
    #[serde(default)]
    pub joc_opts: String,
    /// The options of `harlettizer dts`; absent in the same way.
    #[serde(default)]
    pub dts_opts: String,
    /// The options of `harlettizer iamf`; absent from a manifest written
    /// before IAMF could be asked for, which used none.
    #[serde(default)]
    pub iamf_opts: String,
    /// The IAMF codec, or both; absent from a manifest written before it
    /// could be chosen, which left harlettizer's FLAC.
    #[serde(rename = "iamf_codec", default)]
    pub iamf_codecs: IamfCodecs,
    /// Opus only, kilobits a second for each channel.
    #[serde(default = "default_iamf_bitrate")]
    pub iamf_bitrate: u32,
    /// FLAC only: the depth chosen by hand; absent, the original's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iamf_bits: Option<u32>,
    pub gain_db: f64,
    /// The dub's voices put on the original's clock and rid of the
    /// original's music and effects. Absent from a manifest written before
    /// it existed, which did neither.
    #[serde(default)]
    pub cancel_duplicates: bool,
    /// A full `.mkv` rather than an `.mka` of the new track alone.
    pub mkv: bool,
    /// Where the track is written; `None` is beside the source, where
    /// a player finds an `.mka` to load with the film.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<PathBuf>,
    /// How many steps of [`Step::ALL`] are done.
    pub done: u32,
    /// Seconds each finished step took, by its name.
    #[serde(default)]
    pub durations: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract: Option<ExtractState>,
    /// The dialogue taken out of the original's elements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separate_original: Option<SeparateState>,
    /// The dialogue taken out of the dub's channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separate_dub: Option<SeparateState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master: Option<MasterState>,
    /// The streams encoded so far, one for each encoder that is done, in
    /// the encoders' order once the step is.
    #[serde(
        rename = "encode",
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "one_or_many"
    )]
    pub encodes: Vec<EncodeState>,
    /// The files the remux wrote: an `.mka` for each track, or the one
    /// `.mkv` that carries them all.
    #[serde(
        rename = "output",
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "one_or_many"
    )]
    pub outputs: Vec<PathBuf>,
    /// The version of each of those names this run writes, where another's
    /// track keeps the name itself ([`crate::existing`]); empty is the names
    /// themselves. Decided by each run from the files that are there.
    #[serde(skip)]
    pub versions: Vec<u32>,
    /// Keys a later version wrote and this one does not know, kept so a
    /// job is not downgraded by being read.
    #[serde(flatten, default)]
    pub extra: BTreeMap<String, Value>,
}

impl EncodeState {
    /// The track whose stream this is.
    pub fn track(&self) -> Track {
        Track {
            encoder: self.encoder,
            codec: self.codec,
        }
    }
}

impl Manifest {
    /// The manifest of a fresh run.
    pub fn new(
        media: &Media,
        original: &AudioTrack,
        dub: &AudioTrack,
        models: (&Model, &Model),
        config: &Config,
    ) -> Self {
        Self {
            tool: format!("{NAME} {VERSION}"),
            source: media.path.clone(),
            source_bytes: fs::metadata(&media.path).map(|m| m.len()).unwrap_or(0),
            duration: media.duration,
            original: TrackRef::of(original),
            dub: TrackRef::of(dub),
            dub_part: crate::tracks::dub_part(media, dub),
            seconds: None,
            start: None,
            model_original: ModelRef::of(models.0),
            model_dub: ModelRef::of(models.1),
            pairs: config.pairs.effective(),
            inference: config.inference,
            encoders: config.encoders.clone(),
            hz_opts: config.hz_opts.clone(),
            dee_elements: config.dee_elements,
            joc_opts: config.joc_opts.clone(),
            dts_opts: config.dts_opts.clone(),
            iamf_opts: config.iamf_opts.clone(),
            iamf_codecs: config.iamf_codecs.clone(),
            iamf_bitrate: config.iamf_bitrate,
            iamf_bits: config.iamf_bits,
            gain_db: 0.0,
            cancel_duplicates: config.cancel_duplicates,
            mkv: false,
            done: 0,
            durations: BTreeMap::new(),
            extract: None,
            separate_original: None,
            separate_dub: None,
            master: None,
            encodes: Vec::new(),
            out_dir: None,
            outputs: Vec::new(),
            versions: Vec::new(),
            extra: BTreeMap::new(),
        }
    }

    /// The tracks this run writes, in the encoders' order.
    pub fn tracks(&self) -> Vec<Track> {
        Track::of(&self.encoders, &self.iamf_codecs, &self.iamf_opts)
    }

    /// The free options `track` is encoded with, of an IAMF: `iamf_opts`,
    /// and in a run of both codecs only what the track's takes of them.
    pub fn iamf_opts_of(&self, track: Track) -> String {
        track.iamf_opts(&self.iamf_codecs, &self.iamf_opts)
    }

    /// The options `track` is encoded with in this run: `hz_opts` for
    /// harlettizer's TrueHD, `joc_opts` for its E-AC-3, `dts_opts` for its
    /// DTS:X, the codec then `iamf_opts` for its IAMF in either mode. Dee
    /// takes none: the elements it was asked for stand in for them, so that
    /// changing them encodes again.
    pub fn encoder_options(&self, track: impl Into<Track>) -> String {
        let track = track.into();
        match track.encoder {
            Encoder::Hz => self.hz_opts.clone(),
            Encoder::Joc => self.joc_opts.clone(),
            Encoder::Dtsx => self.dts_opts.clone(),
            Encoder::Iamf | Encoder::IamfBed => track
                .codec
                .unwrap_or(self.iamf_codecs.first())
                .options(self.iamf_bitrate, self.iamf_bits, &self.iamf_opts_of(track)),
            Encoder::Dee => self
                .dee_elements
                .map(|elements| elements.to_string())
                .unwrap_or_default(),
        }
    }

    /// Whether the run reads a passage of the film alone, to be listened
    /// to. It is another job than the film's ([`Job::new`]).
    pub fn is_trial(&self) -> bool {
        self.seconds.is_some() || self.start.is_some()
    }

    /// What a trial puts in a name: its length and where it starts, exactly,
    /// so that two passages are two files, `trial-300s-from-1h02m03`. Empty
    /// for the whole film.
    pub(crate) fn trial_part(&self) -> String {
        if !self.is_trial() {
            return String::new();
        }
        let mut part = "trial".to_string();
        if let Some(seconds) = self.seconds {
            part += &format!("-{}s", undotted(seconds));
        }
        if let Some(start) = self.start {
            let whole = start as u64;
            let clock = format!("{}h{:02}m{:02}", whole / 3600, whole / 60 % 60, whole % 60);
            let text = undotted(start);
            let rest = text.find('_').map_or("", |at| &text[at..]);
            part += &format!("-from-{clock}{rest}");
        }
        part
    }

    /// When the original's first extracted sample plays on the film's clock:
    /// the keyframe a run from a start point was cut at, else the track's
    /// own start. What the new track is shifted by.
    pub fn original_begin(&self) -> f64 {
        self.extract
            .as_ref()
            .and_then(|e| e.begin)
            .unwrap_or(self.original.start)
    }

    /// The same for the dub: cut at the same instant as the original, or
    /// from its own start.
    pub fn dub_begin(&self) -> f64 {
        self.extract
            .as_ref()
            .and_then(|e| e.begin)
            .unwrap_or(self.dub.start)
    }

    /// The gain the dub's voices are brought to the original's dialogue by,
    /// with whatever the run asked for on top. `None` when either loudness
    /// is missing: the levelling is then left alone rather than guessed.
    pub fn voice_gain_db(&self) -> Option<f64> {
        let original = self.separate_original.as_ref()?.lkfs;
        let dub = self.separate_dub.as_ref()?.lkfs;
        (original < 0.0 && dub < 0.0).then_some(original - dub + self.gain_db)
    }

    /// What a previous run measured, kept when its parameters still hold:
    /// everything that is a result rather than an input. One place to
    /// extend whenever a step learns to record something.
    pub fn carry_over(&mut self, previous: &Manifest) {
        self.durations = previous.durations.clone();
        self.extract = previous.extract.clone();
        self.separate_original = previous.separate_original.clone();
        self.separate_dub = previous.separate_dub.clone();
        // A separation that does not say what it was made with is from a
        // version that had one setting for every machine: its own run's,
        // which this one's is about to replace. One that was interrupted
        // did not say which elements it finished either.
        for state in [&mut self.separate_original, &mut self.separate_dub]
            .into_iter()
            .flatten()
        {
            if !state.made_with.is_empty() {
                continue;
            }
            if state.elements.is_empty() {
                state.unrecorded.get_or_insert(previous.inference);
            } else {
                state.made_with = vec![MadeWith {
                    inference: previous.inference,
                    elements: state.elements.clone(),
                }];
            }
        }
        self.master = previous.master.clone();
        // A stream is kept for an encoder this run still names, handed the
        // options it was made with: adding IAMF to a job that has its
        // TrueHD encodes the IAMF alone, and a run stopped between two
        // encoders does not do the first again. The others' are this run's
        // to make.
        //
        // The state says what it was made with. One that does not is from
        // a version that encoded again whenever the step ran, and wrote
        // the run's new parameters beside the old state before it did: it
        // stands for its stream only if that job got past its encode.
        let encoded = previous.done >= Step::Encode.number();
        let tracks = self.tracks();
        self.encodes = previous
            .encodes
            .iter()
            .cloned()
            .map(|mut state| {
                // Recorded when a run had one codec: the one its options say.
                if state.encoder.is_iamf() && state.codec.is_none() {
                    let options = match &state.options {
                        Some(options) => options.clone(),
                        None => previous.encoder_options(state.encoder),
                    };
                    state.codec = Coded::of(&options).codec();
                }
                state
            })
            .filter(|state| tracks.contains(&state.track()))
            .filter_map(|state| {
                let options = self.encoder_options(state.track());
                let made_with = match &state.options {
                    Some(made_with) => made_with.clone(),
                    None if encoded => previous.encoder_options(state.track()),
                    None => return None,
                };
                // An earlier version recorded an overlay as rounded to the
                // original's depth where the stream is coded at a coarser one.
                let coded = match state.track() {
                    Track {
                        encoder: Encoder::Iamf,
                        codec: Some(IamfCodec::Flac | IamfCodec::Lpcm),
                    } => Coded::of(&options)
                        .bits
                        .or_else(|| crate::encode::coded_depth(&state.summary)),
                    _ => None,
                };
                same_options(&made_with, &options).then_some(EncodeState {
                    options: Some(options),
                    depth: state
                        .depth
                        .map(|depth| coded.map_or(depth, |coded| depth.min(coded))),
                    ..state
                })
            })
            .collect();
        // Other encoders, other tracks: what was written for them is not
        // what this run is to write, and nothing to compare it against.
        self.outputs = if previous.tracks() == tracks {
            previous.outputs.clone()
        } else {
            Vec::new()
        };
        self.done = previous.done;
        for (key, value) in &previous.extra {
            self.extra.entry(key.clone()).or_insert(value.clone());
        }
    }

    /// The first step this run has to do, given what a previous one left;
    /// `None` when there is nothing left to do.
    ///
    /// Two things decide it, and the earlier one wins: how far the previous
    /// run got, and the first step a changed parameter invalidates. So
    /// asking for another encoder on a job that only reached the extraction
    /// carries on at the separation, not at the encoding.
    pub fn resume_at(&self, previous: Option<&Manifest>) -> Option<Step> {
        let Some(previous) = previous else {
            return Some(Step::Extract);
        };
        let next = Step::ALL.get(previous.done as usize).copied();
        match (self.invalidated(previous), next) {
            (Some(changed), Some(next)) => Some(changed.min(next)),
            (Some(changed), None) => Some(changed),
            (None, next) => next,
        }
    }

    /// The first step a change of parameter makes stale, `None` when every
    /// parameter is the one the previous run used.
    ///
    /// A parameter belongs to exactly one step: change it and that step,
    /// with everything after it, is done again. Everything before it is
    /// untouched — which is the whole point, since separating a film is
    /// hours and re-extracting it is tens of gigabytes.
    fn invalidated(&self, previous: &Manifest) -> Option<Step> {
        // What was decoded, and out of what.
        if previous.source != self.source
            || previous.source_bytes != self.source_bytes
            || previous.original.index != self.original.index
            || previous.dub.index != self.dub.index
            || previous.seconds != self.seconds
            || previous.start != self.start
        {
            return Some(Step::Extract);
        }
        if previous.model_original != self.model_original
            || previous.pairs.original != self.pairs.original
        {
            return Some(Step::SeparateOriginal);
        }
        if previous.model_dub != self.model_dub
            || previous.pairs.dub != self.pairs.dub
            || previous.pairs.centre_twice != self.pairs.centre_twice
        {
            return Some(Step::SeparateDub);
        }
        if previous.gain_db != self.gain_db || previous.cancel_duplicates != self.cancel_duplicates
        {
            return Some(Step::Master);
        }
        // Only the options of the encoders in use: another encoder's are
        // not passed to anything, and changing them redoes nothing. The
        // step then encodes what [`Manifest::carry_over`] did not keep.
        let tracks = self.tracks();
        if previous.tracks() != tracks
            || tracks.iter().any(|track| {
                !same_options(
                    &previous.encoder_options(*track),
                    &self.encoder_options(*track),
                )
            })
        {
            return Some(Step::Encode);
        }
        if previous.mkv != self.mkv || previous.out_dir != self.out_dir {
            return Some(Step::Remux);
        }
        None
    }

    /// The codes of the two models, joined as the output's name joins them.
    pub fn model_codes(&self) -> String {
        [&self.model_original.code, &self.model_dub.code]
            .into_iter()
            .filter(|code| !code.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("-")
    }
}

/// A job on disk.
#[derive(Debug, Clone)]
pub struct Job {
    pub dir: PathBuf,
    pub manifest: Manifest,
}

/// The longest film name a job directory carries on Windows.
///
/// Python there cannot open a path past 260 characters unless long paths
/// were switched on in the registry, and the worker writes about sixty
/// below the job's directory (`2.separate\_stems_element\_msst_out\…`).
/// Release names run past a hundred characters, so on Windows the film part
/// of the directory is cut here; Rust itself, and so everything else in the
/// pipeline, has no such limit.
const WINDOWS_NAME: usize = 48;

/// `name` cut to `most` characters ([`cut`]).
fn short(name: &str, most: usize) -> String {
    if name.chars().count() <= most {
        return name.to_string();
    }
    let head: String = name.chars().take(most - HASH).collect();
    cut(name, &head)
}

/// `film` and `rest`, the film cut ([`cut`]) where both are more than `most`
/// bytes, which is what a file system counts.
fn fitted(film: &str, rest: &str, most: usize) -> String {
    let room = most.saturating_sub(rest.len());
    if film.len() <= room {
        return format!("{film}{rest}");
    }
    let mut head = room.saturating_sub(HASH);
    while !film.is_char_boundary(head) {
        head -= 1;
    }
    format!("{}{rest}", cut(film, &film[..head]))
}

/// How long the hash of [`cut`] is.
const HASH: usize = 9;

/// `head`, the beginning of `name`, with a hash of the whole of it where it
/// was cut, so two long names that start alike stay two. The hash is FNV-1a,
/// spelled out rather than taken from the standard library, whose hasher may
/// change between releases: a job has to find its directory again after an
/// upgrade.
pub(crate) fn cut(name: &str, head: &str) -> String {
    let mut hash: u32 = 0x811c_9dc5;
    for byte in name.bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    format!("{head}~{hash:08x}")
}

/// Every digit of `value`, `90_5`: a dot would end the output's one segment
/// after the film's name ([`Job::named`]).
fn undotted(value: f64) -> String {
    value.to_string().replace('.', "_")
}

/// `path` for the first version, `<name>-v2.mka` for the second, with the
/// film's part cut where the number leaves no room for it ([`fitted`]).
pub(crate) fn versioned(path: &Path, version: u32) -> PathBuf {
    if version <= 1 {
        return path.to_path_buf();
    }
    let part = |part: Option<&std::ffi::OsStr>| part.unwrap_or_default().display().to_string();
    let (stem, extension) = (part(path.file_stem()), part(path.extension()));
    let label = stem.rfind('.').unwrap_or(stem.len());
    let rest = format!("{}-v{version}.{extension}", &stem[label..]);
    path.with_file_name(fitted(&stem[..label], &rest, LONGEST_NAME))
}

impl Job {
    /// The job of a manifest: one directory per film under the working
    /// directory, `<film>.omnifrog`, and another for its trials,
    /// `<film>.omnifrog-trial`: a trial made while the film is halfway
    /// would otherwise start its separation over. Trials share theirs, so
    /// what a film can leave there is one of them. No film's name gives the
    /// one the ending of the other.
    ///
    /// The suffix is what keeps it this program's own. Another tool may
    /// name its jobs after the film alone, and a working directory shared
    /// with it would otherwise hand this program that tool's job — its
    /// manifest to overwrite and, at the end of a run, its directory to
    /// clean.
    pub fn new(config: &Config, manifest: Manifest) -> Self {
        Self {
            dir: Self::directory(config, &manifest.source, manifest.is_trial()),
            manifest,
        }
    }

    pub(crate) fn directory(config: &Config, source: &Path, trial: bool) -> PathBuf {
        let stem = source
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "film".to_string());
        let name = if cfg!(windows) {
            short(&text::ascii(&stem), WINDOWS_NAME)
        } else {
            text::ascii(&stem)
        };
        let ending = format!(".{}", crate::NAME);
        config.work_dir().join(match trial {
            true => fitted(&name, &format!("{ending}-trial"), 255),
            false => name + &ending,
        })
    }

    /// The master set of the original, its waveforms, and the dub's
    /// channels.
    pub fn extract_dir(&self) -> PathBuf {
        self.dir.join("1.extract")
    }

    /// The stems the separation writes.
    pub fn separate_dir(&self) -> PathBuf {
        self.dir.join("2.separate")
    }

    /// The re-voiced master set, the encoded stream and the tags.
    pub fn master_dir(&self) -> PathBuf {
        self.dir.join("3.master")
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.dir.join("manifest.json")
    }

    /// The runs' log ([`crate::runlog`]), while the job is kept.
    pub fn log_path(&self) -> PathBuf {
        self.dir.join(crate::runlog::FILE_NAME)
    }

    /// The film's name, which every output is named after.
    pub fn stem(&self) -> String {
        self.manifest
            .source
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "film".to_string())
    }

    /// What `track` puts in a name: its encoder's code, and for a lossy IAMF
    /// stream its bitrate, so it lands beside the lossless one of the same
    /// models rather than over it — by the codec it is really coded with,
    /// free options included. E-AC-3 says its own when it is not the usual
    /// one ([`rate_part`]), and so does a DTS its layout and its depth
    /// ([`dts_part`]). Dee says the elements it was asked for: left to the
    /// original's, they are not known before the extraction, and the name
    /// is.
    fn encoder_part(&self, track: Track) -> String {
        let encoder = track.encoder;
        let codec = match encoder {
            Encoder::Dtsx => return dts_part(&self.manifest.encoder_options(track)),
            Encoder::Dee => self
                .manifest
                .dee_elements
                .map(|elements| dee_clusters(elements as usize).to_string())
                .unwrap_or_default(),
            Encoder::Iamf | Encoder::IamfBed => {
                Coded::of(&self.manifest.encoder_options(track)).name_part()
            }
            Encoder::Joc => rate_part(&self.manifest.encoder_options(track)),
            _ => String::new(),
        };
        [encoder.code(), &codec]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join("-")
    }

    /// `<film>.Omnifrog-<code>-<code>-<encoders>.<extension>`, after the
    /// encoders a dub that is not the usual one ([`Manifest::dub_part`]) and
    /// a trial's passage ([`Manifest::trial_part`]).
    ///
    /// One dotted segment after the film's name, never two: a tool that
    /// pairs the track with its film takes everything before the *last*
    /// dot of the name, and a film's own name is full of dots.
    /// `Some.Film.Omnifrog.uhav.mka` would make it believe in a film called
    /// `Some.Film.Omnifrog`.
    ///
    /// The dub and the passage make the name longer than that of the film's
    /// usual track: the film's part of it is cut where the two would not
    /// fit, which a run would find out once all is encoded.
    fn named(&self, encoders: &str) -> String {
        let label = [
            "Omnifrog",
            &self.manifest.model_codes(),
            encoders,
            self.manifest.dub_part.as_deref().unwrap_or(""),
            &self.manifest.trial_part(),
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");
        let extension = if self.manifest.mkv { "mkv" } else { "mka" };
        let rest = format!(".{label}.{extension}");
        match self.manifest.is_trial() || self.manifest.dub_part.is_some() {
            true => fitted(&self.stem(), &rest, LONGEST_NAME),
            false => self.stem() + &rest,
        }
    }

    /// The files a run writes, by name. An `.mka` holds one track, so
    /// there is one for each track, in their order:
    /// `<film>.Omnifrog-<codes>-hz.mka`, `<film>.Omnifrog-<codes>-iamf.mka`.
    /// The `.mkv` is the whole film, written once with every track in it
    /// and named for them all: `<film>.Omnifrog-<codes>-hz+iamf.mkv`.
    pub fn output_names(&self) -> Vec<String> {
        let parts: Vec<String> = self
            .manifest
            .tracks()
            .into_iter()
            .map(|track| self.encoder_part(track))
            .collect();
        if self.manifest.mkv {
            vec![self.named(&parts.join("+"))]
        } else {
            parts.iter().map(|part| self.named(part)).collect()
        }
    }

    /// Where the tracks go: the directory asked for, else beside the
    /// source — which is where a player looks for a film's `.mka`.
    pub fn outputs(&self) -> Vec<PathBuf> {
        let dir = match &self.manifest.out_dir {
            Some(dir) => dir.clone(),
            None => self
                .manifest
                .source
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_default(),
        };
        let versions = self.manifest.versions.iter().copied();
        self.output_names()
            .into_iter()
            .zip(versions.chain(std::iter::repeat(1)))
            .map(|(name, version)| versioned(&dir.join(name), version))
            .collect()
    }

    /// The job for this run alone, until what is returned is dropped: another
    /// would write the same files and clean them away. The lock is beside the
    /// directory, `.omnifrog~<hash>.lock`, and stays there as the
    /// separation's does ([`crate::worker::Lock`]).
    pub(crate) fn alone(&self) -> Result<fs::File> {
        let work = self.dir.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(work).map_err(|e| Error::io(work, e))?;
        let name = self.dir.file_name().unwrap_or_default().to_string_lossy();
        // `Film` and `film` are one directory on Windows.
        let path = work.join(format!(".{}.lock", cut(&name.to_lowercase(), crate::NAME)));
        crate::worker::hold(&path, "another run is at work on this film")
    }

    /// Remove what this program put in the job's directory, and the
    /// directory once it is empty. Only its own entries, by name: whatever
    /// else is in there is not this program's to delete.
    pub fn clean(&self) -> Result<()> {
        for dir in [self.extract_dir(), self.separate_dir(), self.master_dir()] {
            if dir.is_dir() {
                fs::remove_dir_all(&dir).map_err(|e| Error::io(&dir, e))?;
            }
        }
        // The log is not one of them: `pipeline::run` takes it away once it
        // is beside the track, and leaves it here when it could not be.
        for file in [
            self.manifest_path(),
            self.manifest_path().with_extension("json.tmp"),
        ] {
            if file.is_file() {
                fs::remove_file(&file).map_err(|e| Error::io(&file, e))?;
            }
        }
        // Not `remove_dir_all`: a directory with anything left in it stays.
        let _ = fs::remove_dir(&self.dir);
        Ok(())
    }

    /// The number of the last step the job in `dir` finished, 0 when none
    /// or when its manifest cannot be read. It touches nothing, for a job
    /// whose turn has not come.
    pub(crate) fn left_at(dir: &Path) -> u32 {
        Self::left(dir).map_or(0, |manifest| manifest.done)
    }

    /// What the last run left in `dir`, if it can be read; it too touches
    /// nothing.
    pub(crate) fn left(dir: &Path) -> Option<Manifest> {
        let text = fs::read_to_string(dir.join("manifest.json")).ok()?;
        serde_json::from_str(&text).ok()
    }

    /// The manifest a previous run left, or `None`. An unreadable one is
    /// moved aside and reported rather than silently overwritten.
    pub fn previous(&self) -> (Option<Manifest>, Option<String>) {
        let path = self.manifest_path();
        if !path.is_file() {
            return (None, None);
        }
        match fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|text| serde_json::from_str::<Manifest>(&text).map_err(|e| e.to_string()))
        {
            Ok(manifest) => (Some(manifest), None),
            Err(detail) => {
                let aside = path.with_extension("json.unreadable");
                let _ = fs::rename(&path, &aside);
                (
                    None,
                    Some(format!(
                        "{}: {detail} — moved to {}, the job starts over",
                        path.display(),
                        aside.display()
                    )),
                )
            }
        }
    }

    /// Write the manifest: a temporary file and a rename, so an
    /// interruption never leaves half of one.
    pub fn save(&self) -> Result<()> {
        fs::create_dir_all(&self.dir).map_err(|e| Error::io(&self.dir, e))?;
        let path = self.manifest_path();
        let temporary = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(&self.manifest)
            .map_err(|e| Error::msg(format!("writing the manifest: {e}")))?;
        fs::write(&temporary, text).map_err(|e| Error::io(&temporary, e))?;
        fs::rename(&temporary, &path).map_err(|e| Error::io(&path, e))
    }

    /// Note that a step is done and how long it took, and write the
    /// manifest.
    pub fn finished(&mut self, step: Step, seconds: f64) -> Result<()> {
        self.manifest.done = self.manifest.done.max(step.number());
        self.manifest
            .durations
            .insert(format!("{}", step.number()), seconds);
        self.save()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A finished job's manifest, for the tests of any module.
    pub(crate) fn manifest() -> Manifest {
        Manifest {
            tool: "omnifrog 0.1.0".into(),
            source: "/films/Some.Film.mkv".into(),
            source_bytes: 27_396_390_575,
            duration: 6281.417,
            original: TrackRef {
                index: 1,
                stream: 1,
                codec: "DTS".into(),
                channels: 8,
                language: Some("chi".into()),
                title: None,
                spatial: Some("DTS:X-7.1.4+5".into()),
                start: 2.0,
            },
            dub: TrackRef {
                index: 4,
                stream: 4,
                codec: "DTS".into(),
                channels: 6,
                language: Some("fre".into()),
                title: None,
                spatial: None,
                start: 2.0,
            },
            dub_part: None,
            seconds: None,
            start: None,
            model_original: ModelRef {
                key: "uhav".into(),
                code: "uhav".into(),
                checkpoint: "bs_roformer_voc_hyperacev2.ckpt".into(),
            },
            model_dub: ModelRef {
                key: "ubb7".into(),
                code: "ubb7".into(),
                checkpoint: "big_beta7.ckpt".into(),
            },
            pairs: Pairs::default(),
            inference: Inference::default(),
            encoders: Encoder::Hz.into(),
            hz_opts: "--presentations".into(),
            dee_elements: None,
            joc_opts: "--bitrate 768".into(),
            dts_opts: String::new(),
            iamf_opts: String::new(),
            iamf_codecs: IamfCodec::Flac.into(),
            iamf_bitrate: DEFAULT_IAMF_BITRATE,
            iamf_bits: None,
            gain_db: 0.0,
            cancel_duplicates: true,
            mkv: false,
            done: 6,
            durations: BTreeMap::new(),
            extract: None,
            separate_original: None,
            separate_dub: None,
            master: None,
            encodes: Vec::new(),
            out_dir: None,
            outputs: Vec::new(),
            versions: Vec::new(),
            extra: BTreeMap::new(),
        }
    }

    fn separated(lkfs: f64) -> SeparateState {
        SeparateState {
            signature: "sig".into(),
            elements: vec!["10".into()],
            made_with: Vec::new(),
            unrecorded: None,
            lkfs,
            identical: None,
        }
    }

    #[test]
    fn the_levelling_gain_is_the_difference_of_the_two_loudnesses() {
        let mut m = manifest();
        m.separate_original = Some(separated(-27.0));
        m.separate_dub = Some(separated(-24.0));
        assert_eq!(m.voice_gain_db(), Some(-3.0));
        // What the run asked for on top.
        m.gain_db = 1.5;
        assert_eq!(m.voice_gain_db(), Some(-1.5));
    }

    #[test]
    fn an_unmeasured_loudness_leaves_the_levelling_alone() {
        let mut m = manifest();
        m.separate_original = Some(separated(0.0));
        m.separate_dub = Some(separated(-24.0));
        assert_eq!(m.voice_gain_db(), None);
        m.separate_dub = None;
        assert_eq!(m.voice_gain_db(), None);
    }

    #[test]
    fn a_finished_job_with_the_same_parameters_has_nothing_left_to_do() {
        assert_eq!(manifest().resume_at(Some(&manifest())), None);
    }

    #[test]
    fn switching_the_duplicates_redoes_the_master_set() {
        let mut off = manifest();
        off.cancel_duplicates = false;
        assert_eq!(manifest().resume_at(Some(&off)), Some(Step::Master));
        // A job from before the switch cancelled nothing.
        let json = serde_json::to_string(&manifest()).unwrap();
        let old: Manifest =
            serde_json::from_str(&json.replace("\"cancel_duplicates\":true,", "")).unwrap();
        assert!(!old.cancel_duplicates);
        assert_eq!(manifest().resume_at(Some(&old)), Some(Step::Master));
    }

    #[test]
    fn an_unfinished_job_carries_on_where_it_stopped() {
        let mut half = manifest();
        half.done = 1;
        assert_eq!(
            manifest().resume_at(Some(&half)),
            Some(Step::SeparateOriginal)
        );
    }

    #[test]
    fn a_first_run_starts_at_the_beginning() {
        assert_eq!(manifest().resume_at(None), Some(Step::Extract));
    }

    #[test]
    fn a_model_change_does_not_re_extract_the_film() {
        let previous = manifest();
        let mut current = manifest();
        current.model_dub.key = "ulin".into();
        current.model_dub.checkpoint = "unwa_large.ckpt".into();
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::SeparateDub));
        let mut current = manifest();
        current.model_original.checkpoint = "other.ckpt".into();
        assert_eq!(
            current.resume_at(Some(&previous)),
            Some(Step::SeparateOriginal)
        );
    }

    #[test]
    fn another_track_or_another_file_re_extracts() {
        let previous = manifest();
        for change in [
            |m: &mut Manifest| m.dub.index = 3,
            |m: &mut Manifest| m.original.index = 2,
            |m: &mut Manifest| m.source = "/films/Other.mkv".into(),
            |m: &mut Manifest| m.source_bytes += 1,
            |m: &mut Manifest| m.seconds = Some(120.0),
        ] {
            let mut current = manifest();
            change(&mut current);
            assert_eq!(current.resume_at(Some(&previous)), Some(Step::Extract));
        }
    }

    #[test]
    fn the_pairs_send_back_only_the_separation_they_change() {
        let previous = manifest();
        let mut current = manifest();
        current.pairs.original = true;
        assert_eq!(
            current.resume_at(Some(&previous)),
            Some(Step::SeparateOriginal)
        );
        let mut current = manifest();
        current.pairs.dub = true;
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::SeparateDub));
        let mut current = manifest();
        current.pairs = Pairs::ALL;
        let mut before = manifest();
        before.pairs = Pairs {
            centre_twice: false,
            ..Pairs::ALL
        };
        assert_eq!(current.resume_at(Some(&before)), Some(Step::SeparateDub));
    }

    /// The stems a run finds made keep the settings they were made with,
    /// whatever this one would have made them with.
    #[test]
    fn stems_kept_keep_their_settings() {
        let batch = |batch_size| Inference {
            batch_size,
            ..Inference::default()
        };
        let made_with = |batch_size, elements: &[&str]| MadeWith {
            inference: batch(batch_size),
            elements: elements.iter().map(|e| e.to_string()).collect(),
        };
        let mut previous = manifest();
        previous.inference = batch(4);
        let recorded = SeparateState {
            made_with: vec![made_with(8, &["10"])],
            ..separated(-27.0)
        };
        previous.separate_original = Some(recorded.clone());
        // One from before they were recorded: that run's own settings.
        previous.separate_dub = Some(separated(-20.0));
        let text = serde_json::to_string(&previous).unwrap();
        let previous: Manifest = serde_json::from_str(&text).unwrap();
        assert_eq!(previous.separate_original, Some(recorded.clone()));

        let mut next = manifest();
        next.inference = batch(1);
        assert_eq!(next.resume_at(Some(&previous)), None);
        next.carry_over(&previous);
        assert_eq!(next.separate_original, Some(recorded));
        let dub = next.separate_dub.unwrap();
        assert_eq!(dub.made_with, [made_with(4, &["10"])]);
        assert!(dub.knows_its_settings());
        assert!(!separated(-20.0).knows_its_settings());
    }

    /// A manifest that states no batch size ran the model's own, whatever a
    /// new configuration starts from: its stems are said to be made so,
    /// finished or not.
    #[test]
    fn a_manifest_without_a_batch_size_ran_the_model_s_own() {
        let mut old = manifest();
        old.separate_original = Some(separated(-27.0));
        old.separate_dub = Some(SeparateState {
            elements: Vec::new(),
            ..separated(0.0)
        });
        let old = serde_json::to_value(old).unwrap();
        let read = |edit: &dyn Fn(&mut serde_json::Map<String, Value>)| -> Manifest {
            let mut value = old.clone();
            edit(value.as_object_mut().unwrap());
            serde_json::from_str(&value.to_string()).unwrap()
        };
        let none = read(&|manifest| {
            manifest.remove("inference");
        });
        let without = read(&|manifest| {
            manifest.insert(
                "inference".into(),
                serde_json::json!({"engine": "pymss", "overlap": 35}),
            );
        });
        let stated = read(&|_| {});
        let model_s_own = |inference| Inference {
            batch_size: 0,
            ..inference
        };
        let pymss = Inference {
            overlap: 35,
            ..Inference::default()
        };
        for (previous, expected) in [
            (none, model_s_own(Inference::msst())),
            (without, model_s_own(pymss)),
            (stated, Inference::default()),
        ] {
            assert_eq!(previous.inference, expected);
            let mut next = manifest();
            next.carry_over(&previous);
            let original = next.separate_original.unwrap();
            assert_eq!(original.settings_of("10"), Some(expected));
            assert_eq!(next.separate_dub.unwrap().unrecorded, Some(expected));
        }
    }

    #[test]
    fn a_manifest_from_before_the_pairs_ran_every_element_alone() {
        let mut value = serde_json::to_value(manifest()).unwrap();
        value.as_object_mut().unwrap().remove("pairs");
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(read.pairs, Pairs::default());
        assert_eq!(read.resume_at(Some(&manifest())), None);
    }

    #[test]
    fn the_encoder_and_the_container_are_the_last_two_steps() {
        let previous = manifest();
        let mut current = manifest();
        current.encoders = Encoder::Dee.into();
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        let mut current = manifest();
        current.hz_opts = String::new();
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        let mut current = manifest();
        current.mkv = true;
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Remux));
        let mut current = manifest();
        current.out_dir = Some("/elsewhere".into());
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Remux));
    }

    #[test]
    fn only_the_options_of_the_encoder_in_use_redo_the_encode() {
        let mut previous = manifest();
        previous.encoders = Encoder::Iamf.into();
        let mut current = previous.clone();
        current.iamf_opts = "--codec opus".into();
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        // harlettizer's TrueHD options are nothing to an IAMF encode...
        let mut current = previous.clone();
        current.hz_opts = "--presentations --overlay-cost 0".into();
        assert_eq!(current.resume_at(Some(&previous)), None);
        // ...nor IAMF's to a TrueHD one, nor either to Dee.
        let mut current = manifest();
        current.iamf_opts = "--objects".into();
        assert_eq!(current.resume_at(Some(&manifest())), None);
        let mut dee = manifest();
        dee.encoders = Encoder::Dee.into();
        let mut current = dee.clone();
        current.hz_opts = String::new();
        current.iamf_opts = "--objects".into();
        assert_eq!(current.resume_at(Some(&dee)), None);
        // Going from TrueHD to IAMF is an encode again, the separation kept.
        let mut current = manifest();
        current.encoders = Encoder::Iamf.into();
        assert_eq!(current.resume_at(Some(&manifest())), Some(Step::Encode));
    }

    #[test]
    fn changing_the_iamf_mode_redoes_the_encode() {
        let mut previous = manifest();
        previous.encoders = Encoder::Iamf.into();
        previous.iamf_opts = "--codec opus".into();
        let mut current = previous.clone();
        current.encoders = Encoder::IamfBed.into();
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        assert_eq!(previous.resume_at(Some(&current)), Some(Step::Encode));
        // Both modes are handed the same options, and those alone.
        assert_eq!(current.encoder_options(Encoder::IamfBed), "--codec opus");
        let mut bed = current.clone();
        bed.iamf_opts = "--codec flac".into();
        assert_eq!(bed.resume_at(Some(&current)), Some(Step::Encode));
        let mut bed = current.clone();
        bed.hz_opts = "--overlay-cost 0".into();
        assert_eq!(bed.resume_at(Some(&current)), None);
    }

    #[test]
    fn the_iamf_codec_is_an_encode_option() {
        let mut previous = manifest();
        previous.encoders = Encoder::Iamf.into();
        assert_eq!(previous.encoder_options(Encoder::Iamf), "");
        let mut current = previous.clone();
        current.iamf_codecs = IamfCodec::Opus.into();
        assert_eq!(
            current.encoder_options(Encoder::Iamf),
            "--codec opus --bitrate 64"
        );
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        let mut lower = current.clone();
        lower.iamf_bitrate = 32;
        assert_eq!(lower.resume_at(Some(&current)), Some(Step::Encode));
        // The bitrate means nothing to FLAC, nor the codec to TrueHD.
        let mut flac = previous.clone();
        flac.iamf_bitrate = 32;
        assert_eq!(flac.resume_at(Some(&previous)), None);
        let mut truehd = manifest();
        truehd.iamf_codecs = IamfCodec::Opus.into();
        assert_eq!(truehd.resume_at(Some(&manifest())), None);
    }

    #[test]
    fn a_second_iamf_codec_keeps_the_stream_of_the_first() {
        let mut previous = manifest();
        previous.encoders = "hz,iamf".parse().unwrap();
        previous.encodes = vec![
            encoded(Encoder::Hz, "3.master/vf.thd"),
            EncodeState {
                // As a run recorded it when it had one codec.
                codec: None,
                ..encoded(Encoder::Iamf, "3.master/vf.mka")
            },
        ];
        let mut both = previous.clone();
        both.iamf_codecs = "flac,opus".parse().unwrap();
        assert_eq!(both.resume_at(Some(&previous)), Some(Step::Encode));
        both.carry_over(&previous);
        assert_eq!(
            both.encodes,
            [
                encoded(Encoder::Hz, "3.master/vf.thd"),
                encoded(Encoder::Iamf, "3.master/vf.mka")
            ]
        );
        assert_eq!(
            Job::new(&Config::default(), both.clone()).output_names(),
            [
                "Some.Film.Omnifrog-uhav-ubb7-hz.mka",
                "Some.Film.Omnifrog-uhav-ubb7-iamf.mka",
                "Some.Film.Omnifrog-uhav-ubb7-iamf-opus64.mka"
            ]
        );
        // Another Opus rate leaves the FLAC as it is.
        let opus = EncodeState {
            codec: Some(IamfCodec::Opus),
            ..encoded(Encoder::Iamf, "3.master/vf-opus.mka")
        };
        both.encodes.push(opus);
        let mut lower = both.clone();
        lower.iamf_bitrate = 32;
        assert_eq!(lower.resume_at(Some(&both)), Some(Step::Encode));
        lower.carry_over(&both);
        assert_eq!(lower.encodes, both.encodes[..2]);
    }

    /// A stream kept from a version that recorded the original's depth says
    /// the one it is coded at, when that is coarser and known.
    #[test]
    fn a_kept_iamf_records_no_finer_depth_than_it_is_coded_at() {
        let flac = "11 objects; FLAC 16-bit; -27.4 LKFS";
        for (encoder, bits, free, summary, expected) in [
            (Encoder::Iamf, Some(16), "", "", 16),
            (Encoder::Iamf, None, "", flac, 16),
            (Encoder::Iamf, None, "--codec lpcm --bits 16", "", 16),
            (Encoder::Iamf, Some(24), "", "", 20),
            // Nothing says what it was coded at.
            (Encoder::Iamf, None, "", "", 20),
            (Encoder::Iamf, None, "--codec opus", "", 20),
            (Encoder::Hz, Some(16), "", "", 20),
        ] {
            let mut previous = manifest();
            previous.encoders = encoder.into();
            previous.iamf_bits = bits;
            previous.iamf_opts = free.into();
            previous.encodes = vec![EncodeState {
                codec: None,
                summary: summary.into(),
                depth: Some(20),
                options: Some(previous.encoder_options(previous.tracks()[0])),
                ..encoded(encoder, "3.master/vf")
            }];
            let mut current = previous.clone();
            current.carry_over(&previous);
            assert_eq!(
                current.encodes[0].depth,
                Some(expected),
                "{encoder:?} {bits:?} {free} {summary}"
            );
        }
    }

    /// The words of the options are what a stream was made with, not their
    /// spacing or quotes, which taking an option out of them may change.
    #[test]
    fn options_written_another_way_encode_nothing_again() {
        for free in [
            "--positions   polar",
            "--headphones 'binaural' --positions \"polar\"",
        ] {
            let mut previous = manifest();
            previous.done = Step::Remux.number();
            previous.encoders = Encoder::Iamf.into();
            previous.iamf_codecs = "flac,opus".parse().unwrap();
            previous.iamf_opts = free.into();
            previous.encodes = previous
                .tracks()
                .into_iter()
                .map(|track| EncodeState {
                    codec: track.codec,
                    options: Some(previous.encoder_options(track)),
                    ..encoded(track.encoder, "3.master/vf")
                })
                .collect();
            let kept = |added: &str| {
                let mut current = previous.clone();
                current.iamf_opts = format!("{free}{added}");
                let from = current.resume_at(Some(&previous));
                current.carry_over(&previous);
                let codecs: Vec<_> = current.encodes.iter().filter_map(|e| e.codec).collect();
                (from, codecs)
            };
            let both = vec![IamfCodec::Flac, IamfCodec::Opus];
            assert_eq!(kept("  "), (None, both));
            let encode = Some(Step::Encode);
            assert_eq!(kept(" --opus-batch 4"), (encode, vec![IamfCodec::Flac]));
            assert_eq!(kept(" --frame-size 4096"), (encode, vec![IamfCodec::Opus]));
            assert_eq!(kept(" --other"), (encode, vec![]));
        }
    }

    #[test]
    fn a_lossy_track_at_another_rate_has_a_name_of_its_own() {
        let mut m = manifest();
        m.encoders = "joc".parse().unwrap();
        let names = |m: &Manifest| Job::new(&Config::default(), m.clone()).output_names();
        assert_eq!(names(&m), ["Some.Film.Omnifrog-uhav-ubb7-joc.mka"]);
        m.joc_opts = "--bitrate 640".into();
        assert_eq!(names(&m), ["Some.Film.Omnifrog-uhav-ubb7-joc-640.mka"]);
        // The encoder's own rate is 448, and its track not the 768 one.
        for options in ["", "--dialnorm -27"] {
            m.joc_opts = options.into();
            assert_eq!(names(&m), ["Some.Film.Omnifrog-uhav-ubb7-joc-448.mka"]);
        }
    }

    #[test]
    fn other_elements_for_dee_encode_again() {
        let mut previous = manifest();
        previous.encoders = Encoder::Dee.into();
        let mut current = previous.clone();
        current.dee_elements = Some(14);
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        // Not when Dee is not asked for.
        previous.encoders = Encoder::Hz.into();
        current.encoders = Encoder::Hz.into();
        assert_eq!(current.resume_at(Some(&previous)), None);
    }

    #[test]
    fn a_manifest_from_before_the_iamf_codec_was_flac() {
        let mut value = serde_json::to_value(manifest()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("iamf_codec");
        object.remove("iamf_bitrate");
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(read.iamf_codecs, IamfCodec::Flac.into());
        assert_eq!(read.iamf_bitrate, DEFAULT_IAMF_BITRATE);
        assert_eq!(read.resume_at(Some(&manifest())), None);
    }

    #[test]
    fn a_start_point_is_an_extraction_again() {
        let previous = manifest();
        let mut current = manifest();
        current.start = Some(779.0);
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Extract));
        let mut later = current.clone();
        later.start = Some(800.0);
        assert_eq!(later.resume_at(Some(&current)), Some(Step::Extract));
        assert_eq!(current.resume_at(Some(&current.clone())), None);
        // A manifest from before it read from the beginning.
        let mut value = serde_json::to_value(manifest()).unwrap();
        value.as_object_mut().unwrap().remove("start");
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(read.start, None);
        assert_eq!(read.resume_at(Some(&manifest())), None);
    }

    #[test]
    fn both_tracks_begin_at_the_cut_of_a_run_from_a_start_point() {
        let mut m = manifest();
        m.original.start = 0.084;
        m.dub.start = 0.094;
        m.extract = Some(ExtractState {
            source_codec: "TrueHD".into(),
            elements: vec![1],
            objects: 0,
            dub_channels: vec!["L".into()],
            frames: 48_000,
            begin: None,
        });
        assert_eq!(m.original_begin(), 0.084);
        assert_eq!(m.dub_begin(), 0.094);
        m.extract.as_mut().unwrap().begin = Some(60.046);
        assert_eq!(m.original_begin(), 60.046);
        assert_eq!(m.dub_begin(), 60.046);
    }

    #[test]
    fn a_hand_chosen_flac_depth_redoes_the_encode_and_the_sources_does_not_show() {
        let mut previous = manifest();
        previous.encoders = Encoder::Iamf.into();
        let mut current = previous.clone();
        current.iamf_bits = Some(16);
        assert_eq!(current.encoder_options(Encoder::Iamf), "--bits 16");
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        // Opus has no depth: a depth chosen for FLAC is nothing to it.
        let mut opus = previous.clone();
        opus.iamf_codecs = IamfCodec::Opus.into();
        let mut opus16 = opus.clone();
        opus16.iamf_bits = Some(16);
        assert_eq!(opus16.resume_at(Some(&opus)), None);
    }

    #[test]
    fn a_manifest_from_before_iamf_used_no_iamf_options() {
        let mut value = serde_json::to_value(manifest()).unwrap();
        value.as_object_mut().unwrap().remove("iamf_opts");
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(read.iamf_opts, "");
        assert_eq!(read.resume_at(Some(&manifest())), None);
    }

    #[test]
    fn a_job_is_held_however_its_film_is_capitalized() {
        let work = std::env::temp_dir().join(format!("omnifrog-alone-{}", std::process::id()));
        let _ = fs::remove_dir_all(&work);
        let config = Config {
            work_dir: Some(work.clone()),
            ..Config::default()
        };
        let film = |name: &str| {
            let mut m = manifest();
            m.source = name.into();
            Job::new(&config, m)
        };
        let held = film("Film.mkv").alone().unwrap();
        let refused = film("film.mkv").alone().unwrap_err().to_string();
        assert!(refused.contains("another run is at work"), "{refused}");
        film("Another.mkv").alone().unwrap();
        drop(held);
        film("film.mkv").alone().unwrap();
        let _ = fs::remove_dir_all(&work);
    }

    #[test]
    fn cleaning_a_job_leaves_what_is_not_its_own() {
        let work = std::env::temp_dir().join(format!("omnifrog-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&work);
        let config = Config {
            work_dir: Some(work.clone()),
            ..Config::default()
        };
        let job = Job::new(&config, manifest());
        fs::create_dir_all(job.separate_dir()).unwrap();
        fs::write(job.separate_dir().join("sons_10.wav"), b"x").unwrap();
        job.save().unwrap();
        fs::write(job.dir.join("notes.txt"), b"mine").unwrap();
        job.clean().unwrap();
        assert!(!job.separate_dir().exists());
        assert!(!job.manifest_path().exists());
        // Somebody else's file keeps the directory.
        assert!(job.dir.join("notes.txt").is_file());
        fs::remove_file(job.dir.join("notes.txt")).unwrap();
        job.clean().unwrap();
        assert!(!job.dir.exists());
        let _ = fs::remove_dir_all(&work);
    }

    #[test]
    fn a_change_late_in_the_run_does_not_skip_what_was_never_done() {
        // The job only got as far as the extraction; asking for another
        // encoder carries on at the separation, not at the encoding.
        let mut previous = manifest();
        previous.done = 1;
        let mut current = manifest();
        current.encoders = Encoder::Dee.into();
        assert_eq!(
            current.resume_at(Some(&previous)),
            Some(Step::SeparateOriginal)
        );
    }

    /// A stream of `encoder`'s, made with the options [`manifest`] gives
    /// that encoder.
    fn encoded(encoder: Encoder, stream: &str) -> EncodeState {
        EncodeState {
            encoder,
            codec: encoder.is_iamf().then_some(IamfCodec::Flac),
            stream: stream.into(),
            summary: String::new(),
            depth: None,
            options: Some(manifest().encoder_options(encoder)),
            outside: None,
        }
    }

    #[test]
    fn a_stream_recorded_without_its_options_is_kept_only_past_the_encode() {
        // What the version before streams were kept left: the state of an
        // earlier encode, and beside it the parameters of a later run that
        // was stopped before or during its own.
        let legacy = EncodeState {
            options: None,
            ..encoded(Encoder::Hz, "3.master/vf.thd")
        };
        let mut previous = manifest();
        previous.encodes = vec![legacy.clone()];
        previous.done = Step::Master.number();
        let mut current = manifest();
        current.carry_over(&previous);
        assert_eq!(current.encodes, []);
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        // Past its encode the state is the stream's, and from here on it
        // says so itself: another format is asked for, and it is kept
        // through a run that stops before the step ends.
        previous.done = Step::Remux.number();
        let mut current = manifest();
        current.encoders = "hz,iamf".parse().unwrap();
        current.carry_over(&previous);
        assert_eq!(current.encodes, [encoded(Encoder::Hz, "3.master/vf.thd")]);
        let mut stopped = current.clone();
        stopped.done = Step::Master.number();
        let mut next = stopped.clone();
        next.encodes.clear();
        next.carry_over(&stopped);
        assert_eq!(next.encodes, [encoded(Encoder::Hz, "3.master/vf.thd")]);
        // What a state says it was made with decides, not the manifest it
        // sits in.
        let mut other = previous.clone();
        other.encodes = vec![EncodeState {
            options: Some("--overlay-cost 0".into()),
            ..legacy
        }];
        let mut current = manifest();
        current.carry_over(&other);
        assert_eq!(current.encodes, []);
    }

    #[test]
    fn a_dts_layout_of_the_users_is_named_for_what_it_is() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let mut m = manifest();
        m.encoders = "hz,dtsx".parse().unwrap();
        m.dts_opts = "--layout 5.1".into();
        assert_eq!(
            Job::new(&config, m.clone()).output_names(),
            [
                "Some.Film.Omnifrog-uhav-ubb7-hz.mka",
                "Some.Film.Omnifrog-uhav-ubb7-dts-51.mka"
            ]
        );
        m.mkv = true;
        assert_eq!(
            Job::new(&config, m).output_names(),
            ["Some.Film.Omnifrog-uhav-ubb7-hz+dts-51.mkv"]
        );
    }

    /// The setting a stream is really made with is in its name when it is
    /// not the usual one, wherever it was said, and the names of the usual
    /// ones are what they always were.
    #[test]
    fn a_setting_that_is_not_the_usual_one_is_in_the_name() {
        let name = |encoder: Encoder, m: &mut Manifest| {
            m.encoders = encoder.into();
            let names = Job::new(&Config::default(), m.clone()).output_names();
            let [name] = names.as_slice() else {
                panic!("{names:?}")
            };
            // One dotted segment after the film's name, whatever is in it.
            let label = name.strip_prefix("Some.Film.Omnifrog-uhav-ubb7-").unwrap();
            let label = label.strip_suffix(".mka").unwrap();
            assert!(!label.contains('.'), "{label}");
            label.to_string()
        };
        for (options, expected) in [
            ("", "dtsx"),
            ("--adpcm", "dtsx"),
            ("--layout 7.1.4", "dtsx"),
            ("--layout=7.1.4 --bits 24", "dtsx"),
            ("--layout 7.1", "dts-71"),
            ("--layout 7.1 --bits 24", "dts-71"),
            ("--layout=5.1 --bits=16", "dts-51-16bit"),
            ("--bits '16' --adpcm --layout \"7.1\"", "dts-71-16bit"),
            // Never out of the directory, whatever is typed.
            ("--layout ../5.1", "dts-51"),
        ] {
            let mut m = manifest();
            m.dts_opts = options.into();
            assert_eq!(name(Encoder::Dtsx, &mut m), expected, "{options}");
        }
        for (elements, expected) in [
            (None, "dee"),
            (Some(12), "dee-12"),
            (Some(14), "dee-14"),
            (Some(16), "dee-16"),
            // What Dee would make of a count it does not have.
            (Some(13), "dee-14"),
            (Some(20), "dee-16"),
        ] {
            let mut m = manifest();
            m.dee_elements = elements;
            assert_eq!(name(Encoder::Dee, &mut m), expected, "{elements:?}");
            // Nothing of it in another encoder's name.
            assert_eq!(name(Encoder::Hz, &mut m), "hz");
        }
    }

    #[test]
    fn asking_for_another_format_too_keeps_the_stream_already_encoded() {
        // A finished TrueHD job, kept; the same run asked for IAMF as well.
        let mut previous = manifest();
        previous.encodes = vec![encoded(Encoder::Hz, "3.master/vf.thd")];
        previous.outputs = vec!["/films/Some.Film.Omnifrog-uhav-ubb7-hz.mka".into()];
        let mut current = manifest();
        current.encoders = "hz,iamf".parse().unwrap();
        current.carry_over(&previous);
        // The encode is to be done — for IAMF alone: the TrueHD is kept.
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        assert_eq!(current.encodes, previous.encodes);
        // What was written was the tracks of other encoders.
        assert!(current.outputs.is_empty());
        // Nothing left to do once both are there, whatever IAMF's options
        // were before it was asked for.
        let mut both = current.clone();
        both.encodes.push(encoded(Encoder::Iamf, "3.master/vf.mka"));
        both.done = Step::ALL.len() as u32;
        let mut again = both.clone();
        again.carry_over(&both);
        assert_eq!(again.resume_at(Some(&both)), None);
        assert_eq!(again.encodes.len(), 2);
        // An option of one of them redoes that one's stream, not the other's.
        let mut opus = both.clone();
        opus.iamf_codecs = IamfCodec::Opus.into();
        opus.carry_over(&both);
        assert_eq!(opus.resume_at(Some(&both)), Some(Step::Encode));
        assert_eq!(opus.encodes, [encoded(Encoder::Hz, "3.master/vf.thd")]);
        // Dropping one keeps the other's stream and writes its track again.
        let mut iamf = both.clone();
        iamf.encoders = Encoder::Iamf.into();
        iamf.carry_over(&both);
        assert_eq!(iamf.resume_at(Some(&both)), Some(Step::Encode));
        assert_eq!(iamf.encodes, [encoded(Encoder::Iamf, "3.master/vf.mka")]);
        // The order is the tracks', so another order is another file.
        let mut swapped = both.clone();
        swapped.encoders = "iamf,hz".parse().unwrap();
        swapped.carry_over(&both);
        assert_eq!(swapped.resume_at(Some(&both)), Some(Step::Encode));
        assert_eq!(swapped.encodes.len(), 2);
    }

    #[test]
    fn joc_and_dtsx_have_their_options_names_and_resume() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let mut previous = manifest();
        previous.encoders = "joc,dtsx".parse().unwrap();
        assert_eq!(previous.encoder_options(Encoder::Joc), "--bitrate 768");
        assert_eq!(previous.encoder_options(Encoder::Dtsx), "");
        assert_eq!(
            Job::new(&config, previous.clone()).output_names(),
            [
                "Some.Film.Omnifrog-uhav-ubb7-joc.mka",
                "Some.Film.Omnifrog-uhav-ubb7-dtsx.mka"
            ]
        );
        // Each one's options redo its own stream, and nothing of another's.
        previous.encodes = vec![
            encoded(Encoder::Joc, "3.master/vf.ec3"),
            encoded(Encoder::Dtsx, "3.master/vf-dts.mka"),
        ];
        let mut current = previous.clone();
        current.joc_opts = "--bitrate 640".into();
        current.carry_over(&previous);
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        assert_eq!(
            current.encodes,
            [encoded(Encoder::Dtsx, "3.master/vf-dts.mka")]
        );
        let mut current = previous.clone();
        current.dts_opts = "--adpcm".into();
        current.carry_over(&previous);
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        assert_eq!(current.encodes, [encoded(Encoder::Joc, "3.master/vf.ec3")]);
        // Options of encoders the run does not name change nothing.
        let mut current = previous.clone();
        current.hz_opts = String::new();
        current.iamf_opts = "--codec opus".into();
        assert_eq!(current.resume_at(Some(&previous)), None);
        // A manifest written before they existed never ran them.
        let mut value = serde_json::to_value(manifest()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("joc_opts");
        object.remove("dts_opts");
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!((read.joc_opts.as_str(), read.dts_opts.as_str()), ("", ""));
    }

    #[test]
    fn a_run_stopped_between_two_encoders_keeps_the_first() {
        // The step was not finished, and its first stream was recorded.
        let mut previous = manifest();
        previous.encoders = "hz,iamf".parse().unwrap();
        previous.done = Step::Master.number();
        previous.encodes = vec![encoded(Encoder::Hz, "3.master/vf.thd")];
        let mut current = previous.clone();
        current.encodes.clear();
        current.carry_over(&previous);
        assert_eq!(current.resume_at(Some(&previous)), Some(Step::Encode));
        assert_eq!(current.encodes, previous.encodes);
    }

    #[test]
    fn a_manifest_with_one_encoder_is_written_as_it_always_was() {
        // One encoder, one stream, one track: scalars, the shape an earlier
        // version wrote and reads.
        let mut one = manifest();
        one.encodes = vec![encoded(Encoder::Hz, "3.master/vf.thd")];
        one.outputs = vec!["/films/Some.Film.Omnifrog-uhav-ubb7-hz.mka".into()];
        let value = serde_json::to_value(&one).unwrap();
        assert_eq!(value["encoder"], "hz");
        assert_eq!(value["encode"]["stream"], "3.master/vf.thd");
        assert_eq!(
            value["output"],
            "/films/Some.Film.Omnifrog-uhav-ubb7-hz.mka"
        );
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(read, one);
        // Nothing left behind in the unknown keys, to be carried for ever.
        assert!(read.extra.is_empty(), "{:?}", read.extra);
        // Several are lists, and read back.
        let mut two = one.clone();
        two.encoders = "hz,iamf".parse().unwrap();
        two.encodes.push(encoded(Encoder::Iamf, "3.master/vf.mka"));
        two.outputs
            .push("/films/Some.Film.Omnifrog-uhav-ubb7-iamf.mka".into());
        let value = serde_json::to_value(&two).unwrap();
        assert_eq!(value["encoder"], serde_json::json!(["hz", "iamf"]));
        assert_eq!(value["encode"][1]["encoder"], "iamf");
        assert_eq!(value["output"].as_array().unwrap().len(), 2);
        let read: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(read, two);
        // And a run that got nowhere yet says nothing of either.
        let value = serde_json::to_value(manifest()).unwrap();
        assert!(value.get("encode").is_none() && value.get("output").is_none());
    }

    #[test]
    fn each_track_has_an_mka_of_its_own_and_the_film_carries_them_all() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let mut m = manifest();
        m.encoders = "hz,iamf".parse().unwrap();
        m.iamf_codecs = IamfCodec::Opus.into();
        m.iamf_bitrate = 48;
        let mut job = Job::new(&config, m);
        // The names a run with one of them would give: the tracks of a run
        // with both land where two runs would have put them.
        assert_eq!(
            job.output_names(),
            [
                "Some.Film.Omnifrog-uhav-ubb7-hz.mka",
                "Some.Film.Omnifrog-uhav-ubb7-iamf-opus48.mka"
            ]
        );
        assert_eq!(
            job.outputs()[1],
            Path::new("/films/Some.Film.Omnifrog-uhav-ubb7-iamf-opus48.mka")
        );
        // The whole film is written once, named for every track in it —
        // still one dotted segment after the film's name.
        job.manifest.mkv = true;
        assert_eq!(
            job.output_names(),
            ["Some.Film.Omnifrog-uhav-ubb7-hz+iamf-opus48.mkv"]
        );
        job.manifest.out_dir = Some("/out".into());
        assert_eq!(
            job.outputs(),
            [Path::new(
                "/out/Some.Film.Omnifrog-uhav-ubb7-hz+iamf-opus48.mkv"
            )]
        );
    }

    /// The names of a trial say the passage, to the last digit, after the
    /// settings that are not the usual ones; the film's stay as they were.
    #[test]
    fn a_trial_is_named_for_its_passage() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let trial = |seconds, start| {
            let mut m = manifest();
            (m.seconds, m.start) = (seconds, start);
            Job::new(&config, m)
        };
        let mut names = std::collections::BTreeSet::new();
        for (seconds, start, expected) in [
            (None, None, "hz"),
            (Some(300.0), None, "hz-trial-300s"),
            (Some(300.0), Some(3723.0), "hz-trial-300s-from-1h02m03"),
            (Some(300.0), Some(3723.25), "hz-trial-300s-from-1h02m03_25"),
            (
                Some(300.0),
                Some(3723.025),
                "hz-trial-300s-from-1h02m03_025",
            ),
            (Some(300.0), Some(300.0), "hz-trial-300s-from-0h05m00"),
            (Some(90.5), Some(0.5), "hz-trial-90_5s-from-0h00m00_5"),
            (Some(905.0), None, "hz-trial-905s"),
            // To the end of the film.
            (None, Some(36_000.0), "hz-trial-from-10h00m00"),
        ] {
            let job = trial(seconds, start);
            let name = job.output_names().remove(0);
            assert_eq!(name, format!("Some.Film.Omnifrog-uhav-ubb7-{expected}.mka"));
            assert_eq!(name.rsplit_once('.').unwrap().0.matches('.').count(), 2);
            assert!(names.insert(name));
            let dir = match expected {
                "hz" => "/work/Some.Film.omnifrog",
                _ => "/work/Some.Film.omnifrog-trial",
            };
            assert_eq!(job.dir, Path::new(dir));
        }
        let mut job = trial(Some(300.0), None);
        job.manifest.encoders = "joc,dtsx".parse().unwrap();
        job.manifest.joc_opts = "--bitrate 640".into();
        assert_eq!(
            job.output_names(),
            [
                "Some.Film.Omnifrog-uhav-ubb7-joc-640-trial-300s.mka",
                "Some.Film.Omnifrog-uhav-ubb7-dtsx-trial-300s.mka"
            ]
        );
        // Whatever a film is called, its directory is no other's trials'.
        for name in ["Some.Film.trial", "Some.Film.omnifrog-trial"] {
            let film = Job::directory(&config, Path::new(name), false);
            assert_ne!(film, job.dir);
        }
    }

    /// The same trial, asked for in seconds or as a clock, has one name, and
    /// is taken up where it stopped once its manifest is read back.
    #[test]
    fn a_trial_is_the_same_however_its_start_is_typed_and_once_read_back() {
        use crate::extract::parse_clock;
        let trial = |start| {
            let mut m = manifest();
            (m.seconds, m.start) = (Some(300.0), Some(start));
            m
        };
        let name = |m: &Manifest| Job::new(&Config::default(), m.clone()).output_names();
        for (clock, seconds, part) in [
            ("1:08.04", "68.04", "from-0h01m08_04"),
            ("1:01.029", "61.029", "from-0h01m01_029"),
        ] {
            let typed = trial(parse_clock(clock).unwrap());
            assert!(name(&typed)[0].contains(part), "{:?}", name(&typed));
            assert_eq!(name(&typed), name(&trial(parse_clock(seconds).unwrap())));
        }
        // What a drag or an older run left may have any digits.
        for start in [68.04, 61.029, 61.028999999999996, 68.03999999999999] {
            let mut left = trial(start);
            left.done = Step::Master.number();
            let text = serde_json::to_string(&left).unwrap();
            let left: Manifest = serde_json::from_str(&text).unwrap();
            assert_eq!(left.start, Some(start));
            assert_eq!(trial(start).resume_at(Some(&left)), Some(Step::Encode));
        }
    }

    #[test]
    fn a_dub_that_is_not_the_usual_one_is_in_the_name() {
        let mut m = manifest();
        m.dub_part = Some("dub-vfq".into());
        m.encoders = "hz,joc".parse().unwrap();
        m.joc_opts = "--bitrate 640".into();
        let names = |m: &Manifest| Job::new(&Config::default(), m.clone()).output_names();
        assert_eq!(
            names(&m),
            [
                "Some.Film.Omnifrog-uhav-ubb7-hz-dub-vfq.mka",
                "Some.Film.Omnifrog-uhav-ubb7-joc-640-dub-vfq.mka"
            ]
        );
        m.seconds = Some(300.0);
        assert_eq!(
            names(&m)[0],
            "Some.Film.Omnifrog-uhav-ubb7-hz-dub-vfq-trial-300s.mka"
        );
        (m.seconds, m.mkv) = (None, true);
        assert_eq!(
            names(&m),
            ["Some.Film.Omnifrog-uhav-ubb7-hz+joc-640-dub-vfq.mkv"]
        );
    }

    /// Whatever the titles of a film's dubs say, a dub, an encoder's setting
    /// and a passage that differ are never the same file: a finished track is
    /// renamed over the one of its name.
    #[test]
    fn no_title_gives_a_dub_the_name_of_another_track() {
        use crate::tracks::tests::{media, track};
        let titles = [
            "",
            "Track 3",
            "track",
            "Dub",
            "dub track 3",
            "640",
            "Bed",
            "opus 64",
            "Trial 60s",
            "Trial",
            "VFQ",
            "VFQ trial 60s",
            "VFQ-trial-60s",
        ];
        // The first is the usual dub; the second has no title and no number
        // of its own but the track's.
        let dub = |(at, title): (usize, &&str)| {
            let channels = if at == 0 { 8 } else { 6 };
            track(
                at as u32 + 2,
                crate::probe::Codec::Ac3,
                channels,
                "fre",
                title,
            )
        };
        let film = media(["VFF"].iter().chain(&titles).enumerate().map(dub).collect());
        let mut made = BTreeMap::new();
        let mut names = 0;
        for chosen in &film.audio {
            let mut m = manifest();
            m.dub_part = crate::tracks::dub_part(&film, chosen);
            assert_eq!(m.dub_part.is_none(), chosen.index == 2);
            for encoders in ["hz", "joc", "iamf", "iamf-bed", "hz,joc"] {
                m.encoders = encoders.parse().unwrap();
                for (rate, codec) in [(640, IamfCodec::Flac), (768, IamfCodec::Opus)] {
                    m.joc_opts = format!("--bitrate {rate}");
                    m.iamf_codecs = codec.into();
                    m.iamf_bitrate = 64;
                    for (seconds, mkv) in [
                        (None, false),
                        (None, true),
                        (Some(60.0), false),
                        (Some(60.0), true),
                    ] {
                        (m.seconds, m.mkv) = (seconds, mkv);
                        let job = Job::new(&Config::default(), m.clone());
                        let mut parts: Vec<_> = m
                            .tracks()
                            .into_iter()
                            .map(|t| job.encoder_part(t))
                            .collect();
                        if mkv {
                            parts = vec![parts.join("+")];
                        }
                        for (name, part) in job.output_names().into_iter().zip(parts) {
                            // A setting may leave a track as it was; nothing
                            // else gives the same name twice.
                            let of = (chosen.index, part, seconds.is_some());
                            let before = made.insert(name.clone(), of.clone());
                            assert!(
                                before.as_ref().is_none_or(|b| *b == of),
                                "{name}: {before:?}, {of:?}"
                            );
                            names += 1;
                        }
                    }
                }
            }
        }
        assert!(names > made.len() && made.len() > 14 * 20, "{}", made.len());
    }

    #[test]
    fn the_output_name_holds_one_dotted_segment_after_the_film() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let job = Job::new(&config, manifest());
        assert_eq!(job.dir, Path::new("/work/Some.Film.omnifrog"));
        assert_eq!(job.output_names()[0], "Some.Film.Omnifrog-uhav-ubb7-hz.mka");
        // Beside the source unless told otherwise.
        assert_eq!(
            job.outputs()[0],
            Path::new("/films/Some.Film.Omnifrog-uhav-ubb7-hz.mka")
        );
        assert_eq!(
            job.output_names()[0].rsplit_once('.').unwrap().0,
            "Some.Film.Omnifrog-uhav-ubb7-hz"
        );
        // IAMF says so where the encoder goes, in an .mka as in an .mkv.
        let mut m = manifest();
        m.encoders = Encoder::Iamf.into();
        let job = Job::new(&config, m);
        assert_eq!(
            job.output_names()[0],
            "Some.Film.Omnifrog-uhav-ubb7-iamf.mka"
        );
        let mut m = manifest();
        m.encoders = Encoder::Iamf.into();
        m.mkv = true;
        let job = Job::new(&config, m);
        assert_eq!(
            job.output_names()[0],
            "Some.Film.Omnifrog-uhav-ubb7-iamf.mkv"
        );
        // With the voices on the bed, beside the overlay rather than over it.
        let mut m = manifest();
        m.encoders = Encoder::IamfBed.into();
        let job = Job::new(&config, m);
        assert_eq!(
            job.output_names()[0],
            "Some.Film.Omnifrog-uhav-ubb7-iamf-bed.mka"
        );
        assert_eq!(
            job.output_names()[0].rsplit_once('.').unwrap().0,
            "Some.Film.Omnifrog-uhav-ubb7-iamf-bed"
        );
        // Opus is named for its bitrate, beside the FLAC stream; a TrueHD
        // track ignores an IAMF codec it was never handed.
        let mut m = manifest();
        m.encoders = Encoder::Iamf.into();
        m.iamf_codecs = IamfCodec::Opus.into();
        m.iamf_bitrate = 48;
        let job = Job::new(&config, m);
        assert_eq!(
            job.output_names()[0],
            "Some.Film.Omnifrog-uhav-ubb7-iamf-opus48.mka"
        );
        let mut m = manifest();
        m.iamf_codecs = IamfCodec::Opus.into();
        let job = Job::new(&config, m);
        assert_eq!(job.output_names()[0], "Some.Film.Omnifrog-uhav-ubb7-hz.mka");
    }

    /// Free options that name the codec take the place of the structured
    /// choice at the encode; the name follows what is really coded, or one
    /// export is written over another.
    #[test]
    fn the_output_is_named_for_the_codec_the_free_options_ask_for() {
        let config = Config::default();
        let name = |codec: IamfCodec, bitrate: u32, free: &str| {
            let mut m = manifest();
            m.encoders = Encoder::Iamf.into();
            m.iamf_codecs = codec.into();
            m.iamf_bitrate = bitrate;
            m.iamf_opts = free.into();
            let name = Job::new(&config, m).output_names().remove(0);
            // What comes after the encoder's code, without the extension.
            let label = name.rsplit_once('.').unwrap().0;
            label.rsplit_once("-iamf").unwrap().1.to_string()
        };
        // FLAC configured, Opus typed by hand: not the FLAC export's name.
        assert_eq!(name(IamfCodec::Flac, 64, ""), "");
        assert_eq!(
            name(IamfCodec::Flac, 64, "--codec opus --bitrate 48"),
            "-opus48"
        );
        assert_eq!(
            name(IamfCodec::Flac, 64, "--codec=opus --bitrate=48"),
            "-opus48"
        );
        // Opus without a bitrate reaching the encoder: the encoder's own.
        assert_eq!(name(IamfCodec::Flac, 64, "--codec opus"), "-opus96");
        assert_eq!(
            name(IamfCodec::Flac, 64, "--objects 4 --codec LPCM"),
            "-lpcm"
        );
        // The other way round: Opus configured, FLAC typed.
        assert_eq!(name(IamfCodec::Opus, 48, ""), "-opus48");
        assert_eq!(name(IamfCodec::Opus, 48, "--codec flac"), "");
        // A depth typed by hand pushes the structured choice aside whole:
        // the encoder is left with its default codec, FLAC.
        assert_eq!(name(IamfCodec::Opus, 48, "--bits 16"), "");
        // Quoted, an option is the same option: the name reads the words
        // the encoder is handed, not the text as typed.
        assert_eq!(
            name(IamfCodec::Flac, 64, "--codec opus --bitrate '48'"),
            "-opus48"
        );
        assert_eq!(
            name(IamfCodec::Flac, 64, "--codec opus --bitrate '64'"),
            "-opus64"
        );
        assert_eq!(
            name(IamfCodec::Flac, 64, r#""--codec" "opus" "--bitrate=32""#),
            "-opus32"
        );
        for free in ["--codec opus --bitrate '48'", r#""--codec" "opus""#] {
            let handed = crate::encode::split(free).unwrap().join(" ");
            assert!(crate::config::names_codec(free), "{free}");
            assert_eq!(
                name(IamfCodec::Flac, 64, free),
                name(IamfCodec::Flac, 64, &handed),
                "{free}"
            );
        }
        // Options that say nothing of the codec leave the choice alone.
        assert_eq!(name(IamfCodec::Opus, 48, "--objects 4"), "-opus48");
        // And the name agrees with the options handed to the encoder.
        for (codec, free) in [
            (IamfCodec::Flac, "--codec opus --bitrate 48"),
            (IamfCodec::Opus, "--bits 16"),
        ] {
            let options = codec.options(48, None, free);
            assert_eq!(options, free, "the structured options were dropped");
        }
    }

    #[test]
    fn a_key_a_later_version_wrote_survives_being_read_here() {
        let mut json = serde_json::to_value(manifest()).unwrap();
        json.as_object_mut()
            .unwrap()
            .insert("listened".into(), Value::Bool(true));
        let text = serde_json::to_string(&json).unwrap();
        let read: Manifest = serde_json::from_str(&text).unwrap();
        assert_eq!(read.extra.get("listened"), Some(&Value::Bool(true)));
        let back = serde_json::to_string(&read).unwrap();
        assert!(back.contains("\"listened\":true"), "{back}");
    }

    #[test]
    fn a_job_directory_is_ascii_whatever_the_film_is_called() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let mut m = manifest();
        m.source = "/films/Film.Accentué.mkv".into();
        let job = Job::new(&config, m);
        assert_eq!(job.dir, Path::new("/work/Film.Accentue.omnifrog"));
    }

    #[test]
    fn a_long_film_name_is_cut_with_a_hash_of_the_rest() {
        let long = "Some.Long.Film.Name.Extended.Cut.2160p.UHD.BLURAY.REMUX.HDR.HEVC.MULTI.VFI.TrueHD.Atmos-GROUP";
        let cut = short(long, WINDOWS_NAME);
        assert_eq!(cut.chars().count(), WINDOWS_NAME);
        assert!(
            cut.starts_with("Some.Long.Film.Name.Extended.Cut.2160p.~"),
            "{cut}"
        );
        // The same name gives the same directory, run after run...
        assert_eq!(cut, short(long, WINDOWS_NAME));
        // ...and two names that differ only past the cut give two.
        let other = long.replace("GROUP", "OTHER");
        assert_ne!(cut, short(&other, WINDOWS_NAME));
        // A short name is left alone.
        assert_eq!(short("Some.Film", WINDOWS_NAME), "Some.Film");
    }

    /// A trial's name and directory hold where the film's do, in bytes and
    /// with the temporary the track is written to first.
    #[test]
    fn a_trial_of_a_film_with_a_long_name_fits() {
        let config = Config {
            work_dir: Some("/work".into()),
            ..Config::default()
        };
        let job = |stem: &str, start| {
            let mut m = manifest();
            m.source = format!("/films/{stem}.mkv").into();
            if start > 0.0 {
                (m.seconds, m.start) = (Some(300.0), Some(start));
            }
            Job::new(&config, m)
        };
        let name = |stem: &str, start| job(stem, start).output_names().remove(0);
        let rest = |clock: &str| format!(".Omnifrog-uhav-ubb7-hz-trial-300s-from-{clock}.mka");
        for letter in ["a", "é", "長", "🎬"] {
            for bytes in [180, 198, 212, 240, 248] {
                let film = letter.repeat(bytes / letter.len());
                let tail = rest("1h02m03_5");
                let trial = name(&film, 3723.5);
                assert!(trial.ends_with(&tail), "{trial}");
                assert!(trial.len() <= LONGEST_NAME, "{} {trial}", trial.len());
                let whole = film.len() + tail.len() <= LONGEST_NAME;
                assert_eq!(trial == format!("{film}{tail}"), whole, "{trial}");
                // As much of the film as there is room for.
                assert!(whole || trial.len() > LONGEST_NAME - letter.len());
                assert_eq!(trial, name(&film, 3723.5));
                // Another passage, and a film that ends otherwise.
                assert_ne!(trial, name(&film, 3724.5));
                assert_ne!(trial, name(&format!("{film}b"), 3723.5));
                let dir = job(&film, 3723.5).dir;
                assert!(dir.file_name().unwrap().len() <= 255, "{dir:?}");
                // Of another dub too, whole or not.
                let mut other = job(&film, 0.0);
                other.manifest.dub_part = Some("dub-the_home_dub".into());
                let named = other.output_names().remove(0);
                assert!(named.ends_with("-hz-dub-the_home_dub.mka"), "{named}");
                assert!(named.len() <= LONGEST_NAME, "{} {named}", named.len());
                // The film's own is what it was, whatever its length.
                let own = format!("{film}.Omnifrog-uhav-ubb7-hz.mka");
                assert_eq!(name(&film, 0.0), own);
            }
        }
    }

    #[test]
    fn every_step_is_numbered_once() {
        for (i, step) in Step::ALL.iter().enumerate() {
            assert_eq!(step.number(), i as u32 + 1);
        }
    }
}
