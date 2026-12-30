//! A run, from a file to a track: the steps in order.
//!
//! What the command line asks for and what an egui client would ask for is
//! the same thing — one call, one stream of events — so the order of the
//! steps, the choice of tracks and the decision of where to pick up all
//! live here rather than in a front end.

use crate::config::{Config, Encoder, Encoders, IamfCodecs, Pairs, Track};
use crate::existing::{self, Existing, Place, Replace};
use crate::job::{EncodeState, Job, Manifest, MasterState, SeparateState, Step};
use crate::judge::{self, Verdict};
use crate::master::{MasterSet, Revoiced, Trajectories};
use crate::models::{Catalogue, Model};
use crate::probe::{AudioTrack, Media};
use crate::progress::{Event, Progress, Unit};
use crate::runlog::RunLog;
use crate::voices::VoiceObject;
use crate::{Error, Result, encode, extract, master, probe, remux, separate, tracks, voices, wav};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What a run was asked for. Everything absent is the configuration's.
#[derive(Debug, Clone, Default)]
pub struct Options {
    pub source: PathBuf,
    /// Rank of the original among the audio tracks, from 1.
    pub original: Option<u32>,
    pub dub: Option<u32>,
    /// Read only this many seconds, for a trial.
    pub seconds: Option<f64>,
    /// Read from this point of the film, in seconds, for a trial of a scene.
    pub start: Option<f64>,
    /// A full `.mkv` rather than an `.mka` of the new track alone.
    pub mkv: bool,
    /// What to encode with, a track for each, replacing the configuration's.
    pub encoders: Option<Encoders>,
    /// Offset of the dub's voices against the original's dialogue.
    pub gain_db: f64,
    pub hz_opts: Option<String>,
    /// How many elements Dee makes of the scene, replacing the
    /// configuration's.
    pub dee_elements: Option<u32>,
    /// Options of `harlettizer ac3 --eac3 --joc`, replacing the
    /// configuration's.
    pub joc_opts: Option<String>,
    /// Options of `harlettizer dts`, replacing the configuration's.
    pub dts_opts: Option<String>,
    /// Options of `harlettizer iamf`, replacing the configuration's.
    pub iamf_opts: Option<String>,
    /// The IAMF codec, or both, replacing the configuration's.
    pub iamf_codecs: Option<IamfCodecs>,
    /// Opus kilobits a second for each channel, replacing the configuration's.
    pub iamf_bitrate: Option<u32>,
    /// FLAC's depth, replacing the configuration's: `Some(None)` is the
    /// original's.
    pub iamf_bits: Option<Option<u32>>,
    /// Which separations work in pairs, replacing the configuration's.
    pub pairs: Option<Pairs>,
    /// Cancel the duplicates between the original and the dub, replacing
    /// the configuration's.
    pub cancel_duplicates: Option<bool>,
    /// Where the track goes; beside the source when absent.
    pub out_dir: Option<PathBuf>,
    /// Start over, whatever the manifest says is done.
    pub restart: bool,
    /// The tracks made with other settings that this run may replace.
    pub replace: Replace,
}

impl Options {
    /// Where in the film the run starts; `None` for its beginning.
    fn starts_at(&self) -> Option<f64> {
        self.start.filter(|start| *start > 0.0)
    }

    /// The directory the run works in, the film's or its trials'.
    pub(crate) fn job_dir(&self, config: &Config) -> PathBuf {
        let trial = self.seconds.is_some() || self.starts_at().is_some();
        Job::directory(config, &self.source, trial)
    }
}

/// Where a run got to.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub dir: PathBuf,
    /// The tracks: an `.mka` for each encoder of the run, in their order,
    /// or the one `.mkv` that carries them all.
    pub outputs: Vec<PathBuf>,
    /// The first step this run did, `None` when there was nothing to do.
    pub resumed_at: Option<Step>,
}

/// Re-voice a film. Everything the run reports is also kept in its log
/// ([`crate::runlog`]): in the job's directory while it goes, beside the
/// track once it is written.
pub fn run(config: &Config, options: &Options, progress: Progress) -> Result<Outcome> {
    run_one(config, options, progress, None)
}

/// Process files in order, preserving each job's own log, manifest and
/// progress.
///
/// Encodes that follow one another on the GPU share one encoder process. It
/// never outlives them: it holds the GPU even when idle, and the next file's
/// separation has to be alone on it. So it is closed as soon as a file's
/// encode returns, unless the next file has only its encode left to do.
pub fn run_series(
    config: &Config,
    jobs: &[Options],
    progress: Progress,
    mut starting: impl FnMut(usize, &Path),
    mut completed: impl FnMut(&Outcome),
) -> Result<()> {
    check_series(config, jobs)?;
    let mut batch = (jobs.len() > 1).then(encode::Batch::default);
    for (i, opts) in jobs.iter().enumerate() {
        starting(i, &opts.source);
        let series = batch.as_mut().map(|batch| Series {
            batch,
            keep: jobs
                .get(i + 1)
                .is_some_and(|next| only_encodes(config, next)),
        });
        let outcome = run_one(config, opts, progress, series)?;
        completed(&outcome);
    }
    Ok(())
}

/// The encoder process a series shares, as one of its jobs sees it.
struct Series<'a> {
    batch: &'a mut encode::Batch,
    /// Leave it open after this job's encode: the next one's comes at once.
    keep: bool,
}

/// Whether `next`, whose turn has not come, looks like a job an earlier run
/// left at its encode, with harlettizer's TrueHD among what it encodes —
/// the one stream the shared encoder makes. Its manifest alone is read
/// here; when its turn comes and it has more to do after all,
/// [`run_logged`] closes the encoder first, and when its TrueHD stream
/// turns out to be kept, its encode step closes it unused.
fn only_encodes(config: &Config, next: &Options) -> bool {
    !next.restart
        && next
            .encoders
            .as_ref()
            .unwrap_or(&config.encoders)
            .contains(Encoder::Hz)
        && Job::left_at(&next.job_dir(config)) >= Step::Master.number()
}

fn check_series(config: &Config, jobs: &[Options]) -> Result<()> {
    let mut dirs = std::collections::HashSet::new();
    for job in jobs {
        let dir = job.job_dir(config);
        if !dirs.insert(dir.clone()) {
            return Err(Error::msg(format!(
                "two inputs share the work directory {}. Run them separately",
                dir.display()
            )));
        }
    }
    Ok(())
}

fn run_one(
    config: &Config,
    options: &Options,
    progress: Progress,
    series: Option<Series>,
) -> Result<Outcome> {
    let log = RunLog::new();
    let logged = |event: Event| {
        log.record(&event);
        progress(event);
    };
    let result = run_logged(config, options, &logged, &log, series);
    if let Err(why) = &result {
        log.note(&format!("failed: {why}"));
    }
    result
}

/// An encode that failed for `why`, and what the next run has to do to use
/// what was separated in `dir`: one that starts over, as this one was asked
/// to (`restarted`), would begin at the extraction.
fn encode_failed(why: &Error, dir: &Path, restarted: bool) -> Error {
    let over = match restarted {
        true => " without starting over (--restart)",
        false => "",
    };
    Error::msg(format!(
        "{why}\nWhat was separated is kept in {}. Run the film again{over}, with other options if \
         those were refused, and it starts at the encode.",
        dir.display()
    ))
}

/// The manifest of the run `options` ask for, before anything is done.
fn asked(
    config: &Config,
    options: &Options,
    media: &Media,
    tracks: (&AudioTrack, &AudioTrack),
    models: (&Model, &Model),
) -> Manifest {
    let mut manifest = Manifest::new(media, tracks.0, tracks.1, models, config);
    manifest.seconds = options.seconds;
    manifest.start = options.starts_at();
    manifest.mkv = options.mkv;
    manifest.gain_db = options.gain_db;
    if let Some(encoders) = &options.encoders {
        manifest.encoders = encoders.clone();
    }
    if let Some(hz_opts) = &options.hz_opts {
        manifest.hz_opts = hz_opts.clone();
    }
    if let Some(elements) = options.dee_elements {
        manifest.dee_elements = Some(elements);
    }
    if let Some(joc_opts) = &options.joc_opts {
        manifest.joc_opts = joc_opts.clone();
    }
    if let Some(dts_opts) = &options.dts_opts {
        manifest.dts_opts = dts_opts.clone();
    }
    if let Some(iamf_opts) = &options.iamf_opts {
        manifest.iamf_opts = iamf_opts.clone();
    }
    if let Some(codecs) = &options.iamf_codecs {
        manifest.iamf_codecs = codecs.clone();
    }
    if let Some(bitrate) = options.iamf_bitrate {
        manifest.iamf_bitrate = bitrate;
    }
    if let Some(bits) = options.iamf_bits {
        manifest.iamf_bits = bits;
    }
    if let Some(pairs) = options.pairs {
        manifest.pairs = pairs.effective();
    }
    if let Some(cancel) = options.cancel_duplicates {
        manifest.cancel_duplicates = cancel;
    }
    manifest.out_dir = options.out_dir.clone();
    manifest
}

/// Take over what `previous` measured, then settle where the run picks up
/// by its settings, and where its files go.
fn pick_up(
    config: &Config,
    options: &Options,
    job: &mut Job,
    previous: Option<&Manifest>,
) -> (Option<Step>, Vec<Place>) {
    if let Some(previous) = previous {
        job.manifest.carry_over(previous);
    }
    let from = match options.restart {
        true => Some(Step::Extract),
        false => job.manifest.resume_at(previous),
    };
    let places = existing::places(config, job, &options.replace);
    job.manifest.versions = places.iter().map(|place| place.version).collect();
    (from, places)
}

/// The tracks already there that `jobs` would write over and that were made
/// with other settings, for whoever starts them to ask about first. Nothing
/// is changed. A film that cannot be read, or a series that is refused, is
/// left for its run to say so.
pub fn existing(config: &Config, jobs: &[Options]) -> Vec<Existing> {
    if check_series(config, jobs).is_err() {
        return Vec::new();
    }
    let of = |options: &Options| -> Result<Vec<Existing>> {
        let media = probe::media(config, &options.source, &crate::progress::quiet)?;
        let catalogue = Catalogue::load()?;
        let models = (
            catalogue.get(&config.models.vo)?,
            catalogue.get(&config.models.vf)?,
        );
        let manifest = asked(config, options, &media, choose(&media, options)?, models);
        let mut job = Job::new(config, manifest);
        let previous = Job::left(&job.dir);
        let (_, places) = pick_up(config, options, &mut job, previous.as_ref());
        Ok(places.into_iter().filter_map(|place| place.other).collect())
    };
    jobs.iter()
        .flat_map(|job| of(job).unwrap_or_default())
        .collect()
}

/// Say what becomes of the tracks made with other settings.
fn tell_existing(job: &Job, places: &[Place], progress: Progress) {
    for (place, output) in places.iter().zip(job.outputs()) {
        let Some(other) = &place.other else {
            continue;
        };
        let (path, why) = (other.path.display(), other.why());
        progress(Event::message(match place.version {
            1 => format!("{path} will be replaced; {why}"),
            _ => format!(
                "{path} is kept (--replace writes over it); {why}. The new track goes to {}",
                output.display()
            ),
        }));
    }
}

fn run_logged(
    config: &Config,
    options: &Options,
    progress: Progress,
    log: &RunLog,
    mut series: Option<Series>,
) -> Result<Outcome> {
    if options.mkv && options.seconds.is_some() {
        // A trial is a track to listen to; a film whose new track stops
        // after a minute, around a picture that goes on for two hours, is
        // not one — and cutting the picture is not something this program does.
        return Err(Error::msg(
            "--seconds makes a trial, which is an .mka to listen to; --mkv writes the whole film",
        ));
    }
    if options.mkv && options.starts_at().is_some() {
        return Err(Error::msg(
            "--start makes a trial, which is an .mka to listen to; --mkv writes the whole film",
        ));
    }
    let media = probe::media(config, &options.source, progress)?;
    let (original, dub) = choose(&media, options)?;
    progress(Event::message(format!(
        "original: track {} · {}",
        original.index,
        original.summary().trim_end()
    )));
    progress(Event::message(format!(
        "dub:      track {} · {}",
        dub.index,
        dub.summary().trim_end()
    )));

    let catalogue = Catalogue::load()?;
    let model_original = catalogue.get(&config.models.vo)?;
    let model_dub = catalogue.get(&config.models.vf)?;
    let models = (model_original, model_dub);
    let manifest = asked(config, options, &media, (original, dub), models);
    let mut job = Job::new(config, manifest);
    let _alone = job.alone()?;
    let (previous, complaint) = job.previous();
    if let Some(complaint) = complaint {
        progress(Event::message(complaint));
    }
    // What the previous run measured and left behind, before anything is
    // asked about it: `gone` looks the recorded files up on disk.
    let (by_parameters, places) = pick_up(config, options, &mut job, previous.as_ref());
    tell_existing(&job, &places, progress);
    let from = if options.restart {
        by_parameters
    } else {
        match (by_parameters, gone(&job, progress)) {
            (Some(step), Some(missing)) => Some(step.min(missing)),
            (None, missing) => missing,
            (step, None) => step,
        }
    };
    // Nothing else may be left to do than to replace what is there.
    let from = match places.iter().any(Place::replaces) {
        true => Some(from.unwrap_or(Step::Remux)),
        false => from,
    };
    // Before any other step than the encode the previous file's encoder
    // goes: a separation may follow, and it wants the GPU to itself.
    if from != Some(Step::Encode)
        && let Some(series) = &mut series
    {
        series.batch.release();
    }
    if let Some(from) = from {
        // Everything from the resumption point on is to be done again.
        job.manifest.done = job.manifest.done.min(from.number() - 1);
        // A stream encoded from a master set that is about to be made
        // again is not one to keep.
        if from < Step::Encode {
            job.manifest.encodes.clear();
        }
    }
    // An encoder that is missing, cannot run or has not the IAMF mode, the
    // command or the GPU asked for is known now, not after the hours of
    // separation before the encode — and before the manifest is touched, so a
    // refused run leaves the job as it was. Only the streams this run makes
    // are asked about: one that is kept needs nothing of its encoder. The
    // window counts on this to refuse what its own checks let start.
    if from.is_some_and(|from| from <= Step::Encode) {
        let mut asked = Vec::new();
        for track in to_encode(&job) {
            // Options that do not read stop the encode: here, not there.
            encode::split(&job.manifest.encoder_options(track))?;
            // An IAMF in both codecs is one encoder.
            if !asked.contains(&track.encoder) {
                encode::require(config, &job, track.encoder)?;
                asked.push(track.encoder);
            }
        }
        // Before harlettizer refuses the mode itself: this names the others.
        encode::require_gpu(config, &job.manifest, &asked)?;
        for track in to_encode(&job) {
            if track.encoder == Encoder::Dee {
                continue;
            }
            let options = job.manifest.encoder_options(track);
            // Options harlettizer has something against stop it too.
            let name = encode::described(track, &job.manifest.dts_opts);
            match judge::options(config, track, &options) {
                Verdict::Taken => {}
                Verdict::Refused(why) => {
                    return Err(Error::msg(format!(
                        "{name}: harlettizer refuses `{options}`, and nothing was started:\n{why}"
                    )));
                }
                Verdict::Unknown(why) => progress(Event::Warning {
                    text: format!(
                        "{name}: harlettizer could not be asked about `{options}` before the \
                         run, which goes on; if it refuses them, it will be at the encode"
                    ),
                    why: vec![why],
                    passages: Vec::new(),
                }),
            }
        }
    }
    // The encode step moves the streams it keeps itself, before it writes.
    if from.is_none_or(|from| from > Step::Encode) {
        settle_kept(&mut job, progress);
    }
    job.save()?;
    log.open(&job.log_path());
    let mut outcome = Outcome {
        dir: job.dir.clone(),
        outputs: job.outputs(),
        resumed_at: from,
    };
    let Some(from) = from else {
        progress(Event::message(format!(
            "job {} — every step is done with these parameters",
            job.dir.display()
        )));
        tell_earlier(&job.manifest, None, progress);
        warn_kept(&job, progress);
        return Ok(outcome);
    };
    progress(Event::message(format!(
        "job {} — starting at step {}/{} ({})",
        job.dir.display(),
        from.number(),
        Step::ALL.len(),
        from.label()
    )));
    tell_earlier(&job.manifest, Some(from), progress);
    // The encode step warns of the streams it keeps itself.
    if from > Step::Encode {
        warn_kept(&job, progress);
    }
    // What the extraction separated of the original and of the dub as it
    // went, for their steps to finish.
    let mut followed = separate::Handed::default();
    for step in Step::ALL {
        if step < from {
            continue;
        }
        let started = Instant::now();
        match step {
            Step::Extract => {
                announce(step, progress);
                let dir = job.extract_dir();
                let plan = extract::Plan {
                    source: &media.path,
                    original,
                    dub,
                    dir: &dir,
                    duration: media.duration,
                    seconds: options.seconds,
                    start: job.manifest.start,
                };
                let follows = separate::follows(config);
                let follows_dub = separate::follows_dub(config, job.manifest.pairs);
                if follows {
                    // What the follower writes is this run's from the start.
                    let signature = signature_original(&job.manifest);
                    claim(&mut job, separate::Stage::Original, &signature)?;
                }
                if follows_dub {
                    let signature = signature_dub(&job.manifest);
                    claim(&mut job, separate::Stage::Dub, &signature)?;
                }
                // The dub's channels as the extraction will name them.
                let channels: Vec<String> = if follows_dub {
                    extract::dub_paths(&dir, dub.channels)?
                        .into_iter()
                        .map(|(name, _)| name)
                        .collect()
                } else {
                    Vec::new()
                };
                let (extracted, kept) = if follows {
                    let follower = separate::Follower::new(
                        config,
                        &job,
                        model_original,
                        model_dub,
                        &channels,
                        job.manifest.pairs,
                    );
                    std::thread::scope(|scope| {
                        let following = scope.spawn(|| follower.follow(progress));
                        let extracted =
                            extract::run_with(config, &plan, progress, &|ok| follower.decoded(ok));
                        // Also when the run failed before the decode began.
                        follower.decoded(extracted.is_ok());
                        (extracted, following.join().unwrap_or_default())
                    })
                } else {
                    (extract::run(config, &plan, progress), Default::default())
                };
                let extracted = extracted?;
                followed = kept;
                job.manifest.extract = Some(crate::job::ExtractState {
                    source_codec: extracted.master.source_codec.clone(),
                    elements: extracted.master.channels.iter().map(|c| c.id).collect(),
                    objects: extracted.master.objects().count(),
                    dub_channels: extracted.dub.iter().map(|(n, _)| n.clone()).collect(),
                    frames: extracted.frames,
                    begin: extracted.begin,
                });
            }
            Step::SeparateOriginal => {
                announce(step, progress);
                let master = MasterSet::find(&job.extract_dir())?;
                let signature = signature_original(&job.manifest);
                claim(&mut job, separate::Stage::Original, &signature)?;
                let done =
                    followed.separate_original(config, &job, model_original, &master, progress)?;
                job.manifest.separate_original = Some(SeparateState {
                    signature,
                    elements: done.elements,
                    made_with: done.made_with,
                    unrecorded: None,
                    lkfs: done.lkfs,
                    identical: None,
                });
            }
            Step::SeparateDub => {
                announce(step, progress);
                let channels = job
                    .manifest
                    .extract
                    .as_ref()
                    .map(|state| state.dub_channels.clone())
                    .ok_or_else(|| {
                        Error::msg("the extraction did not record the dub's channels")
                    })?;
                let signature = signature_dub(&job.manifest);
                claim(&mut job, separate::Stage::Dub, &signature)?;
                let (done, analysis) = separate::dub(
                    config,
                    &job,
                    model_dub,
                    &channels,
                    job.manifest.pairs,
                    followed.dub.take(),
                    progress,
                )?;
                job.manifest.separate_dub = Some(SeparateState {
                    signature,
                    elements: done.elements,
                    made_with: done.made_with,
                    unrecorded: None,
                    lkfs: done.lkfs,
                    identical: Some(analysis.identical),
                });
                if let Some(gain) = job.manifest.voice_gain_db() {
                    progress(Event::message(format!(
                        "the dub's voices will be levelled by {gain:+.2} dB"
                    )));
                }
            }
            Step::Master => {
                announce(step, progress);
                // What an encoder was handed of the master set this step
                // replaces is not for the next one to read.
                encode::forget_interleaved(&job)?;
                let dub_state = job
                    .manifest
                    .separate_dub
                    .clone()
                    .ok_or_else(|| Error::msg("the dub's separation recorded nothing"))?;
                let identical = dub_state.identical.unwrap_or(false);
                // The levelling, or — when either side could not be
                // measured — only what the run asked for, said out loud.
                let gain = match job.manifest.voice_gain_db() {
                    Some(gain) => gain,
                    None => {
                        progress(Event::message(format!(
                            "a loudness is missing, so the voices are not levelled against the \
                             original: only --gain-db ({:+.1} dB) applies",
                            job.manifest.gain_db
                        )));
                        job.manifest.gain_db
                    }
                };
                let placed = placement(&job)?;
                let revoiced = master::revoice(
                    &job,
                    &placed,
                    identical,
                    dub_state.elements.len(),
                    gain,
                    job.manifest.cancel_duplicates,
                    progress,
                )?;
                job.manifest.master = Some(MasterState {
                    voices: revoiced.voices,
                    gain_db: revoiced.gain_db,
                    frames: revoiced.frames,
                    inputs: revoiced
                        .inputs
                        .iter()
                        .map(|p| p.strip_prefix(&job.dir).unwrap_or(p).to_path_buf())
                        .collect(),
                    clipped: revoiced.clipped,
                    duplicates: revoiced.duplicates,
                });
            }
            Step::Encode => {
                announce(step, progress);
                let state = job
                    .manifest
                    .master
                    .clone()
                    .ok_or_else(|| Error::msg("the master set recorded nothing"))?;
                let revoiced = Revoiced {
                    header: job
                        .master_dir()
                        .join(master::REVOICED)
                        .with_extension("atmos"),
                    inputs: state.inputs.iter().map(|p| job.dir.join(p)).collect(),
                    voices: state.voices,
                    frames: state.frames,
                    gain_db: state.gain_db,
                    clipped: state.clipped,
                    duplicates: state.duplicates,
                };
                // The encoder the film before left open for this one's
                // TrueHD goes at once when that stream is kept: the other
                // encoders have no use for it, and a film after this one
                // that does opens another.
                if !to_encode(&job).contains(&Encoder::Hz.into())
                    && let Some(series) = &mut series
                {
                    series.batch.release();
                }
                let encoded = encode_each(
                    &mut job,
                    |job, track, progress| match track.encoder {
                        Encoder::Hz => {
                            let options = job.manifest.encoder_options(track);
                            let encoded = encode::harlettizer_in(
                                config,
                                job,
                                &revoiced,
                                &options,
                                progress,
                                series.as_mut().map(|series| &mut *series.batch),
                            );
                            // The other encoders of the run have no use
                            // for it, and it holds the GPU while it lives.
                            if let Some(series) = &mut series
                                && !series.keep
                            {
                                series.batch.release();
                            }
                            encoded
                        }
                        Encoder::Iamf | Encoder::IamfBed => {
                            let options = job.manifest.encoder_options(track);
                            encode::iamf(config, job, &revoiced, track, &options, progress)
                        }
                        encoder @ (Encoder::Joc | Encoder::Dtsx) => {
                            let options = job.manifest.encoder_options(track);
                            encode::rendered(config, job, &revoiced, encoder, &options, progress)
                        }
                        Encoder::Dee => {
                            let clusters = job
                                .manifest
                                .dee_elements
                                .map(|elements| elements as usize)
                                .or(job.manifest.extract.as_ref().map(|e| e.elements.len()))
                                .unwrap_or(16);
                            encode::dee(config, job, &revoiced, clusters, progress)
                        }
                    },
                    progress,
                );
                // Nor does it outlive a step that failed before its turn.
                if let Some(series) = &mut series
                    && !series.keep
                {
                    series.batch.release();
                }
                encoded.map_err(|why| encode_failed(&why, &job.dir, options.restart))?;
            }
            Step::Remux => {
                announce(step, progress);
                let made = job.manifest.tracks();
                let names = remux::track_names(&made, &job.manifest.dts_opts);
                let mut streams = Vec::new();
                let mut tags = Vec::new();
                for track in &made {
                    let state = job
                        .manifest
                        .encodes
                        .iter()
                        .find(|state| state.track() == *track)
                        .ok_or_else(|| {
                            Error::msg(format!(
                                "the encode recorded no stream for {}",
                                track.code()
                            ))
                        })?;
                    streams.push(job.dir.join(&state.stream));
                    // Each track says what it is itself: its own encoder.
                    let path = job.master_dir().join(format!("tags-{}.xml", track.code()));
                    crate::tags::write(&job.manifest, *track, &catalogue, &path)?;
                    tags.push(path);
                }
                let tracks: Vec<remux::NewTrack> = (0..made.len())
                    .map(|n| remux::NewTrack {
                        stream: &streams[n],
                        name: &names[n],
                        tags: &tags[n],
                    })
                    .collect();
                let begin = job.manifest.original_begin();
                let wanted = job.outputs();
                let mut versions = Vec::new();
                let mut put = |finished: PathBuf, n: usize| -> Result<()> {
                    let made = &job.manifest;
                    versions.push(existing::put(config, &finished, &places[n], made, n)?);
                    Ok(())
                };
                if job.manifest.mkv {
                    let finished = remux::temporary(&job.dir, &wanted[0])?;
                    remux::mkv(
                        config,
                        &media.path,
                        &job.manifest.original,
                        &job.manifest.dub,
                        &tracks,
                        &finished,
                        progress,
                    )?;
                    put(finished, 0)?;
                } else {
                    for (n, (track, output)) in tracks.iter().zip(&wanted).enumerate() {
                        let part = |event| progress(share(event, "remuxing", n, tracks.len()));
                        let finished = remux::temporary(&job.dir, output)?;
                        remux::mka(config, *track, begin, &finished, &part)?;
                        put(finished, n)?;
                    }
                }
                job.manifest.versions = versions;
                let outputs = job.outputs();
                for (wanted, output) in wanted.iter().zip(&outputs) {
                    if wanted != output {
                        progress(Event::message(format!(
                            "{} is not the file it was when the run started, or was not made \
                             as this track was in the end, and is kept",
                            wanted.display()
                        )));
                    }
                    progress(Event::message(format!("wrote {}", output.display())));
                }
                outcome.outputs = outputs.clone();
                job.manifest.outputs = outputs;
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        job.finished(step, seconds)?;
        progress(took(step, seconds, false));
        // Known once the master set is on disk, and hours of separation
        // before the encoder would have said it. Checked after the step is
        // recorded, so a run with another encoder carries on from here.
        if step == Step::Extract
            && job.manifest.encoders.contains(Encoder::Hz)
            && let Some(extracted) = &job.manifest.extract
        {
            encode::overlay_fits(extracted.elements.len())?;
        }
    }
    finish(
        config.keep_work,
        || job.clean(),
        &job.dir,
        &outcome.outputs,
        log,
        progress,
    )?;
    Ok(outcome)
}

/// Whether the stream of `state` is on disk. An empty file is not one.
fn on_disk(job: &Job, state: &EncodeState) -> bool {
    std::fs::metadata(job.dir.join(&state.stream)).is_ok_and(|m| m.len() > 0)
}

/// Whether the encode step keeps the stream of `state` rather than make it
/// again. [`Manifest::carry_over`] decided whether the record is to be
/// trusted; what is left is that the run writes its track, and that it is
/// on disk where this version writes that track's stream, a file no other
/// track of the run writes over — or where an earlier version did, for
/// the step to move there. Nothing is touched here.
fn reusable(job: &Job, state: &EncodeState) -> bool {
    let (stream, track) = (job.dir.join(&state.stream), state.track());
    job.manifest.tracks().contains(&track)
        && (stream == encode::stream(job, track)
            || Some(stream) == encode::former_stream(job, track))
        && on_disk(job, state)
}

/// The tracks of the run the encode step has to encode, in the run's order:
/// those with no stream to keep. It only looks, so it can be asked before
/// the run starts.
fn to_encode(job: &Job) -> Vec<Track> {
    let kept = |track: &Track| {
        job.manifest
            .encodes
            .iter()
            .any(|state| state.track() == *track && reusable(job, state))
    };
    let mut tracks = job.manifest.tracks();
    tracks.retain(|track| !kept(track));
    tracks
}

/// Move the stream of `state` to where this version writes its track's,
/// if it is not there: where it is may be another track's to write.
fn settle(job: &Job, state: &mut EncodeState) -> Result<()> {
    let (from, to) = (
        job.dir.join(&state.stream),
        encode::stream(job, state.track()),
    );
    if from != to {
        std::fs::rename(&from, &to).map_err(|e| Error::io(&from, e))?;
        state.stream = to.strip_prefix(&job.dir).unwrap_or(&to).to_path_buf();
    }
    Ok(())
}

/// Move the streams of a run that encodes nothing to where this version
/// writes them. One that cannot be moved stays where its record says: it is
/// whole there, and nothing of this run writes over it.
fn settle_kept(job: &mut Job, progress: Progress) {
    let mut encodes = std::mem::take(&mut job.manifest.encodes);
    for state in &mut encodes {
        if let Err(why) = settle(job, state) {
            progress(Event::message(format!(
                "{why} — the stream could not be moved, and is used where it is"
            )));
        }
    }
    job.manifest.encodes = encodes;
}

/// The encode step: a stream for each track of the run — each encoder it
/// names, and for IAMF each codec — one after the other, all from the same
/// re-voiced master set.
///
/// A stream [`Manifest::carry_over`] kept — its encoder still named, handed
/// the options it was made with — and still on disk is not made again:
/// asking a kept job for IAMF beside its TrueHD encodes the IAMF alone.
/// [`reusable`] says which. Each one is recorded as soon as it is written,
/// not when the step ends, so a run that fails at the second encoder, or is
/// stopped during it, has the first to pick up from. And while an encoder
/// writes, no record on disk points at its stream: a record stands for a
/// whole stream only.
fn encode_each(
    job: &mut Job,
    mut encode: impl FnMut(&Job, Track, Progress) -> Result<encode::Encoded>,
    progress: Progress,
) -> Result<()> {
    let tracks = job.manifest.tracks();
    let dir = job.dir.clone();
    let recorded = job.manifest.encodes.clone();
    let mut kept = Vec::new();
    for mut state in recorded
        .iter()
        .filter(|state| reusable(job, state))
        .cloned()
    {
        match settle(job, &mut state) {
            Ok(()) => kept.push(state),
            Err(why) => progress(Event::message(format!(
                "{why} — the stream could not be moved, so {} encodes it again",
                state.track().describe()
            ))),
        }
    }
    job.manifest.encodes = kept;
    // On disk before an encoder writes where a record pointed: what it
    // leaves when it fails halfway would pass for the stream recorded.
    if job.manifest.encodes != recorded {
        job.save()?;
    }
    // The step's bar is the streams it makes: a kept one is no part of it.
    let to_encode = to_encode(job);
    let mut warned = Vec::new();
    for (n, track) in tracks.iter().copied().enumerate() {
        if let Some(kept) = job.manifest.encodes.iter().find(|s| s.track() == track) {
            progress(Event::message(format!(
                "kept {}: {}, encoded by an earlier run with these options",
                dir.join(&kept.stream).display(),
                encode::described(track, &job.manifest.dts_opts)
            )));
            warn(job, kept, &mut warned, progress);
            continue;
        }
        if tracks.len() > 1 {
            progress(Event::message(format!(
                "track {}/{}: {}",
                n + 1,
                tracks.len(),
                encode::described(track, &job.manifest.dts_opts)
            )));
        }
        let made = to_encode.iter().take_while(|t| **t != track).count();
        let part = |event| progress(share(event, "encoding", made, to_encode.len()));
        let encoded = encode(job, track, &part)?;
        progress(Event::message(format!(
            "wrote {}: {}",
            encoded.stream.display(),
            encoded.summary
        )));
        let state = EncodeState {
            encoder: track.encoder,
            codec: track.codec,
            stream: encoded
                .stream
                .strip_prefix(&dir)
                .unwrap_or(&encoded.stream)
                .to_path_buf(),
            summary: encoded.summary,
            depth: encoded.depth,
            options: Some(job.manifest.encoder_options(track)),
            outside: encoded.outside,
        };
        warn(job, &state, &mut warned, progress);
        job.manifest.encodes.push(state);
        job.save()?;
    }
    // In the tracks' order, whichever was made first.
    let rank = |state: &EncodeState| tracks.iter().position(|t| *t == state.track());
    job.manifest.encodes.sort_by_key(rank);
    Ok(())
}

/// What the warning of an earlier track said: the track, why, and the
/// passages.
type Warned = (String, Vec<String>, Vec<String>);

/// [`warn`] of every stream of a run that encodes nothing.
fn warn_kept(job: &Job, progress: Progress) {
    let mut warned = Vec::new();
    for state in &job.manifest.encodes {
        warn(job, state, &mut warned, progress);
    }
}

/// Say what is wrong with a stream that was kept, if anything, whether this
/// run or an earlier one made it. Formats that carry the same overlay are
/// wrong in the same places, which are listed once: `warned` has what was
/// said of each track before. What only this one is refused for is said.
fn warn(job: &Job, state: &EncodeState, warned: &mut Vec<Warned>, progress: Progress) {
    let Some(outside) = &state.outside else {
        return;
    };
    let voices = placement(job).map_or_else(|_| Vec::new(), |voices| voices::labels(&voices));
    let track = state.track().describe();
    let mut event = outside.warning(&track, &voices, job.manifest.original_begin());
    if let Event::Warning { why, passages, .. } = &mut event
        && !passages.is_empty()
    {
        let said = (track, why.clone(), passages.clone());
        let mut alike = warned.iter().filter(|(_, _, listed)| listed == passages);
        let first = alike.clone().next();
        if let Some((same, ..)) = alike.find(|(_, reasons, _)| reasons == why) {
            *why = vec![format!("the same as {same}, in the same passages")];
            passages.clear();
        } else if let Some((first, ..)) = first {
            why.push(format!("in the same passages as {first}"));
            passages.clear();
        }
        warned.push(said);
    }
    progress(event);
}

/// `event` as part `n` of `parts` that report the same thing one after the
/// other: the fraction called `what` is then the fraction of them all, and
/// a step that encodes two streams fills its bar once rather than twice.
fn share(event: Event, what: &str, n: usize, parts: usize) -> Event {
    match event {
        Event::Fraction {
            what: said,
            done,
            total: Some(total),
            unit: Unit::Ratio,
        } if parts > 1 && total > 0 && said == what => {
            Event::ratio(said, (n as f64 + done as f64 / total as f64) / parts as f64)
        }
        event => event,
    }
}

/// The end of a run that wrote its tracks: the job's temporaries go, unless
/// they are kept, and then the run's log is copied beside each track, under
/// its name with `.log` — a run that wrote two has one log, and each track
/// keeps a copy, wherever it is moved to. The job's own log goes last, once
/// everything the run said is in the copies: until then it is the run's
/// only record, and a cleanup that fails writes its failure there (see
/// [`run`]).
fn finish(
    keep_work: bool,
    clean: impl FnOnce() -> Result<()>,
    job_dir: &Path,
    outputs: &[PathBuf],
    log: &RunLog,
    progress: Progress,
) -> Result<()> {
    if !keep_work {
        // Tens of gigabytes a film, and nothing in them the track needs.
        clean()?;
        progress(Event::message(format!(
            "removed the job's temporaries from {} (keep_work: true keeps them)",
            job_dir.display()
        )));
    }
    let Some(path) = log.path() else {
        return Ok(());
    };
    let beside: Vec<PathBuf> = outputs
        .iter()
        .map(|output| output.with_extension("log"))
        .collect();
    // Every line first, so that each copy holds them all.
    for beside in &beside {
        progress(Event::message(format!(
            "the run's log: {}",
            beside.display()
        )));
    }
    let mut copied = !beside.is_empty();
    for beside in &beside {
        if let Err(e) = std::fs::copy(&path, beside) {
            copied = false;
            progress(Event::message(format!(
                "the log could not be copied to {} ({e}); it stays in {}",
                beside.display(),
                path.display()
            )));
        }
    }
    if copied && !keep_work {
        let _ = std::fs::remove_file(&path);
        // All the job's directory held by now.
        let _ = std::fs::remove_dir(job_dir);
    }
    Ok(())
}

/// The signature of the dub's stems for this manifest.
pub(crate) fn signature_dub(manifest: &Manifest) -> String {
    separate::signature(
        &manifest.model_dub,
        &manifest.source,
        manifest.dub.index,
        manifest.seconds,
        manifest.start,
        separate::mode_dub(manifest.pairs),
    )
}

/// The signature of the original's stems for this manifest.
pub(crate) fn signature_original(manifest: &Manifest) -> String {
    separate::signature(
        &manifest.model_original,
        &manifest.source,
        manifest.original.index,
        manifest.seconds,
        manifest.start,
        separate::mode_original(manifest.pairs),
    )
}

/// Make a separation's directory this run's before its first element.
///
/// Stems made for another model or another track are not this run's; they
/// go before anything trusts their length. The signature is recorded right
/// away rather than when the step ends, so a separation interrupted halfway
/// — a GPU reset, a closed laptop — keeps the elements it finished and the
/// next run only does the rest: recorded at the end, an unfinished step
/// looked like another run's, and hours of stems were thrown away.
fn claim(job: &mut Job, stage: separate::Stage, signature: &str) -> Result<()> {
    let dir = job.separate_dir();
    let state = match stage {
        separate::Stage::Original => &mut job.manifest.separate_original,
        separate::Stage::Dub => &mut job.manifest.separate_dub,
    };
    if state.as_ref().is_some_and(|s| s.signature == signature) {
        return Ok(());
    }
    separate::clear(&dir, stage)?;
    // Nothing measured yet: no element, no loudness (0 is "not measured").
    *state = Some(SeparateState {
        signature: signature.to_string(),
        elements: Vec::new(),
        made_with: Vec::new(),
        unrecorded: None,
        lkfs: 0.0,
        identical: None,
    });
    job.save()
}

/// The earliest finished step whose files are no longer all there.
///
/// The manifest says how far a run got; the disk says whether what it got
/// is still there. A stem someone deleted, a directory a cleaner emptied,
/// a file a full disk left half-written: the step that made it runs again
/// rather than the next one reading a hole.
fn gone(job: &Job, progress: Progress) -> Option<Step> {
    let complain = |step: Step, what: &str| {
        progress(Event::message(format!(
            "{what} — step {}/{} ({}) runs again",
            step.number(),
            Step::ALL.len(),
            step.label()
        )));
        Some(step)
    };
    match &job.manifest.extract {
        Some(state)
            if !extract::complete(&job.extract_dir(), state.elements(), &state.dub_channels) =>
        {
            return complain(Step::Extract, "the extraction's files are not all there");
        }
        None if job.manifest.done > 0 => {
            return complain(Step::Extract, "the manifest records no extraction");
        }
        _ => {}
    }
    for (step, stage, state) in [
        (
            Step::SeparateOriginal,
            separate::Stage::Original,
            &job.manifest.separate_original,
        ),
        (
            Step::SeparateDub,
            separate::Stage::Dub,
            &job.manifest.separate_dub,
        ),
    ] {
        if let Some(state) = state
            && !separate::complete(job, stage, &state.elements)
        {
            return complain(step, "some of the separated stems are not there");
        }
    }
    if let Some(state) = &job.manifest.separate_original
        && !separate::at_depth(job, &state.elements)
    {
        return complain(
            Step::SeparateOriginal,
            "the original's elements carry bits below the depth it was mastered at",
        );
    }
    if let Some(state) = &job.manifest.master {
        let header = job
            .master_dir()
            .join(master::REVOICED)
            .with_extension("atmos");
        let whole = MasterSet::read(&header).is_ok()
            && state
                .inputs
                .iter()
                .all(|input| wav::holds(&job.dir.join(input), state.frames));
        if !whole {
            return complain(Step::Master, "the re-voiced master set is not all there");
        }
        if !placed_as_now(job, &header) {
            return complain(
                Step::Master,
                "the re-voiced master set places the voices elsewhere than this version does",
            );
        }
    }
    // The step makes again only the streams that are gone.
    if job
        .manifest
        .encodes
        .iter()
        .any(|state| !on_disk(job, state))
    {
        return complain(Step::Encode, "an encoded stream is not there");
    }
    let written = &job.manifest.outputs;
    if !written.is_empty() {
        // Old encoder aliases still parse, but a completed job may have
        // written its track under a different name. Reuse the stream.
        if *written != job.outputs() {
            return complain(Step::Remux, "the output path has changed");
        }
        if !written.iter().all(|output| output.is_file()) {
            return complain(
                Step::Remux,
                "a track that was written is not there any more",
            );
        }
    }
    None
}

/// Where the dub's voices go: what its separation decided, on what the
/// master can carry them on — its bed's surrounds most of all.
fn placement(job: &Job) -> Result<Vec<VoiceObject>> {
    let dub = job
        .manifest
        .separate_dub
        .as_ref()
        .ok_or_else(|| Error::msg("the dub's separation recorded nothing"))?;
    let original = MasterSet::find(&job.extract_dir())?;
    let bed: Vec<&str> = original.bed().map(|c| c.name.as_str()).collect();
    Ok(voices::voice_objects(
        dub.identical.unwrap_or(false),
        &dub.elements,
        &bed,
    ))
}

/// Whether the re-voiced master set at `header` puts its voices where this
/// version would. The placement is code, not a parameter the manifest
/// compares, so a master set written before it changed would otherwise be
/// encoded again as it was — and refused again the same way. Anything that
/// cannot be read here is left to the steps that read it for real.
fn placed_as_now(job: &Job, header: &std::path::Path) -> bool {
    let (Ok(placed), Ok(set)) = (placement(job), MasterSet::read(header)) else {
        return true;
    };
    let Ok(trajectories) = Trajectories::read(&set.metadata) else {
        return true;
    };
    let objects: Vec<u32> = set.objects().map(|c| c.id).collect();
    let Some(voices) = objects
        .len()
        .checked_sub(placed.len())
        .map(|n| &objects[n..])
    else {
        return false;
    };
    voices.iter().zip(&placed).all(|(id, voice)| {
        trajectories.of(*id).first().is_some_and(|(_, at)| {
            at.iter()
                .zip(&voice.position)
                .all(|(a, b)| (a - b).abs() < 1e-6)
        })
    })
}

/// « 1/6 extraction », the line a step opens with.
fn announce(step: Step, progress: Progress) {
    progress(Event::Step {
        number: step.number(),
        total: Step::ALL.len() as u32,
        label: step.label().to_string(),
    });
}

/// That `step` took `seconds`.
fn took(step: Step, seconds: f64, earlier: bool) -> Event {
    Event::Took {
        number: step.number(),
        total: Step::ALL.len() as u32,
        label: step.label().to_string(),
        seconds,
        earlier,
    }
}

/// How long each step an earlier run did took — the ones before `from`, or
/// every one when the job is done — as the manifest recorded it. A resumed
/// run's account then holds the job's whole time, not only its own part.
fn tell_earlier(manifest: &Manifest, from: Option<Step>, progress: Progress) {
    for step in Step::ALL {
        if from.is_some_and(|from| step >= from) {
            break;
        }
        if let Some(seconds) = manifest.durations.get(&step.number().to_string()) {
            progress(took(step, *seconds, true));
        }
    }
}

/// The two tracks a run works on: the ones asked for, or the ones the
/// ranking picks.
pub fn choose<'a>(media: &'a Media, options: &Options) -> Result<(&'a AudioTrack, &'a AudioTrack)> {
    let original = match options.original {
        Some(index) => {
            let track = media.track(index)?;
            if !track.is_spatial() {
                return Err(Error::msg(format!(
                    "track {index} ({}, {}) carries no scene to re-voice{}",
                    track.codec.name(),
                    track.layout(),
                    match &track.probe_error {
                        Some(why) => format!(" — the decoder said: {why}"),
                        None => String::new(),
                    }
                )));
            }
            track
        }
        None => tracks::original(media)?,
    };
    let dub = match options.dub {
        Some(index) => media.track(index)?,
        None => tracks::dub(media)?,
    };
    if dub.index == original.index {
        return Err(Error::msg(format!(
            "track {} cannot be both the original and the dub",
            dub.index
        )));
    }
    if dub.is_spatial() {
        return Err(Error::msg(format!(
            "track {} carries a scene ({}); only its channels would be taken, and a dub is a channel track",
            dub.index,
            dub.spatial.as_ref().map(|s| s.label.as_str()).unwrap_or("")
        )));
    }
    Ok((original, dub))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_series_checks_for_shared_work_directories_before_starting() {
        let options = |path: &str| Options {
            source: path.into(),
            ..Default::default()
        };
        let config = Config::default();
        assert!(check_series(&config, &[options("a/input.mkv"), options("b/input.mkv")]).is_err());
        assert!(check_series(&config, &[options("first.mkv"), options("second.mkv")]).is_ok());
        // A film and a trial of it have one each.
        let trial = Options {
            seconds: Some(60.0),
            ..options("first.mkv")
        };
        assert!(check_series(&config, &[options("first.mkv"), trial]).is_ok());
    }

    use crate::config::IamfCodec;
    use crate::job::tests::manifest;
    #[cfg(unix)]
    use crate::job::versioned;
    use crate::outside::Outside;
    use crate::runlog::FILE_NAME;
    use std::fs;

    #[test]
    fn the_log_is_copied_last_and_kept_when_the_cleanup_fails() {
        let dir = std::env::temp_dir().join(format!("omnifrog-finish-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let job = dir.join("job");
        fs::create_dir_all(&job).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        let output = dir.join("out").join("film.Omnifrog.mka");
        let beside = output.with_extension("log");
        let log = RunLog::new();
        log.open(&job.join(FILE_NAME));
        log.note("separated");
        let progress = |event: Event| log.record(&event);

        // The cleanup fails: nothing is copied, and the job's log, still
        // there, says why once `run` adds it.
        let failed = finish(
            false,
            || Err(Error::msg("permission denied")),
            &job,
            std::slice::from_ref(&output),
            &log,
            &progress,
        )
        .unwrap_err();
        log.note(&format!("failed: {failed}"));
        let kept = fs::read_to_string(job.join(FILE_NAME)).unwrap();
        assert!(kept.contains("failed: permission denied"), "{kept}");
        assert!(!beside.exists());

        // It succeeds: everything said is beside the track, the cleanup's
        // line and the log's own included, and the job's directory is gone.
        finish(
            false,
            || Ok(()),
            &job,
            std::slice::from_ref(&output),
            &log,
            &progress,
        )
        .unwrap();
        let copied = fs::read_to_string(&beside).unwrap();
        assert!(copied.contains("removed the job's temporaries"), "{copied}");
        assert!(copied.contains("the run's log: "), "{copied}");
        assert!(!job.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_kept_job_keeps_its_log_and_gets_the_copy_too() {
        let dir = std::env::temp_dir().join(format!("omnifrog-keep-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let job = dir.join("job");
        fs::create_dir_all(&job).unwrap();
        let output = dir.join("film.mka");
        let log = RunLog::new();
        log.open(&job.join(FILE_NAME));
        let progress = |event: Event| log.record(&event);
        let cleaned = std::cell::Cell::new(false);
        finish(
            true,
            || {
                cleaned.set(true);
                Ok(())
            },
            &job,
            std::slice::from_ref(&output),
            &log,
            &progress,
        )
        .unwrap();
        assert!(!cleaned.get());
        assert!(job.join(FILE_NAME).is_file());
        assert!(output.with_extension("log").is_file());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_run_that_wrote_two_tracks_leaves_its_log_beside_each() {
        let dir = std::env::temp_dir().join(format!("omnifrog-two-logs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let job = dir.join("job");
        fs::create_dir_all(&job).unwrap();
        let outputs = [dir.join("film-hz.mka"), dir.join("film-iamf.mka")];
        let log = RunLog::new();
        log.open(&job.join(FILE_NAME));
        let progress = |event: Event| log.record(&event);
        finish(false, || Ok(()), &job, &outputs, &log, &progress).unwrap();
        // Each copy holds everything said, the other's line included.
        for output in &outputs {
            let copied = fs::read_to_string(output.with_extension("log")).unwrap();
            assert!(copied.contains("film-hz.log"), "{copied}");
            assert!(copied.contains("film-iamf.log"), "{copied}");
        }
        assert!(!job.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A job in a directory of its own that names `encoders`.
    fn job_encoding(name: &str, encoders: &str) -> Job {
        let work = std::env::temp_dir().join(format!("omnifrog-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&work);
        let mut m = manifest();
        m.encoders = encoders.parse().unwrap();
        // Nothing of the earlier steps on disk: only the encode is looked at.
        m.done = 0;
        let config = Config {
            work_dir: Some(work),
            ..Config::default()
        };
        let job = Job::new(&config, m);
        fs::create_dir_all(job.master_dir()).unwrap();
        job
    }

    /// An encoder that writes its stream and says how far it got.
    fn written(job: &Job, track: Track, progress: Progress) -> Result<encode::Encoded> {
        let stream = encode::stream(job, track);
        fs::write(&stream, track.code()).unwrap();
        progress(Event::ratio("encoding", 0.5));
        Ok(encode::Encoded {
            stream,
            log: job.master_dir().join("log"),
            summary: format!("by {}", track.code()),
            depth: None,
            outside: None,
        })
    }

    /// Two tracks past their bounds in the same passages: they are listed
    /// once, and what only one is refused for is said.
    #[test]
    fn a_track_keeps_its_own_reasons_when_the_passages_are_another_s() {
        use crate::outside::tests::{DRIFT, LIST};
        let job = job_encoding("reasons", "hz,iamf");
        let clipped = "error: overlay: 12 samples went outside the codec's domain".to_string();
        let drift = DRIFT.to_string();
        let mut warned = Vec::new();
        let events = std::sync::Mutex::new(Vec::new());
        for (track, refusals) in job
            .manifest
            .tracks()
            .into_iter()
            .zip([vec![&drift], vec![&drift, &clipped]])
        {
            let state = EncodeState {
                encoder: track.encoder,
                codec: track.codec,
                stream: "vf".into(),
                summary: String::new(),
                depth: None,
                options: None,
                outside: Some(Outside::new(&refusals, Some(LIST))),
            };
            warn(&job, &state, &mut warned, &|event| {
                events.lock().unwrap().push(event)
            });
        }
        let events = events.into_inner().unwrap();
        let Event::Warning { why, passages, .. } = &events[1] else {
            panic!("a warning")
        };
        assert!(passages.is_empty());
        assert!(why[0].contains("from where it asked to be"), "{why:?}");
        assert!(why[1].contains("12 samples"), "{why:?}");
        assert!(
            why.last()
                .unwrap()
                .starts_with("in the same passages as TrueHD Atmos"),
            "{why:?}"
        );
    }

    #[test]
    fn a_kept_stream_warns_in_every_run_and_lists_its_passages_once() {
        use crate::outside::tests::{DRIFT, LIST};
        let mut job = job_encoding("warned", "hz,iamf");
        let outside = Outside::new(&[&DRIFT.to_string()], Some(LIST));
        // The first run makes both, the second keeps both.
        for run in 0..2 {
            let events = std::sync::Mutex::new(Vec::new());
            let progress = |event: Event| events.lock().unwrap().push(event);
            encode_each(
                &mut job,
                |job, track, progress| {
                    assert_eq!(run, 0, "{track:?} was kept");
                    let mut encoded = written(job, track, progress)?;
                    encoded.outside = Some(outside.clone());
                    Ok(encoded)
                },
                &progress,
            )
            .unwrap();
            let warnings: Vec<_> = events
                .into_inner()
                .unwrap()
                .into_iter()
                .filter_map(|event| match event {
                    Event::Warning { why, passages, .. } => Some((why, passages.len())),
                    _ => None,
                })
                .collect();
            assert_eq!(warnings.len(), 2, "run {run}");
            assert_eq!(warnings[0].1, 1);
            assert_eq!(warnings[1].1, 0);
            assert!(warnings[1].0[0].starts_with("the same as TrueHD Atmos"));
        }
        fs::remove_dir_all(&job.dir).unwrap();
    }

    #[test]
    fn the_encode_step_makes_a_stream_for_each_encoder_of_the_run() {
        let mut job = job_encoding("each", "hz,iamf");
        let events = std::sync::Mutex::new(Vec::new());
        let progress = |event: Event| events.lock().unwrap().push(event);
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            &mut job,
            |job, track, progress| {
                asked.borrow_mut().push(track.encoder);
                written(job, track, progress)
            },
            &progress,
        )
        .unwrap();
        assert_eq!(*asked.borrow(), [Encoder::Hz, Encoder::Iamf]);
        let streams: Vec<_> = job
            .manifest
            .encodes
            .iter()
            .map(|state| (state.encoder, state.stream.clone()))
            .collect();
        assert_eq!(
            streams,
            [
                (Encoder::Hz, PathBuf::from("3.master/vf.thd")),
                (Encoder::Iamf, PathBuf::from("3.master/vf.mka"))
            ]
        );
        // One bar for the step: each encoder fills its half of it.
        let said: Vec<Event> = events
            .into_inner()
            .unwrap()
            .into_iter()
            .filter(|event| matches!(event, Event::Fraction { .. }))
            .collect();
        assert_eq!(
            said,
            [
                Event::ratio("encoding", 0.25),
                Event::ratio("encoding", 0.75)
            ]
        );
        fs::remove_dir_all(&job.dir).unwrap();
    }

    #[test]
    fn a_dts_track_is_announced_as_what_its_options_make_it() {
        for (options, expected) in [
            ("", "DTS-HD Master Audio with DTS:X 7.1.4 by harlettizer"),
            ("--layout 7.1", "DTS-HD Master Audio 7.1 by harlettizer"),
        ] {
            let mut job = job_encoding("announced", "hz,dtsx");
            job.manifest.dts_opts = options.into();
            // The run that makes it, then one that finds it made.
            for announced in ["track 2/2: ", "kept "] {
                let said = std::sync::Mutex::new(Vec::new());
                encode_each(&mut job, written, &|event| {
                    if let Event::Message { text } = event {
                        said.lock().unwrap().push(text);
                    }
                })
                .unwrap();
                let said = said.into_inner().unwrap();
                let line = said
                    .iter()
                    .find(|line| line.starts_with(announced) && line.contains("DTS"))
                    .unwrap_or_else(|| panic!("no {announced}line: {said:?}"));
                assert!(line.contains(expected), "{line}");
            }
            fs::remove_dir_all(&job.dir).unwrap();
        }
    }

    #[test]
    fn both_iamf_codecs_are_encoded_side_by_side() {
        let mut job = job_encoding("codecs", "iamf");
        job.manifest.iamf_codecs = "flac,opus".parse().unwrap();
        encode_each(&mut job, written, &|_| {}).unwrap();
        let streams: Vec<&Path> = job
            .manifest
            .encodes
            .iter()
            .map(|state| state.stream.as_path())
            .collect();
        assert_eq!(
            streams,
            [
                Path::new("3.master/vf.mka"),
                Path::new("3.master/vf-opus.mka")
            ]
        );
        assert_eq!(gone(&job, &|_| {}), None);
        // The Opus one lost is the only one made again.
        fs::remove_file(job.dir.join("3.master/vf-opus.mka")).unwrap();
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            &mut job,
            |job, track, progress| {
                asked.borrow_mut().push(track.code());
                written(job, track, progress)
            },
            &|_| {},
        )
        .unwrap();
        assert_eq!(*asked.borrow(), ["iamf-opus"]);
        fs::remove_dir_all(&job.dir).unwrap();
    }

    /// A run had one IAMF codec, and its Opus stream where the FLAC one is
    /// now written: asked for both, it keeps the Opus one, moved out of the
    /// way before the FLAC one is encoded.
    #[test]
    fn an_opus_stream_from_a_run_of_one_codec_makes_way_for_the_flac_one() {
        let mut job = job_encoding("one-codec", "iamf");
        let mut previous = job.manifest.clone();
        previous.iamf_codecs = IamfCodec::Opus.into();
        previous.done = Step::Encode.number();
        let options = previous.encoder_options(previous.tracks()[0]);
        fs::write(job.dir.join("3.master/vf.mka"), b"opus").unwrap();
        previous.encodes = vec![EncodeState {
            encoder: Encoder::Iamf,
            codec: None,
            stream: "3.master/vf.mka".into(),
            summary: "made then".into(),
            depth: None,
            options: Some(options),
            outside: None,
        }];
        job.manifest.iamf_codecs = "flac,opus".parse().unwrap();
        job.manifest.carry_over(&previous);
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            &mut job,
            |job, track, progress| {
                asked.borrow_mut().push(track.code());
                written(job, track, progress)
            },
            &|_| {},
        )
        .unwrap();
        assert_eq!(*asked.borrow(), ["iamf"]);
        assert_eq!(
            fs::read(job.dir.join("3.master/vf-opus.mka")).unwrap(),
            b"opus"
        );
        assert_ne!(fs::read(job.dir.join("3.master/vf.mka")).unwrap(), b"opus");
        fs::remove_dir_all(&job.dir).unwrap();
    }

    #[test]
    fn a_failed_second_encode_keeps_the_first_for_the_next_run() {
        let mut job = job_encoding("second-fails", "hz,iamf");
        let failed = encode_each(
            &mut job,
            |job, track, progress| match track.encoder {
                Encoder::Iamf => Err(Error::msg("harlettizer refused the overlay")),
                _ => written(job, track, progress),
            },
            &|_| {},
        );
        assert!(failed.is_err());
        // On disk already, not only in this run's memory.
        let (saved, _) = job.previous();
        let saved = saved.unwrap();
        assert_eq!(saved.encodes.len(), 1);
        assert_eq!(saved.encodes[0].encoder, Encoder::Hz);

        // The next run: only what is missing is encoded.
        let mut next = Job::new(
            &Config {
                work_dir: job.dir.parent().map(Path::to_path_buf),
                ..Config::default()
            },
            job.manifest.clone(),
        );
        next.manifest.carry_over(&saved);
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            &mut next,
            |job, track, progress| {
                asked.borrow_mut().push(track.encoder);
                written(job, track, progress)
            },
            &|_| {},
        )
        .unwrap();
        assert_eq!(*asked.borrow(), [Encoder::Iamf]);
        assert_eq!(next.manifest.encodes.len(), 2);
        assert_eq!(next.manifest.encodes[0].encoder, Encoder::Hz);
        fs::remove_dir_all(&job.dir).unwrap();
    }

    #[test]
    fn a_kept_stream_that_is_gone_or_another_encoders_is_made_again() {
        let mut job = job_encoding("gone-stream", "iamf,hz");
        let state = |encoder: Encoder, stream: &str| EncodeState {
            encoder,
            codec: None,
            stream: stream.into(),
            summary: String::new(),
            depth: None,
            options: None,
            outside: None,
        };
        // Recorded and no longer there; and one of an encoder not asked for.
        job.manifest.encodes = vec![
            state(Encoder::Hz, "3.master/vf.thd"),
            state(Encoder::Dee, "3.master/vf-dee.thd"),
        ];
        fs::write(job.dir.join("3.master/vf-dee.thd"), b"dee").unwrap();
        assert_eq!(gone(&job, &|_| {}), Some(Step::Encode));
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            &mut job,
            |job, track, progress| {
                asked.borrow_mut().push(track.encoder);
                written(job, track, progress)
            },
            &|_| {},
        )
        .unwrap();
        // Both, in the run's order, which is the order they are recorded in.
        assert_eq!(*asked.borrow(), [Encoder::Iamf, Encoder::Hz]);
        let recorded: Vec<Encoder> = job.manifest.encodes.iter().map(|s| s.encoder).collect();
        assert_eq!(recorded, [Encoder::Iamf, Encoder::Hz]);
        assert_eq!(gone(&job, &|_| {}), None);
        fs::remove_dir_all(&job.dir).unwrap();
    }

    /// Encode with [`written`], checking as each encoder starts that no
    /// record on disk points at the stream it is about to write. The
    /// encoders asked, in order.
    fn encode_checked(job: &mut Job) -> Vec<Encoder> {
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            job,
            |job, track, progress| {
                asked.borrow_mut().push(track.encoder);
                let own = encode::stream(job, track);
                let saved = job.previous().0.unwrap();
                for state in &saved.encodes {
                    assert_ne!(job.dir.join(&state.stream), own, "{track:?}");
                }
                written(job, track, progress)
            },
            &|_| {},
        )
        .unwrap();
        asked.into_inner()
    }

    #[test]
    fn no_record_points_at_a_stream_while_it_is_written() {
        // Gone, empty, or recorded somewhere no version writes it.
        for (name, stream, holds) in [
            ("record-gone", "3.master/vf.thd", None),
            ("record-empty", "3.master/vf.thd", Some("")),
            ("record-elsewhere", "3.master/vf.mka", Some("stream")),
        ] {
            let mut job = job_encoding(name, "iamf,hz");
            job.manifest.encodes = vec![EncodeState {
                encoder: Encoder::Hz,
                codec: None,
                stream: stream.into(),
                summary: String::new(),
                depth: None,
                options: None,
                outside: None,
            }];
            if let Some(holds) = holds {
                fs::write(job.dir.join(stream), holds).unwrap();
            }
            // What the run saves before its first step.
            job.save().unwrap();
            assert_eq!(encode_checked(&mut job), [Encoder::Iamf, Encoder::Hz]);
            fs::remove_dir_all(&job.dir).unwrap();
        }
    }

    /// A job 0.1.0 finished with Dee, its stream at `vf.thd` and recorded
    /// without its options, as a run naming `encoders` picks it up.
    fn job_left_by_an_earlier_dee(name: &str, encoders: &str) -> Job {
        let mut job = job_encoding(name, encoders);
        let mut previous = job.manifest.clone();
        previous.encoders = Encoder::Dee.into();
        previous.done = Step::Remux.number();
        previous.encodes = vec![EncodeState {
            encoder: Encoder::Dee,
            codec: None,
            stream: "3.master/vf.thd".into(),
            summary: String::new(),
            depth: None,
            options: None,
            outside: None,
        }];
        fs::write(job.dir.join("3.master/vf.thd"), b"dee's own").unwrap();
        job.manifest.carry_over(&previous);
        job.save().unwrap();
        job
    }

    /// The streams `job` records on disk, and what each file holds.
    fn recorded(job: &Job) -> Vec<(Encoder, PathBuf, String)> {
        let saved = job.previous().0.unwrap();
        saved
            .encodes
            .into_iter()
            .map(|state| {
                let holds = fs::read_to_string(job.dir.join(&state.stream)).unwrap();
                (state.encoder, state.stream, holds)
            })
            .collect()
    }

    #[test]
    fn a_dee_stream_an_earlier_version_left_is_moved_and_not_made_again() {
        // Dee is not asked again, wherever it is named: it may not even be
        // installed any more.
        for (name, encoders, other, path) in [
            ("dee-iamf", "dee,iamf", Encoder::Iamf, "3.master/vf.mka"),
            ("dee-hz", "dee,hz", Encoder::Hz, "3.master/vf.thd"),
            ("hz-dee", "hz,dee", Encoder::Hz, "3.master/vf.thd"),
        ] {
            let mut job = job_left_by_an_earlier_dee(name, encoders);
            assert_eq!(encode_checked(&mut job), [other], "{encoders}");
            job.save().unwrap();
            let mut expected = vec![
                (
                    Encoder::Dee,
                    PathBuf::from("3.master/vf-dee.thd"),
                    "dee's own".to_string(),
                ),
                (other, PathBuf::from(path), other.code().to_string()),
            ];
            if encoders.starts_with("hz") {
                expected.reverse();
            }
            assert_eq!(recorded(&job), expected, "{encoders}");
            fs::remove_dir_all(&job.dir).unwrap();
        }
    }

    #[test]
    fn a_dee_stream_moved_is_recorded_before_the_next_encoder_starts() {
        let mut job = job_left_by_an_earlier_dee("dee-moved", "hz,dee");
        let failed = encode_each(
            &mut job,
            |job, encoder, _| {
                fs::write(encode::stream(job, encoder), b"partial").unwrap();
                Err(Error::msg("stopped"))
            },
            &|_| {},
        );
        assert!(failed.is_err());
        assert_eq!(
            recorded(&job),
            [(
                Encoder::Dee,
                PathBuf::from("3.master/vf-dee.thd"),
                "dee's own".to_string()
            )]
        );
        fs::remove_dir_all(&job.dir).unwrap();
    }

    #[test]
    fn a_dee_stream_that_cannot_be_moved_is_made_again() {
        // Kept recorded where it is, harlettizer would write over it and
        // both tracks would be harlettizer's.
        let mut job = job_left_by_an_earlier_dee("dee-stuck", "hz,dee");
        let taken = encode::stream(&job, Encoder::Dee);
        fs::create_dir_all(taken.join("in-the-way")).unwrap();
        let asked = std::cell::RefCell::new(Vec::new());
        encode_each(
            &mut job,
            |job, track, progress| {
                if asked.borrow().is_empty() {
                    assert!(job.previous().0.unwrap().encodes.is_empty());
                    fs::remove_dir_all(&taken).unwrap();
                }
                asked.borrow_mut().push(track.encoder);
                written(job, track, progress)
            },
            &|_| {},
        )
        .unwrap();
        assert_eq!(*asked.borrow(), [Encoder::Hz, Encoder::Dee]);
        for (encoder, _, holds) in recorded(&job) {
            assert_eq!(holds, encoder.code());
        }
        fs::remove_dir_all(&job.dir).unwrap();
    }

    #[test]
    fn a_kept_stream_is_no_part_of_the_encode_steps_bar() {
        // Whichever of the two is kept, the other fills the bar.
        for (name, kept) in [("bar-first", Encoder::Hz), ("bar-second", Encoder::Iamf)] {
            let mut job = job_encoding(name, "hz,iamf");
            let stream = encode::stream(&job, kept);
            fs::write(&stream, b"stream").unwrap();
            job.manifest.encodes = vec![EncodeState {
                encoder: kept,
                codec: kept.is_iamf().then_some(IamfCodec::Flac),
                stream: stream.strip_prefix(&job.dir).unwrap().to_path_buf(),
                summary: String::new(),
                depth: None,
                options: None,
                outside: None,
            }];
            let events = std::sync::Mutex::new(Vec::new());
            encode_each(
                &mut job,
                |job, encoder, progress| {
                    progress(Event::ratio("encoding", 0.0));
                    let encoded = written(job, encoder, progress);
                    progress(Event::ratio("encoding", 1.0));
                    encoded
                },
                &|event| events.lock().unwrap().push(event),
            )
            .unwrap();
            let mut events = events.into_inner().unwrap();
            // The track is still counted among the run's.
            let track = if kept == Encoder::Hz {
                "track 2/2"
            } else {
                "track 1/2"
            };
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, Event::Message { text, .. } if text.starts_with(track))),
                "{events:?}"
            );
            events.retain(|event| matches!(event, Event::Fraction { .. }));
            assert_eq!(
                events,
                [0.0, 0.5, 1.0].map(|done| Event::ratio("encoding", done))
            );
            fs::remove_dir_all(&job.dir).unwrap();
        }
    }

    #[test]
    fn a_run_with_one_encoder_reports_its_progress_as_it_is() {
        let event = Event::ratio("encoding", 0.4);
        assert_eq!(share(event.clone(), "encoding", 0, 1), event);
        // Only the fraction the parts share: another is the step's own.
        let other = Event::bytes("interleaving", 3, Some(8));
        assert_eq!(share(other.clone(), "encoding", 1, 2), other);
        assert_eq!(
            share(Event::ratio("remuxing", 1.0), "remuxing", 1, 2),
            Event::ratio("remuxing", 1.0)
        );
        assert_eq!(
            share(Event::ratio("remuxing", 1.0), "remuxing", 0, 2),
            Event::ratio("remuxing", 0.5)
        );
    }

    #[test]
    fn a_track_named_for_the_old_bed_encoder_is_remuxed_once() {
        let dir = std::env::temp_dir().join(format!("omnifrog-bed-name-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut m = crate::job::tests::manifest();
        // Exercise the file check in isolation, with no extraction on disk.
        m.done = 0;
        m.out_dir = Some(dir.clone());
        m.encoders = serde_yaml_ng::from_str("iamf-lit").unwrap();
        let mut job = Job::new(&Config::default(), m);
        let old = dir.join(job.output_names()[0].replace("iamf-bed", "iamf-lit"));
        fs::write(&old, b"old track").unwrap();
        job.manifest.outputs = vec![old.clone()];
        assert_eq!(gone(&job, &|_| {}), Some(Step::Remux));
        fs::write(&job.outputs()[0], b"new track").unwrap();
        job.manifest.outputs = job.outputs();
        assert_eq!(gone(&job, &|_| {}), None);
        assert!(old.is_file());
        fs::remove_dir_all(dir).unwrap();
    }

    /// A resumed run first says how long each step an earlier run did
    /// took, from the manifest, so that its account holds the whole job;
    /// a step with no time recorded is left out rather than given nought.
    #[test]
    fn a_resumed_run_tells_what_the_earlier_steps_took() {
        let mut manifest = crate::job::tests::manifest();
        manifest.durations = [("1", 893.4), ("2", 773.6), ("4", 38.7)]
            .into_iter()
            .map(|(step, seconds)| (step.to_string(), seconds))
            .collect();
        let told = |from: Option<Step>| {
            let events = std::sync::Mutex::new(Vec::new());
            tell_earlier(&manifest, from, &|event| events.lock().unwrap().push(event));
            events.into_inner().unwrap()
        };

        let before_the_dub = told(Some(Step::SeparateDub));
        assert_eq!(
            before_the_dub,
            [
                took(Step::Extract, 893.4, true),
                took(Step::SeparateOriginal, 773.6, true)
            ]
        );
        assert_eq!(
            before_the_dub[1].took_line().unwrap(),
            "2/6 dialogue out of the original took 12:53, in an earlier run"
        );
        // From the first step, nothing was done before; done, every step.
        assert!(told(Some(Step::Extract)).is_empty());
        assert_eq!(told(None).len(), 3);
    }

    /// A master set's header with a 5.1 bed — side surrounds only — and
    /// the objects `objects`.
    fn header(name: &str, objects: &[u32]) -> String {
        let mut text = format!(
            "version: 0.5.1\npresentations:\n  - type: home\n    simplified: false\n    \
             metadata: {name}.atmos.metadata\n    audio: {name}.atmos.audio\n    offset: 0.0\n    \
             fps: 24\n    scBedConfiguration: [0, 1, 2, 3, 4, 5]\n    bedInstances:\n      - channels:\n"
        );
        for (id, channel) in ["L", "R", "C", "LFE", "Lss", "Rss"].iter().enumerate() {
            text.push_str(&format!(
                "          - channel: {channel}\n            ID: {id}\n"
            ));
        }
        text.push_str("    objects:\n");
        for id in objects {
            text.push_str(&format!("      - ID: {id}\n"));
        }
        text
    }

    /// A job whose dub is a 5.1 of independent channels over a 5.1 master,
    /// with a re-voiced master set placing the voices at `at`.
    fn job_with_voices_at(name: &str, at: &[[i32; 3]; 5]) -> Job {
        let work =
            std::env::temp_dir().join(format!("omnifrog-pipeline-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&work);
        let mut m = manifest();
        m.separate_dub = Some(SeparateState {
            signature: String::new(),
            elements: ["L", "C", "R", "Rss", "Lss"].map(String::from).to_vec(),
            made_with: Vec::new(),
            unrecorded: None,
            lkfs: 0.0,
            identical: Some(false),
        });
        let config = Config {
            work_dir: Some(work),
            ..Config::default()
        };
        let job = Job::new(&config, m);
        fs::create_dir_all(job.extract_dir()).unwrap();
        fs::create_dir_all(job.master_dir()).unwrap();
        fs::write(job.extract_dir().join("vo.atmos"), header("vo", &[10])).unwrap();
        let voices = [16, 17, 18, 19, 20];
        fs::write(
            job.master_dir().join("vf.atmos"),
            header("vf", &[10, 16, 17, 18, 19, 20]),
        )
        .unwrap();
        let mut events = String::from("sampleRate: 48000\nevents:\n");
        events.push_str("  - ID: 10\n    samplePos: 0\n    active: true\n    pos: [0, 0, 1]\n");
        for (id, [x, y, z]) in voices.iter().zip(at) {
            events.push_str(&format!(
                "  - ID: {id}\n    samplePos: 0\n    active: true\n    pos: [{x}, {y}, {z}]\n"
            ));
        }
        fs::write(job.master_dir().join("vf.atmos.metadata"), events).unwrap();
        job
    }

    #[test]
    fn a_master_set_placed_by_an_older_version_is_made_again() {
        let (l, c, r) = ([-1, 1, 0], [0, 1, 0], [1, 1, 0]);
        let header = |job: &Job| job.master_dir().join("vf.atmos");
        // The surround voices at the back corners, where a 5.1 master has
        // nothing on the floor.
        let job = job_with_voices_at("older", &[l, c, r, [1, -1, 0], [-1, -1, 0]]);
        assert!(!placed_as_now(&job, &header(&job)));
        let _ = fs::remove_dir_all(&job.dir);
        // On its side pair, as this version places them.
        let job = job_with_voices_at("now", &[l, c, r, [1, 0, 0], [-1, 0, 0]]);
        assert!(placed_as_now(&job, &header(&job)));
        let _ = fs::remove_dir_all(&job.dir);
    }

    /// A series on programs that do nothing but write what they are asked,
    /// in order, in `said`. Nothing of it is near a GPU: the separation is
    /// MSST's, so nothing follows the extraction, and the fake decoder
    /// refuses to extract, which ends the series there.
    #[cfg(unix)]
    struct Fakes {
        tools: crate::fake::Tools,
        config: Config,
    }

    #[cfg(unix)]
    impl Fakes {
        fn new(name: &str) -> Self {
            let tools = crate::fake::Tools::new(name);
            let say = |what: &str| format!("echo {what} >> '{}/said'", tools.dir().display());
            let config = Config {
                work_dir: Some(tools.dir().join("work")),
                python: Some(tools.dir().join("no-python")),
                inference: crate::config::Inference::msst(),
                encoders: Encoder::Hz.into(),
                hz_opts: "--gpu hip".into(),
                keep_work: true,
                tools: crate::config::Tools {
                    ffprobe: Some(tools.script(
                        "ffprobe",
                        r#"echo '{"streams":[
{"index":0,"codec_type":"audio","codec_name":"truehd","channels":8,"tags":{"language":"eng"}},
{"index":1,"codec_type":"audio","codec_name":"ac3","channels":6,"tags":{"language":"fre"}}],
"format":{"duration":"1"}}'"#,
                    )),
                    ffmpeg: Some(tools.script("ffmpeg", "exit 0")),
                    harletty: Some(tools.script(
                        "harletty",
                        &format!(
                            r#"case " $* " in
*" info "*" truehd "*) echo '{{"schema":1,"channels":8,"spatial":{{"label":"scene"}}}}' ;;
*" info "*) echo '{{"schema":1,"channels":6}}' ;;
*) {}; exit 1 ;;
esac"#,
                            say("extract")
                        ),
                    )),
                    harlettizer: Some(tools.script(
                        "harlettizer",
                        &format!(
                            r#"case "$*" in
"encode-batch --help") echo HZB1; exit ;;
"encode --help") echo --mono-prefix; echo --overlay; exit ;;
--version) echo harlettizer; exit ;;
"encode --gpu hip --help") exit ;;
"encode --gpu cuda --help") exit 2 ;;
encode-batch) ;;
*) {}; exit 1 ;;
esac
{}
while read -r request; do
  {}
  out=${{request##*\"--out\",\"}}
  echo stream > "${{out%%\"*}}"
  printf '\000HZB1 OK\n' >&2
  printf '\000HZB1 OK\n'
done
sleep 0.2
{}"#,
                            say("alone"),
                            say("open"),
                            say("encode"),
                            say("closed")
                        ),
                    )),
                    mkvmerge: Some(tools.script(
                        "mkvmerge",
                        &format!("{}\necho track > \"$3\"", say("remux")),
                    )),
                    ..Default::default()
                },
                ..Default::default()
            };
            Self { tools, config }
        }

        fn film(&self, name: &str) -> Options {
            let source = self.tools.dir().join(name);
            fs::write(&source, b"film").unwrap();
            Options {
                source,
                ..Default::default()
            }
        }

        /// The job of `film`, as a run stopped before its encode left it.
        fn separated(&self, film: &Options) -> Job {
            let media = probe::media(&self.config, &film.source, &|_| {}).unwrap();
            let (original, dub) = choose(&media, film).unwrap();
            let catalogue = Catalogue::load().unwrap();
            let models = (
                catalogue.get(&self.config.models.vo).unwrap(),
                catalogue.get(&self.config.models.vf).unwrap(),
            );
            let mut m = Manifest::new(&media, original, dub, models, &self.config);
            m.done = Step::Master.number();
            m.seconds = film.seconds;
            m.start = film.starts_at();
            m.extract = Some(crate::job::ExtractState {
                source_codec: String::new(),
                elements: vec![10],
                objects: 1,
                dub_channels: Vec::new(),
                frames: 4,
                begin: None,
            });
            m.master = Some(MasterState {
                voices: 1,
                gain_db: 0.0,
                frames: 4,
                inputs: vec!["1.extract/vo_10.wav".into(), "3.master/voice_16.wav".into()],
                clipped: 0,
                duplicates: None,
            });
            let job = Job::new(&self.config, m);
            for (dir, name, objects, wave) in [
                (job.extract_dir(), "vo", &[10][..], "vo_10.wav"),
                (job.master_dir(), "vf", &[10, 16][..], "voice_16.wav"),
            ] {
                fs::create_dir_all(&dir).unwrap();
                fs::write(dir.join(format!("{name}.atmos")), header(name, objects)).unwrap();
                let mut out = Vec::new();
                let format = wav::Format {
                    channels: 1,
                    sample_rate: 48_000,
                    bits: 24,
                    float: false,
                    frames: 4,
                    data_offset: 0,
                };
                wav::write_header(&mut out, format).unwrap();
                out.extend([0; 12]);
                fs::write(dir.join(wave), out).unwrap();
            }
            job.save().unwrap();
            job
        }

        /// Run the series: what the programs were asked, `film` marking
        /// where each one starts, and how it ended.
        fn run(&self, films: &[Options]) -> (Vec<String>, Result<()>) {
            let said = self.tools.dir().join("said");
            let _ = fs::remove_file(&said);
            let result = run_series(
                &self.config,
                films,
                &|_| {},
                |_, _| {
                    let mut file = fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&said)
                        .unwrap();
                    std::io::Write::write_all(&mut file, b"film\n").unwrap();
                },
                |_| {},
            );
            let said = fs::read_to_string(&said).unwrap();
            (said.lines().map(String::from).collect(), result)
        }
    }

    /// Give `job` a stream of `encoder`'s, as a run stopped at a later
    /// encoder left it.
    #[cfg(unix)]
    fn record(job: &mut Job, encoder: Encoder) {
        let mut tracks = job.manifest.tracks();
        tracks.retain(|track| track.encoder == encoder);
        let track = tracks.first().copied().unwrap_or(encoder.into());
        let stream = encode::stream(job, track);
        fs::write(&stream, b"stream").unwrap();
        job.manifest.encodes.push(EncodeState {
            encoder,
            codec: track.codec,
            stream: stream.strip_prefix(&job.dir).unwrap().to_path_buf(),
            summary: String::new(),
            depth: None,
            options: Some(job.manifest.encoder_options(track)),
            outside: None,
        });
        job.save().unwrap();
    }

    /// The encoder holds the GPU for as long as it lives: it is gone before
    /// the next film, which has its separation to do, is even looked at.
    #[cfg(unix)]
    #[test]
    fn the_encoder_is_closed_before_the_next_film_is_separated() {
        let fakes = Fakes::new("series-separates");
        let films = [fakes.film("first.mkv"), fakes.film("second.mkv")];
        fakes.separated(&films[0]);
        let (said, result) = fakes.run(&films);
        assert!(result.is_err());
        assert_eq!(
            said,
            [
                "film", "open", "encode", "closed", "remux", "film", "extract"
            ]
        );
    }

    /// Known before anything is extracted or separated, for every format of
    /// the run, and nothing of the job is touched.
    #[cfg(unix)]
    #[test]
    fn a_gpu_that_cannot_be_used_is_refused_before_anything_starts() {
        let mut fakes = Fakes::new("gpu-refused");
        let film = fakes.film("film.mkv");
        fakes.config.hz_opts = "--gpu cuda".into();
        let (said, result) = fakes.run(std::slice::from_ref(&film));
        let why = result.unwrap_err().to_string();
        assert!(why.contains("built without cuda"), "{why}");
        assert!(why.contains("choose hip"), "{why}");
        assert_eq!(said, ["film"]);
        // The same film, on the mode harlettizer has: the run starts.
        fakes.config.hz_opts = "--gpu hip".into();
        let (said, _) = fakes.run(&[film]);
        assert_eq!(said.last().unwrap(), "extract");
    }

    #[cfg(unix)]
    #[test]
    fn encodes_that_follow_one_another_share_the_encoder() {
        let fakes = Fakes::new("series-encodes");
        let films = [fakes.film("first.mkv"), fakes.film("second.mkv")];
        for film in &films {
            fakes.separated(film);
        }
        let (said, result) = fakes.run(&films);
        result.unwrap();
        assert_eq!(
            said,
            [
                "film", "open", "encode", "remux", "film", "encode", "closed", "remux"
            ]
        );
    }

    /// The second film's TrueHD stream is there already — a run that named
    /// two encoders stopped at the other one. The encoder the first film
    /// left open for it is closed at its encode step, not after its remux.
    #[cfg(unix)]
    #[test]
    fn an_encoder_kept_for_a_film_whose_stream_is_kept_is_closed_unused() {
        let fakes = Fakes::new("series-kept");
        let films = [fakes.film("first.mkv"), fakes.film("second.mkv")];
        fakes.separated(&films[0]);
        let mut second = fakes.separated(&films[1]);
        record(&mut second, Encoder::Hz);
        let (said, result) = fakes.run(&films);
        result.unwrap();
        assert_eq!(
            said,
            ["film", "open", "encode", "remux", "film", "closed", "remux"]
        );
    }

    /// The same with a third film the encoder is wanted for: it is not held
    /// through the second's other encoders and its remux for that.
    #[cfg(unix)]
    #[test]
    fn an_encoder_is_not_held_through_a_film_whose_stream_is_kept() {
        let fakes = Fakes::new("series-between");
        let films = ["first.mkv", "second.mkv", "third.mkv"].map(|name| fakes.film(name));
        for film in &films {
            let mut job = fakes.separated(film);
            if film.source == films[1].source {
                record(&mut job, Encoder::Hz);
            }
        }
        let (said, result) = fakes.run(&films);
        result.unwrap();
        assert_eq!(
            said,
            [
                "film", "open", "encode", "remux", "film", "closed", "remux", "film", "open",
                "encode", "closed", "remux"
            ]
        );
    }

    /// The manifest says the second film was separated, its files say it is
    /// to be extracted again: the encoder kept for it goes first.
    #[cfg(unix)]
    #[test]
    fn an_encoder_kept_for_a_film_with_more_to_do_is_closed_first() {
        let fakes = Fakes::new("series-gone");
        let films = [fakes.film("first.mkv"), fakes.film("second.mkv")];
        fakes.separated(&films[0]);
        let second = fakes.separated(&films[1]);
        fs::remove_file(second.extract_dir().join("vo_10.wav")).unwrap();
        let (said, result) = fakes.run(&films);
        assert!(result.is_err());
        assert_eq!(
            said,
            [
                "film", "open", "encode", "remux", "film", "closed", "extract"
            ]
        );
    }

    /// A harlettizer whose `iamf` writes its stream, the codec it was asked
    /// for in it, or does what `instead` says.
    #[cfg(unix)]
    fn iamf_encoder(fakes: &mut Fakes, instead: &str) {
        let program = fakes.tools.script(
            "harlettizer-iamf",
            &format!(
                r#"if [ "$1" = --version ]; then exit; fi
if [ "$2" = --help ]; then
  echo "--overlay <N>"; echo "--voices-to-bed <N>"; echo "--out <OUT>  .mka"; echo --mono-prefix
  exit
fi
said="$*"
while [ "$1" != --out ]; do shift; done
echo "$said" > "$2"
{instead}"#
            ),
        );
        fakes.config.tools.harlettizer = Some(program);
    }

    /// A harlettizer whose `dts` and a Dee that write what they were asked
    /// for as their stream, and a mkvmerge that copies it into the track.
    #[cfg(unix)]
    fn settings_encoders(fakes: &mut Fakes) {
        let harlettizer = r#"if [ "$1" = --version ]; then exit; fi
if [ "$2" = --help ]; then echo "--out <OUT>"; echo "--layout <LAYOUT>"; exit; fi
said="$*"
while [ "$1" != --out ]; do shift; done
echo "$said" > "$2""#;
        let dee = r#"while [ "$1" != --xml ]; do shift; done
grep spatial_clusters "$2" > "$(dirname "$2")/vf-dee.thd""#;
        // The stream is the last argument.
        let mkvmerge = r#"out="$3"; for stream; do :; done; cat "$stream" > "$out""#;
        let tools = &mut fakes.config.tools;
        tools.harlettizer = Some(fakes.tools.script("harlettizer-dts", harlettizer));
        tools.dee = Some(fakes.tools.script("dee", dee));
        tools.mkvmerge = Some(fakes.tools.script("mkvmerge-copy", mkvmerge));
    }

    /// The tracks beside the film, by what is after its name, and what each
    /// holds.
    #[cfg(unix)]
    fn tracks_beside(fakes: &Fakes) -> std::collections::BTreeMap<String, String> {
        let mut found = std::collections::BTreeMap::new();
        for entry in fs::read_dir(fakes.tools.dir()).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap();
            if let Some((_, label)) = name.split_once("film.Omnifrog-")
                && let Some(label) = label.strip_suffix(".mka")
            {
                // Without the codes of the models.
                let label = label.splitn(3, '-').last().unwrap().to_string();
                found.insert(label, fs::read_to_string(&path).unwrap());
            }
        }
        found
    }

    /// Two runs of a film at two settings leave two tracks, each made at
    /// its own; and a run at a setting already done makes nothing again.
    #[cfg(unix)]
    #[test]
    fn a_second_run_at_another_setting_leaves_the_first_one_s_track() {
        let mut fakes = Fakes::new("two-settings");
        settings_encoders(&mut fakes);
        let film = fakes.film("film.mkv");
        fakes.separated(&film);
        fakes.config.encoders = "dtsx,dee".parse().unwrap();
        let dir = fakes.tools.dir().to_path_buf();
        let mut run = |dts: &str, elements: Option<u32>| {
            fakes.config.dts_opts = dts.into();
            fakes.config.dee_elements = elements;
            fakes.run(std::slice::from_ref(&film)).1.unwrap();
            tracks_beside(&fakes)
        };
        let first = run("", None);
        assert_eq!(first.keys().collect::<Vec<_>>(), ["dee", "dtsx"]);
        assert!(first["dee"].contains(">12<"), "{first:?}");
        let second = run("--layout 5.1 --bits 16", Some(14));
        let third = run("--layout=5.1", Some(16));
        let names = ["dee", "dee-14", "dee-16", "dts-51", "dts-51-16bit", "dtsx"];
        assert_eq!(third.keys().collect::<Vec<_>>(), names);
        for (name, held) in first.iter().chain(&second) {
            assert_eq!(&third[name], held, "{name}");
        }
        assert!(third["dee-14"].contains(">14<"), "{third:?}");
        assert!(third["dee-16"].contains(">16<"), "{third:?}");
        assert!(third["dts-51-16bit"].contains("--layout 5.1 --bits 16"));
        // The same again finds its tracks under these names: nothing to do.
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.to_str().unwrap();
            if ["-dee-16.mka", "-dts-51.mka"]
                .iter()
                .any(|end| name.ends_with(end))
            {
                fs::write(path, "kept").unwrap();
            }
        }
        let again = run("--layout=5.1", Some(16));
        assert_eq!((&*again["dee-16"], &*again["dts-51"]), ("kept", "kept"));
    }

    /// A job kept from a version that named no setting: its track stays
    /// where it is, and the stream is put under the new name, not encoded
    /// again.
    #[cfg(unix)]
    #[test]
    fn a_track_named_without_its_setting_stays_and_is_not_encoded_again() {
        for (encoder, old) in [(Encoder::Dee, "dee"), (Encoder::Dtsx, "dts")] {
            let mut fakes = Fakes::new(&format!("old-name-{old}"));
            settings_encoders(&mut fakes);
            fakes.config.encoders = encoder.into();
            fakes.config.dee_elements = Some(14);
            fakes.config.dts_opts = "--layout 7.1".into();
            let film = fakes.film("film.mkv");
            let mut job = fakes.separated(&film);
            record(&mut job, encoder);
            let new = job.outputs()[0].clone();
            let part = if encoder == Encoder::Dee {
                "dee-14"
            } else {
                "dts-71"
            };
            let name = new.file_name().unwrap().to_str().unwrap();
            let film_and_models = name.strip_suffix(&format!("{part}.mka")).unwrap();
            let former = new.with_file_name(format!("{film_and_models}{old}.mka"));
            fs::write(&former, "written before").unwrap();
            job.manifest.outputs = vec![former];
            job.manifest.done = Step::Remux.number();
            job.save().unwrap();

            fakes.run(std::slice::from_ref(&film)).1.unwrap();
            let tracks = tracks_beside(&fakes);
            assert_eq!(tracks.len(), 2, "{tracks:?}");
            assert_eq!(tracks[old], "written before");
            // What `record` wrote as the stream: no encoder ran.
            assert_eq!(tracks[part], "stream");
        }
    }

    /// Free options that say what to code with are the track's codec, in
    /// both modes: its stream is where a setting would have it, and a run
    /// whose settings then ask for the same keeps it and adds the other.
    #[cfg(unix)]
    #[test]
    fn an_iamf_coded_by_its_free_options_is_the_track_a_setting_makes() {
        let mut fakes = Fakes::new("free-codec");
        iamf_encoder(&mut fakes, "");
        let film = fakes.film("film.mkv");
        let master = fakes.separated(&film).master_dir();
        fakes.config.encoders = "iamf,iamf-bed".parse().unwrap();
        fakes.config.iamf_codecs = "flac,opus".parse().unwrap();
        fakes.config.iamf_bits = Some(16);
        fakes.config.iamf_opts = "--codec opus --bitrate 48".into();
        fakes.run(std::slice::from_ref(&film)).1.unwrap();
        for name in ["vf-opus.mka", "vf-bed-opus.mka"] {
            let said = fs::read_to_string(master.join(name)).unwrap();
            assert!(said.contains("--codec opus --bitrate 48"), "{said}");
            fs::write(master.join(name), "kept").unwrap();
        }
        assert!(!master.join("vf.mka").exists());
        // The same Opus, by the settings.
        fakes.config.iamf_opts = String::new();
        fakes.config.iamf_bitrate = 48;
        fakes.run(std::slice::from_ref(&film)).1.unwrap();
        for (flac, opus) in [("vf.mka", "vf-opus.mka"), ("vf-bed.mka", "vf-bed-opus.mka")] {
            assert_eq!(fs::read_to_string(master.join(opus)).unwrap(), "kept");
            let said = fs::read_to_string(master.join(flac)).unwrap();
            assert!(said.contains("--bits 16"), "{said}");
        }
    }

    /// An overlay is rounded no finer than its lossless stream is coded, and
    /// each track records its own depth.
    #[cfg(unix)]
    #[test]
    fn an_iamf_records_the_depth_its_elements_are_rounded_to() {
        // The original at 16 bits, or silent: harlettizer's 20 then.
        for (sixteen, bits, free, depths) in [
            (false, None, "", &[Some(20), Some(20)][..]),
            (false, Some(16), "", &[Some(16), Some(20)]),
            (true, None, "", &[Some(16), Some(17)]),
            (true, Some(24), "", &[Some(17), Some(17)]),
            (false, None, "--bits 16", &[Some(16)]),
            (false, None, "--codec lpcm --bits 16", &[Some(16)]),
            (false, None, "--codec lpcm --bits 32", &[Some(20)]),
            (false, Some(16), "--fold-depth 18", &[None, None]),
        ] {
            let mut fakes = Fakes::new("iamf-depth");
            iamf_encoder(&mut fakes, "");
            let film = fakes.film("film.mkv");
            let job = fakes.separated(&film);
            if sixteen {
                let wave = job.extract_dir().join("vo_10.wav");
                let mut bytes = fs::read(&wave).unwrap();
                let at = bytes.len() - 2;
                bytes[at] = 1;
                fs::write(&wave, bytes).unwrap();
            }
            fakes.config.encoders = Encoder::Iamf.into();
            fakes.config.iamf_codecs = "flac,opus".parse().unwrap();
            fakes.config.iamf_bits = bits;
            fakes.config.iamf_opts = free.into();
            fakes.run(std::slice::from_ref(&film)).1.unwrap();
            let saved = job.previous().0.unwrap();
            let recorded: Vec<_> = saved.encodes.iter().map(|state| state.depth).collect();
            assert_eq!(recorded, depths, "{sixteen} {bits:?} {free}");
            for state in &saved.encodes {
                let said = fs::read_to_string(job.dir.join(&state.stream)).unwrap();
                let depth = state.depth.unwrap_or(18);
                assert!(
                    said.contains(&format!("--fold-depth {depth} "))
                        || said.trim_end().ends_with(&format!("--fold-depth {depth}")),
                    "{said}"
                );
            }
        }
    }

    /// An option one codec alone takes goes to that one, in a run of both;
    /// the record and the tags of the other are without it.
    #[cfg(unix)]
    #[test]
    fn an_option_of_one_iamf_codec_is_not_handed_to_the_other() {
        let opus = |free: &str| format!("--codec opus --bitrate 64 {free}");
        for (free, expected) in [
            (
                "--opus-batch 4 --headphones binaural",
                [
                    "--headphones binaural".to_string(),
                    opus("--opus-batch 4 --headphones binaural"),
                ],
            ),
            (
                "--frame-size 4096 --positions polar",
                [
                    "--frame-size 4096 --positions polar".to_string(),
                    opus("--positions polar"),
                ],
            ),
            (
                "--frame-size=1920",
                ["--frame-size=1920".to_string(), opus("--frame-size=1920")],
            ),
        ] {
            let mut fakes = Fakes::new("one-codec-s-option");
            iamf_encoder(&mut fakes, "");
            let film = fakes.film("film.mkv");
            let job = fakes.separated(&film);
            fakes.config.encoders = Encoder::Iamf.into();
            fakes.config.iamf_codecs = "flac,opus".parse().unwrap();
            fakes.config.iamf_opts = free.into();
            fakes.run(std::slice::from_ref(&film)).1.unwrap();
            let saved = job.previous().0.unwrap();
            assert_eq!(saved.encodes.len(), 2);
            for (state, expected) in saved.encodes.iter().zip(&expected) {
                assert_eq!(state.options.as_ref(), Some(expected), "{free}");
                let said = fs::read_to_string(job.dir.join(&state.stream)).unwrap();
                assert!(said.trim_end().ends_with(expected), "{said}");
                let tags = job
                    .master_dir()
                    .join(format!("tags-{}.xml", state.track().code()));
                let tags = fs::read_to_string(tags).unwrap();
                for flag in ["--opus-batch", "--frame-size"] {
                    assert_eq!(tags.contains(flag), expected.contains(flag), "{tags}");
                }
            }
        }
    }

    /// Every file under `dir`, and what each holds.
    #[cfg(unix)]
    fn holds(dir: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        let mut all = std::collections::BTreeMap::new();
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                all.extend(holds(&path));
            } else {
                all.insert(path.clone(), fs::read(&path).unwrap());
            }
        }
        all
    }

    /// `film`, a passage of it.
    #[cfg(unix)]
    fn passage(film: &Options, seconds: f64, start: Option<f64>) -> Options {
        Options {
            seconds: Some(seconds),
            start,
            ..film.clone()
        }
    }

    /// A trial of a film that stopped halfway, and a film whose trial did:
    /// each finds its own work as it left it, whether the other fails or
    /// goes to its end.
    #[cfg(unix)]
    #[test]
    fn a_film_and_its_trial_each_resume_where_they_stopped() {
        for keep_work in [true, false] {
            let mut fakes = Fakes::new(&format!("apart-{keep_work}"));
            fakes.config.hz_opts = String::new();
            fakes.config.encoders = Encoder::Iamf.into();
            fakes.config.keep_work = keep_work;
            let film = fakes.film("film.mkv");
            // From the beginning to the end is the film, not a trial of it.
            let from = |start| Options {
                start: Some(start),
                ..film.clone()
            };
            let dir = film.job_dir(&fakes.config);
            assert_eq!(from(0.0).job_dir(&fakes.config), dir);
            assert_ne!(from(0.5).job_dir(&fakes.config), dir);
            let trial = passage(&film, 300.0, Some(3723.0));
            let (whole, part) = (fakes.separated(&film), fakes.separated(&trial));
            assert_ne!(whole.dir, part.dir);
            let halfway = holds(&whole.dir);
            // Another passage, which has all to do and fails at the
            // extraction: the trial's own work is what it starts over.
            iamf_encoder(&mut fakes, "");
            let other = passage(&film, 60.0, None);
            assert!(run(&fakes.config, &other, &|_| {}).is_err());
            assert_eq!(holds(&whole.dir), halfway);
            // The first, halfway again, goes on to its end.
            fs::remove_dir_all(&part.dir).unwrap();
            let part = fakes.separated(&trial);
            let done = run(&fakes.config, &trial, &|_| {}).unwrap();
            assert_eq!(done.resumed_at, Some(Step::Encode));
            assert_eq!(done.dir, part.dir);
            assert_eq!(holds(&whole.dir), halfway);
            assert_eq!(part.dir.exists(), keep_work);
            // And the film, with a trial left halfway.
            let _ = fs::remove_dir_all(&part.dir);
            let part = fakes.separated(&trial);
            let halfway = holds(&part.dir);
            let done = run(&fakes.config, &film, &|_| {}).unwrap();
            assert_eq!(done.resumed_at, Some(Step::Encode));
            assert_eq!(done.dir, whole.dir);
            assert_eq!(holds(&part.dir), halfway);
            assert_eq!(whole.dir.exists(), keep_work);
            // Starting one over leaves the other alone too.
            let again = Options {
                restart: true,
                ..film.clone()
            };
            assert!(run(&fakes.config, &again, &|_| {}).is_err());
            assert_eq!(holds(&part.dir), halfway);
        }
    }

    /// The film's track, its trials' and a trial an earlier version wrote
    /// under the film's name: a run writes its own and touches no other.
    #[cfg(unix)]
    #[test]
    fn a_trial_writes_beside_the_film_s_track_and_the_other_trials() {
        let mut fakes = Fakes::new("trials");
        tagging(&mut fakes);
        iamf_encoder(&mut fakes, "");
        fakes.config.encoders = Encoder::Iamf.into();
        let film = fakes.film("film.mkv");
        fakes.separated(&film);
        let whole = run(&fakes.config, &film, &|_| {}).unwrap().outputs;
        let before = fs::read(&whole[0]).unwrap();
        let mut outputs = whole.clone();
        for (seconds, start) in [(300.0, None), (300.0, Some(3723.0)), (60.0, Some(3723.0))] {
            let trial = passage(&film, seconds, start);
            fakes.separated(&trial);
            outputs.extend(run(&fakes.config, &trial, &|_| {}).unwrap().outputs);
        }
        let names: std::collections::BTreeSet<_> = outputs.iter().collect();
        assert_eq!(names.len(), 4, "{outputs:?}");
        assert!(outputs.iter().all(|output| output.is_file()));
        assert_eq!(fs::read(&whole[0]).unwrap(), before);
        // The film is still done, and says so.
        let again = run(&fakes.config, &film, &|_| {}).unwrap();
        assert_eq!((again.resumed_at, again.outputs), (None, whole));
    }

    /// A film whose name leaves room for its track, and not for a passage
    /// after it.
    #[cfg(unix)]
    #[test]
    fn a_trial_of_a_film_with_a_long_name_is_written() {
        let mut fakes = Fakes::new("long-name");
        iamf_encoder(&mut fakes, "");
        fakes.config.encoders = Encoder::Iamf.into();
        for stem in ["a".repeat(198), "長".repeat(66)] {
            let film = fakes.film(&format!("{stem}.mkv"));
            for options in [film.clone(), passage(&film, 300.0, Some(3723.5))] {
                fakes.separated(&options);
                let done = run(&fakes.config, &options, &|_| {}).unwrap();
                assert!(done.outputs[0].is_file(), "{:?}", done.outputs);
            }
        }
    }

    /// Options with a quote left open are refused before anything runs.
    #[cfg(unix)]
    #[test]
    fn options_that_do_not_read_are_refused_before_the_run_starts() {
        let mut fakes = Fakes::new("open-quote");
        iamf_encoder(&mut fakes, "");
        let film = fakes.film("new.mkv");
        fakes.config.encoders = Encoder::Iamf.into();
        fakes.config.iamf_opts = "--headphones \"binaural".into();
        let (said, result) = fakes.run(std::slice::from_ref(&film));
        let why = result.unwrap_err().to_string();
        assert!(why.contains("unbalanced quote"), "{why}");
        assert_eq!(said, ["film"]);
        assert!(!film.job_dir(&fakes.config).exists());
    }

    /// An encoder that refuses the overlay it has written, and lists where
    /// if it is told a file.
    #[cfg(unix)]
    const REFUSED: &str = r#"
for word in $said; do
  if [ "$last" = --overlay-passages ]; then list=$word; fi
  last=$word
done
case "$said" in *--overlay-passages=*) list=${said#*--overlay-passages=}; list=${list%% *};; esac
if [ -n "$list" ]; then printf 'level\t-\t10\t20\t10\t4\t15\t3\n' > "$list"; fi
echo 'error: overlay: 3.0 % of the voiced blocks put a source more than 3 dB from the level it asked for' >&2
echo 'harlettizer: vf.mka: refused: the overlay is outside 1 of its bounds; the stream was written and left in place — see docs/encode.md' >&2
exit 1"#;

    /// The warnings of what a run said: why, and the passages.
    #[cfg(unix)]
    fn warnings(fakes: &Fakes, film: &Options) -> Vec<(Vec<String>, Vec<String>)> {
        let events = std::sync::Mutex::new(Vec::new());
        run(&fakes.config, film, &|event| {
            events.lock().unwrap().push(event)
        })
        .unwrap();
        events
            .into_inner()
            .unwrap()
            .into_iter()
            .filter_map(|event| match event {
                Event::Warning { why, passages, .. } => Some((why, passages)),
                _ => None,
            })
            .collect()
    }

    /// The warning is the stream's, and a run that keeps the stream says it:
    /// one with nothing to do, one that only writes the track again.
    #[cfg(unix)]
    #[test]
    fn a_run_that_encodes_nothing_warns_of_the_streams_it_keeps() {
        let mut fakes = Fakes::new("warned-again");
        iamf_encoder(&mut fakes, REFUSED);
        let film = fakes.film("film.mkv");
        let job = fakes.separated(&film);
        fakes.config.encoders = Encoder::Iamf.into();
        let first = warnings(&fakes, &film);
        assert_eq!(first.len(), 1);
        assert_eq!(warnings(&fakes, &film), first);
        fs::remove_file(&job.previous().0.unwrap().outputs[0]).unwrap();
        assert_eq!(warnings(&fakes, &film), first);
    }

    /// An overlay refused as well takes nothing from the option that is
    /// strict about the presentations.
    #[cfg(unix)]
    #[test]
    fn strict_presentations_fail_a_run_whose_overlay_is_refused() {
        for (options, folds, kept) in [
            ("--presentations", "in 0 of 12 restart intervals", true),
            (
                "--presentations --strict-presentations",
                "in 0 of 12 restart intervals",
                false,
            ),
            (
                "--presentations --strict-presentations",
                "themselves, in every one of 12 restart intervals",
                true,
            ),
        ] {
            let mut fakes = Fakes::new("strict");
            let program = fakes.tools.script(
                "harlettizer-strict",
                &format!(
                    r#"case "$*" in
--version) exit ;;
"encode --help") echo --mono-prefix; echo --overlay; exit ;;
esac
said="$*"
while [ "$1" != --out ]; do shift; done
echo "$said" > "$2"
echo '  presentations the folds {folds}'
{REFUSED}"#
                ),
            );
            fakes.config.tools.harlettizer = Some(program);
            fakes.config.hz_opts = options.into();
            let film = fakes.film("film.mkv");
            fakes.separated(&film);
            let (_, result) = fakes.run(std::slice::from_ref(&film));
            assert_eq!(result.is_ok(), kept, "{options} {folds}: {result:?}");
            if let Err(why) = result {
                assert!(why.to_string().contains("the folds in 0 of 12"), "{why}");
            }
        }
    }

    /// The list is read where the options have it written, which they ask
    /// for themselves.
    #[cfg(unix)]
    #[test]
    fn passages_listed_where_the_options_say_are_read_there() {
        for between in [" ", "="] {
            let mut fakes = Fakes::new("their-list");
            iamf_encoder(&mut fakes, REFUSED);
            let film = fakes.film("film.mkv");
            let job = fakes.separated(&film);
            let list = job.dir.with_file_name("their-list.tsv");
            fakes.config.encoders = Encoder::Iamf.into();
            fakes.config.iamf_opts = format!("--overlay-passages{between}{}", list.display());
            let said = warnings(&fakes, &film);
            assert_eq!(said[0].1.len(), 1, "{said:?}");
            assert!(list.is_file());
            let stream = job.dir.join(&job.previous().0.unwrap().encodes[0].stream);
            let command = fs::read_to_string(stream).unwrap();
            assert_eq!(
                command.matches("--overlay-passages").count(),
                1,
                "{command}"
            );
        }
    }

    /// harlettizer refuses the overlay of each: both tracks are kept.
    #[cfg(unix)]
    #[test]
    fn a_refused_iamf_in_both_codecs_keeps_both() {
        let mut fakes = Fakes::new("refused-both");
        iamf_encoder(&mut fakes, REFUSED);
        let film = fakes.film("film.mkv");
        let job = fakes.separated(&film);
        fakes.config.encoders = Encoder::Iamf.into();
        fakes.config.iamf_codecs = "flac,opus".parse().unwrap();
        fakes.run(std::slice::from_ref(&film)).1.unwrap();
        let saved = job.previous().0.unwrap();
        assert_eq!(saved.encodes.len(), 2);
        assert!(saved.encodes.iter().all(|state| on_disk(&job, state)));
        assert_eq!(saved.outputs.len(), 2);
    }

    /// An Opus stream an earlier version left where the FLAC one goes is
    /// moved by the next run even when it encodes nothing.
    #[cfg(unix)]
    #[test]
    fn a_run_that_encodes_nothing_still_moves_an_opus_stream() {
        for remux in [false, true] {
            let mut fakes = Fakes::new(&format!("moved-{remux}"));
            tagging(&mut fakes);
            iamf_encoder(&mut fakes, "");
            let film = fakes.film("film.mkv");
            let mut job = fakes.separated(&film);
            fakes.config.encoders = "iamf,iamf-bed".parse().unwrap();
            fakes.config.iamf_codecs = IamfCodec::Opus.into();
            fakes.run(std::slice::from_ref(&film)).1.unwrap();
            job.manifest = job.previous().0.unwrap();
            // As the earlier version left it.
            for (state, (from, to)) in job.manifest.encodes.iter_mut().zip([
                ("3.master/vf-opus.mka", "3.master/vf.mka"),
                ("3.master/vf-bed-opus.mka", "3.master/vf-bed.mka"),
            ]) {
                fs::rename(job.dir.join(from), job.dir.join(to)).unwrap();
                fs::write(job.dir.join(to), "opus of then").unwrap();
                state.codec = None;
                state.stream = to.into();
            }
            job.save().unwrap();
            let output = &job.manifest.outputs[0];
            if remux {
                fs::remove_file(output).unwrap();
            }
            let resumed = told(&fakes, &film).1.resumed_at;
            assert_eq!(resumed, remux.then_some(Step::Remux));
            assert!(output.is_file());
            let saved = job.previous().0.unwrap();
            for (state, name) in saved.encodes.iter().zip(["vf-opus.mka", "vf-bed-opus.mka"]) {
                assert_eq!(state.stream, Path::new("3.master").join(name));
                let stream = fs::read_to_string(job.dir.join(&state.stream)).unwrap();
                assert_eq!(stream, "opus of then");
            }
        }
    }

    /// The recorded stream is gone, and the encoder that makes it again
    /// fails halfway: what it left is not the stream the record was of.
    #[cfg(unix)]
    #[test]
    fn a_partial_stream_is_not_taken_for_the_one_recorded_before_it() {
        let mut fakes = Fakes::new("partial-stream");
        let film = fakes.film("film.mkv");
        let mut job = fakes.separated(&film);
        record(&mut job, Encoder::Hz);
        fs::remove_file(encode::stream(&job, Encoder::Hz)).unwrap();
        let whole = fakes.config.tools.harlettizer.replace(fakes.tools.script(
            "harlettizer-failing",
            r#"if [ "$1" = --version ]; then exit; fi
case "$*" in *--help) echo --mono-prefix; echo --overlay; exit ;; esac
while [ "$1" != --out ]; do shift; done
echo partial > "$2"
exit 1"#,
        ));
        let (said, result) = fakes.run(std::slice::from_ref(&film));
        assert!(result.is_err());
        assert_eq!(said, ["film"]);
        let left = fs::read_to_string(encode::stream(&job, Encoder::Hz)).unwrap();
        assert_eq!(left, "partial\n");
        // The next run asks the encoder again rather than remux that.
        fakes.config.tools.harlettizer = whole;
        let (said, _) = fakes.run(&[film]);
        assert_eq!(said, ["film", "alone"]);
    }

    /// The stand-in harlettizer has no `iamf`. It is not needed to add a
    /// TrueHD track to an IAMF stream that is there, nor to put finished
    /// tracks in another order; it is to encode the IAMF, and the run that
    /// is refused for it leaves the job as it was.
    #[cfg(unix)]
    #[test]
    fn iamf_is_asked_of_harlettizer_only_when_it_is_to_be_encoded() {
        let fakes = Fakes::new("iamf-kept");
        let naming = |name: &str, encoders: &str| Options {
            encoders: Some(encoders.parse().unwrap()),
            ..fakes.film(name)
        };
        // Beside it, a film of its own that shares the encoder.
        let last = fakes.film("last.mkv");
        fakes.separated(&last);
        let film = naming("film.mkv", "iamf,hz");
        let mut job = fakes.separated(&film);
        job.manifest.encoders = Encoder::Iamf.into();
        record(&mut job, Encoder::Iamf);
        let (said, result) = fakes.run(&[film, last.clone()]);
        result.unwrap();
        assert_eq!(
            said,
            [
                "film", "open", "encode", "remux", "remux", "film", "encode", "closed", "remux"
            ]
        );
        let (said, result) = fakes.run(&[naming("film.mkv", "hz,iamf")]);
        result.unwrap();
        assert_eq!(said, ["film", "remux", "remux"]);

        fs::remove_file(encode::stream(&job, Encoder::Iamf)).unwrap();
        let before = fs::read_to_string(job.manifest_path()).unwrap();
        for again in [
            naming("film.mkv", "hz,iamf"),
            // Every stream is, when the master set is made again.
            Options {
                gain_db: 1.0,
                ..naming("film.mkv", "hz,iamf")
            },
        ] {
            let (_, result) = fakes.run(&[again]);
            let why = result.unwrap_err().to_string();
            assert!(why.contains("no `iamf` command"), "{why}");
            assert_says_what_to_set(&why, "harlettizer", "iamf");
            assert_eq!(fs::read_to_string(job.manifest_path()).unwrap(), before);
        }
    }

    /// A refusal names the encoder that needs the tool, and where the
    /// tool's path is set.
    #[cfg(unix)]
    fn assert_says_what_to_set(why: &str, tool: &str, encoder: &str) {
        for part in [
            format!("encoder: {encoder}, which needs {tool}:"),
            "Setup tab".into(),
            format!("`tools: {{ {tool}: … }}`"),
        ] {
            assert!(why.contains(&part), "no {part} in: {why}");
        }
    }

    /// The Dee stream is there and Dee is gone: adding a TrueHD track by
    /// harlettizer goes through, and so does a run with only its remux to
    /// do. The same with harlettizer gone and its stream kept.
    #[cfg(unix)]
    #[test]
    fn a_kept_stream_does_not_need_its_encoder() {
        let mut fakes = Fakes::new("kept-without-encoder");
        fakes.config.tools.dee = Some(fakes.tools.dir().join("gone"));
        // Beside it, a film of its own that shares the encoder.
        let last = fakes.film("last.mkv");
        fakes.separated(&last);
        let film = |encoders: &str| Options {
            encoders: Some(encoders.parse().unwrap()),
            ..fakes.film("film.mkv")
        };
        let [both, swapped] = ["dee,hz", "hz,dee"].map(film);
        let mut job = fakes.separated(&both);
        job.manifest.encoders = Encoder::Dee.into();
        record(&mut job, Encoder::Dee);
        let (said, result) = fakes.run(&[both, last]);
        result.unwrap();
        assert_eq!(
            said,
            [
                "film", "open", "encode", "remux", "remux", "film", "encode", "closed", "remux"
            ]
        );
        fakes.config.tools.harlettizer = Some(fakes.tools.dir().join("gone"));
        let (said, result) = fakes.run(&[swapped]);
        result.unwrap();
        assert_eq!(said, ["film", "remux", "remux"]);
    }

    /// A decoder the configuration names and that is not there: the run
    /// stops at its probe, with the path, and is not carried on to be told
    /// that its film has no spatial track.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_configured_decoder_is_not_there_is_told_so() {
        let mut fakes = Fakes::new("decoder-gone");
        let gone = fakes.tools.dir().join("gone");
        fakes.config.tools.harletty = Some(gone.clone());
        let film = fakes.film("new.mkv");
        let (said, result) = fakes.run(std::slice::from_ref(&film));
        let why = result.unwrap_err().to_string();
        assert!(why.contains("`harletty` is configured as"), "{why}");
        assert!(why.contains(&gone.display().to_string()), "{why}");
        assert!(why.contains("which does not exist"), "{why}");
        assert!(!why.contains("spatial"), "{why}");
        assert_eq!(said, ["film"], "{why}");
        assert!(!film.job_dir(&fakes.config).exists());
    }

    /// A work directory Dee cannot open stops a run that has a Dee stream
    /// to make before anything of it runs, be the film separated already or
    /// new, and nothing on disk changes: not after the separation, at the
    /// encode.
    #[cfg(unix)]
    #[test]
    fn a_dee_run_in_a_work_directory_dee_cannot_open_is_refused_before_it_starts() {
        let mut fakes = Fakes::new("dee-work-dir");
        fakes.config.work_dir = Some(fakes.tools.dir().join("trávail"));
        fakes.config.tools.dee = Some(fakes.tools.script("dee", "exit 1"));
        let separated = fakes.film("separated.mkv");
        let new = fakes.film("new.mkv");
        let job = fakes.separated(&separated);
        let before = fs::read_to_string(job.manifest_path()).unwrap();
        for film in [&separated, &new] {
            let (said, result) = fakes.run(&[Options {
                encoders: Some(Encoder::Dee.into()),
                ..film.clone()
            }]);
            let why = result.unwrap_err().to_string();
            assert!(why.contains("Dee cannot open a path"), "{why}");
            assert!(why.contains("trávail") && why.contains("work_dir"), "{why}");
            assert_eq!(said, ["film"], "{why}");
        }
        assert_eq!(fs::read_to_string(job.manifest_path()).unwrap(), before);
        assert!(!new.job_dir(&fakes.config).exists());
    }

    /// Every tool an encoder needs, not there or not a program: a run with
    /// a stream to make with it is refused before anything of it runs, be
    /// it separated already or new, and nothing on disk changes.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_encoder_is_missing_is_refused_before_it_starts() {
        let mut fakes = Fakes::new("encoder-missing");
        let separated = fakes.film("separated.mkv");
        let new = fakes.film("new.mkv");
        let job = fakes.separated(&separated);
        let before = fs::read_to_string(job.manifest_path()).unwrap();
        let gone = fakes.tools.dir().join("gone");
        let library = fakes.tools.dir().join("tool.so");
        let text = fakes.tools.dir().join("text");
        fs::write(&library, "").unwrap();
        fs::write(&text, "not a program").unwrap();
        let windows = fakes.tools.script("dee.exe", "exit 1");
        let broken = fakes
            .tools
            .script("wine-broken", "echo no loader >&2\nexit 127");
        // Programs that start, and are no harlettizer to encode with: one
        // from before the overlay, and one that fails at whatever is asked.
        let old = fakes.tools.script(
            "harlettizer-old",
            r#"if [ "$1" = --version ]; then exit; fi
echo --mono-prefix"#,
        );
        let failing = fakes.tools.script(
            "harlettizer-other",
            r#"if [ "$1" = --version ]; then exit; fi
echo --overlay
exit 127"#,
        );
        let whole = fakes.config.tools.clone();
        type Set = fn(&mut crate::config::Tools, PathBuf);
        let harlettizer: Set = |tools, path| tools.harlettizer = Some(path);
        let dee: Set = |tools, path| tools.dee = Some(path);
        let wine: Set = |tools, path| tools.wine = Some(path);
        for (encoder, tool, set, path, what) in [
            (
                Encoder::Hz,
                "harlettizer",
                harlettizer,
                &gone,
                "which does not exist",
            ),
            (
                Encoder::Hz,
                "harlettizer",
                harlettizer,
                &library,
                "a library",
            ),
            (
                Encoder::Hz,
                "harlettizer",
                harlettizer,
                &text,
                "cannot start",
            ),
            (
                Encoder::Hz,
                "harlettizer",
                harlettizer,
                &old,
                "its `encode` has no --overlay",
            ),
            (
                Encoder::Hz,
                "harlettizer",
                harlettizer,
                &failing,
                "it has no `encode` command",
            ),
            (Encoder::Dee, "dee", dee, &gone, "which does not exist"),
            (Encoder::Dee, "dee", dee, &library, "a library"),
            // Dee is not started to be asked anything: a native one
            // without the permission to run is seen as it is.
            (Encoder::Dee, "dee", dee, &text, "not executable"),
            (Encoder::Dee, "wine", wine, &gone, "which does not exist"),
            (Encoder::Dee, "wine", wine, &text, "cannot start"),
            // A Wine that starts and fails, its loader missing.
            (Encoder::Dee, "wine", wine, &broken, "no loader"),
        ] {
            fakes.config.tools = whole.clone();
            fakes.config.tools.dee = Some(windows.clone());
            set(&mut fakes.config.tools, path.clone());
            for film in [&separated, &new] {
                let (said, result) = fakes.run(&[Options {
                    encoders: Some(encoder.into()),
                    ..film.clone()
                }]);
                let why = result.unwrap_err().to_string();
                assert!(why.contains(&format!("`{tool}`")), "{why}");
                assert!(why.contains(what), "{why}");
                assert_says_what_to_set(&why, tool, encoder.code());
                assert_eq!(said, ["film"], "{why}");
            }
            assert_eq!(fs::read_to_string(job.manifest_path()).unwrap(), before);
            assert!(!new.job_dir(&fakes.config).exists());
        }
    }

    /// One film of a series needs the missing encoder: those before it end
    /// and keep their tracks, it is refused before any of its work, and the
    /// series stops there, with a third film not looked at.
    #[cfg(unix)]
    #[test]
    fn a_series_stops_at_the_film_whose_encoder_is_missing() {
        let mut fakes = Fakes::new("series-missing");
        fakes.config.tools.harlettizer = Some(fakes.tools.dir().join("gone"));
        let films = ["first.mkv", "second.mkv", "third.mkv"].map(|name| fakes.film(name));
        for film in [&films[0], &films[2]] {
            let mut job = fakes.separated(film);
            record(&mut job, Encoder::Hz);
        }
        let (said, result) = fakes.run(&films);
        let why = result.unwrap_err().to_string();
        assert!(why.contains("`harlettizer`"), "{why}");
        assert_says_what_to_set(&why, "harlettizer", "hz");
        assert_eq!(said, ["film", "remux", "film"]);
        let tracks = |stem: &str| {
            fs::read_dir(fakes.tools.dir())
                .unwrap()
                .filter_map(|entry| entry.unwrap().file_name().into_string().ok())
                .filter(|name| name.starts_with(stem) && name.ends_with(".mka"))
                .count()
        };
        assert_eq!(
            ["first", "second", "third"].map(tracks),
            [1, 0, 0],
            "the first film's track alone"
        );
        assert!(!films[1].job_dir(&fakes.config).exists());
    }

    /// Nor has it to render anything for a stream that is there: its `ac3`
    /// is asked for joint object coding only when that stream is to be
    /// encoded, and the run refused for it leaves the job as it was.
    #[cfg(unix)]
    #[test]
    fn a_rendering_command_is_asked_of_harlettizer_only_when_it_is_to_encode() {
        let fakes = Fakes::new("joc-kept");
        let naming = |encoders: &str| Options {
            encoders: Some(encoders.parse().unwrap()),
            ..fakes.film("film.mkv")
        };
        // Beside it, a film of its own that shares the encoder.
        let last = fakes.film("last.mkv");
        fakes.separated(&last);
        let mut job = fakes.separated(&naming("joc,hz"));
        job.manifest.encoders = Encoder::Joc.into();
        record(&mut job, Encoder::Joc);
        let (said, result) = fakes.run(&[naming("joc,hz"), last]);
        result.unwrap();
        assert_eq!(
            said,
            [
                "film", "open", "encode", "remux", "remux", "film", "encode", "closed", "remux"
            ]
        );

        fs::remove_file(encode::stream(&job, Encoder::Joc)).unwrap();
        let before = fs::read_to_string(job.manifest_path()).unwrap();
        let (_, result) = fakes.run(&[naming("joc,hz")]);
        let why = result.unwrap_err().to_string();
        assert!(why.contains("no `ac3` command"), "{why}");
        assert_says_what_to_set(&why, "harlettizer", "joc");
        assert_eq!(fs::read_to_string(job.manifest_path()).unwrap(), before);
    }

    /// The interleaved audio of the master set before cannot be deleted: the
    /// new one is not made, rather than encoded from the old one's samples.
    #[cfg(unix)]
    #[test]
    fn a_master_set_is_not_made_again_beside_audio_that_cannot_be_deleted() {
        let fakes = Fakes::new("stuck-audio");
        let mut film = fakes.film("film.mkv");
        let job = fakes.separated(&film);
        let stuck = job.master_dir().join("vf.atmos.audio");
        fs::create_dir(&stuck).unwrap();
        // Another gain on the voices is another master set.
        film.gain_db = 1.0;
        let (said, result) = fakes.run(&[film]);
        let why = result.unwrap_err().to_string();
        assert!(why.contains(&stuck.display().to_string()), "{why}");
        assert_eq!(said, ["film"]);
    }

    /// One asked to start over, or for another encoder, does not go to a
    /// TrueHD encode, whatever its manifest says.
    #[cfg(unix)]
    #[test]
    fn an_encoder_is_not_kept_for_a_film_that_will_not_use_it() {
        let fakes = Fakes::new("series-other");
        let film = fakes.film("film.mkv");
        assert!(!only_encodes(&fakes.config, &film));
        fakes.separated(&film);
        assert!(only_encodes(&fakes.config, &film));
        let restart = Options {
            restart: true,
            ..film.clone()
        };
        assert!(!only_encodes(&fakes.config, &restart));
        let other = Options {
            encoders: Some(Encoder::Iamf.into()),
            ..film.clone()
        };
        assert!(!only_encodes(&fakes.config, &other));
        // Among several encoders, harlettizer's TrueHD is still the
        // shared encoder's to make.
        let several = Options {
            encoders: Some("hz,iamf".parse().unwrap()),
            ..film
        };
        assert!(only_encodes(&fakes.config, &several));
    }

    /// The encoder is asked about its options with the command the encode
    /// then runs, but for its master, where it writes and what is measured.
    #[cfg(unix)]
    #[test]
    fn the_options_are_judged_with_the_command_of_the_encode() {
        let mut fakes = Fakes::new("same-command");
        let seen = fakes.tools.dir().join("seen");
        let body = format!(
            r#"case "$*" in *--help*) echo "--out <OUT>  .mka --overlay --voices-to-bed --joc --layout"
  echo "--mono-prefix --overlay-passages"; exit ;; --version) exit ;; esac
echo "$*" >> '{0}'
case "$2" in */no-such-master.atmos) echo "$2: none" >&2; exit 1 ;; esac
while [ "$1" != --out ]; do shift; done
echo stream > "$2""#,
            seen.display()
        );
        fakes.config.tools.harlettizer = Some(fakes.tools.script("any-harlettizer", &body));
        fakes.config.encoders = "hz,joc,dtsx,iamf,iamf-bed".parse().unwrap();
        fakes.config.iamf_codecs = "flac,opus".parse().unwrap();
        fakes.config.hz_opts = "--thorough --fold-depth 21".into();
        fakes.config.joc_opts = "--bitrate 640".into();
        fakes.config.dts_opts = "--layout 5.1".into();
        fakes.config.iamf_opts = "--positions polar".into();
        let film = fakes.film("film.mkv");
        fakes.separated(&film);
        run(&fakes.config, &film, &|_| {}).unwrap();
        let seen = fs::read_to_string(&seen).unwrap();
        // Paths by their file's name; the depths are measured by the run.
        let plain = |line: &str| {
            let mut words: Vec<String> = Vec::new();
            for word in line.split(' ') {
                words.push(match (words.last().map(String::as_str), word) {
                    (Some("--fold-depth"), "21") => "21".into(),
                    (Some("--fold-depth" | "--bits"), _) => "<bits>".into(),
                    (Some("--overlay-passages"), _) => "<list>".into(),
                    (_, path) => path
                        .rsplit('/')
                        .next()
                        .unwrap()
                        .replace("no-such-master", "vf"),
                });
            }
            // Not given when the original does not say its depth.
            words.join(" ").replace(" --bits <bits>", "")
        };
        let (asked, ran): (Vec<&str>, Vec<&str>) = seen
            .lines()
            .partition(|line| line.contains("no-such-master"));
        let asked: Vec<String> = asked.into_iter().map(plain).collect();
        assert_eq!(ran.len(), 7, "{ran:?}");
        for line in ran.into_iter().map(plain) {
            assert!(asked.contains(&line), "{line}\nnot among\n{asked:#?}");
        }
    }

    /// Options the encoder refuses stop a run before anything is made, and
    /// leave the job as it was; an encoder that cannot tell stops nothing.
    #[cfg(unix)]
    #[test]
    fn options_the_encoder_refuses_are_refused_before_the_run_starts() {
        let mut fakes = Fakes::new("refused-options");
        iamf_encoder(&mut fakes, "");
        fakes.config.encoders = Encoder::Iamf.into();
        let answers = |fakes: &mut Fakes, name: &str, says: &str| {
            let own = fakes.config.tools.harlettizer.clone().unwrap();
            let body = format!(
                "case \"$*\" in *no-such-master*--nope*) {says} ;; esac\nexec '{}' \"$@\"",
                own.display()
            );
            fakes.config.tools.harlettizer = Some(fakes.tools.script(name, &body));
        };
        answers(
            &mut fakes,
            "refuses",
            "echo \"error: unexpected argument '--nope' found\" >&2; exit 2",
        );
        fakes.config.iamf_opts = "--nope".into();
        // A new film, whose separation would start.
        let film = fakes.film("new.mkv");
        let (said, result) = fakes.run(std::slice::from_ref(&film));
        let why = result.unwrap_err().to_string();
        assert!(
            why.contains("\nerror: unexpected argument '--nope' found"),
            "{why}"
        );
        assert!(why.contains("nothing was started"), "{why}");
        assert_eq!(said, ["film"]);
        assert!(
            !Job::directory(&fakes.config, &film.source, false)
                .join("manifest.json")
                .exists()
        );

        // Beside the first, which is asked no more: one that crashes.
        answers(&mut fakes, "crashes", "echo out of memory >&2; exit 101");
        let film = fakes.film("film.mkv");
        fakes.separated(&film);
        let warned = std::sync::Mutex::new(Vec::new());
        run(&fakes.config, &film, &|event| {
            warned.lock().unwrap().extend(event.warning_lines());
        })
        .unwrap();
        let warned = warned.into_inner().unwrap().join("\n");
        assert!(
            warned.contains("could not be asked about `--nope`"),
            "{warned}"
        );
        assert!(warned.contains("out of memory"), "{warned}");
    }

    /// What the encoder only finds out at the encode costs no separation:
    /// the failure says so, and the next run starts there.
    #[cfg(unix)]
    #[test]
    fn a_failed_encode_says_that_the_separation_is_kept() {
        let mut fakes = Fakes::new("kept-separation");
        iamf_encoder(&mut fakes, "case \"$said\" in *' 90'*) exit 1 ;; esac");
        fakes.config.encoders = Encoder::Iamf.into();
        fakes.config.keep_work = false;
        fakes.config.iamf_opts = "--dialnorm 90".into();
        let film = fakes.film("film.mkv");
        let job = fakes.separated(&film);
        let why = run(&fakes.config, &film, &|_| {}).unwrap_err().to_string();
        assert!(why.contains("What was separated is kept in"), "{why}");
        assert!(why.contains(&job.dir.display().to_string()), "{why}");
        assert!(!why.contains("--restart"), "{why}");
        // Asked to start over once more, the next run would not start there.
        let over = encode_failed(&Error::msg("no"), &job.dir, true).to_string();
        assert!(over.contains("without starting over (--restart)"), "{over}");
        fakes.config.iamf_opts = "--dialnorm -9".into();
        let done = run(&fakes.config, &film, &|_| {}).unwrap();
        assert_eq!(done.resumed_at, Some(Step::Encode));
    }

    /// A mkvmerge whose files hold their tracks' tags, and a ffprobe that
    /// reads them there.
    #[cfg(unix)]
    fn tagging(fakes: &mut Fakes) {
        let ffprobe = fakes.config.tools.ffprobe.clone().unwrap();
        let mkvmerge = r#"if [ "$1" = -J ]; then
  echo '{"tracks":[{"id":0,"type":"video"},{"id":1,"type":"audio"},{"id":2,"type":"audio"}]}'
  exit
fi
while [ "$1" != -o ]; do shift; done
out="$2"
while [ $# -gt 0 ]; do
  if [ "$1" = --tags ]; then cat "${2#0:}"; fi
  shift
done > "$out""#;
        let reads = format!(
            r#"case "$*" in
*OMNIFROG_MANIFEST*) ;;
*) exec '{}' "$@" ;;
esac
for file; do :; done
echo '{{"streams":['
sed -n '/OMNIFROG_MANIFEST/{{
n
s/.*<String>\(.*\)<\/String>.*/\1/
s/&quot;/"/g
s/&lt;/</g
s/&gt;/>/g
s/&amp;/\&/g
s/\\/\\\\/g
s/"/\\"/g
s/.*/{{"tags":{{"OMNIFROG_MANIFEST":"&"}}}}/
p
}}' "$file" | paste -sd, -
echo ']}}'"#,
            ffprobe.display()
        );
        let tools = &mut fakes.config.tools;
        tools.mkvmerge = Some(fakes.tools.script("mkvmerge-tags", mkvmerge));
        tools.ffprobe = Some(fakes.tools.script("ffprobe-tags", &reads));
    }

    /// A film whose IAMF track is made, its work gone but for the master.
    #[cfg(unix)]
    fn made(name: &str, instead: &str) -> (Fakes, Options, PathBuf) {
        let mut fakes = Fakes::new(name);
        tagging(&mut fakes);
        iamf_encoder(&mut fakes, instead);
        fakes.config.encoders = Encoder::Iamf.into();
        let film = fakes.film("film.mkv");
        fakes.separated(&film);
        let mut outputs = run(&fakes.config, &film, &|_| {}).unwrap().outputs;
        (fakes, film, outputs.remove(0))
    }

    /// What a run says, and where its tracks are.
    #[cfg(unix)]
    fn told(fakes: &Fakes, film: &Options) -> (String, Outcome) {
        let said = std::sync::Mutex::new(String::new());
        let outcome = run(&fakes.config, film, &|event| {
            *said.lock().unwrap() += &format!("{event:?}\n");
        });
        (said.into_inner().unwrap(), outcome.unwrap())
    }

    /// The number of a version finds its room in a name that has none left,
    /// and the version is found again under it.
    #[cfg(unix)]
    #[test]
    fn a_second_version_of_a_name_as_long_as_can_be_is_written_and_found() {
        let (mut fakes, short, usual) = made("long-version", "");
        let name = |path: &Path| path.file_name().unwrap().len();
        let room = crate::remux::LONGEST_NAME - (name(&usual) - "film".len());
        let film = fakes.film(&format!("{}.mkv", "a".repeat(room)));
        fakes.separated(&film);
        let first = told(&fakes, &film).1.outputs.remove(0);
        assert_eq!(name(&first), crate::remux::LONGEST_NAME);
        for (version, options) in [(2, "--dialnorm -20"), (3, "--dialnorm -21")] {
            fakes.config.iamf_opts = options.into();
            for _ in 0..2 {
                fakes.separated(&film);
                let output = told(&fakes, &film).1.outputs.remove(0);
                assert_eq!(output, versioned(&first, version));
                assert!(name(&output) <= crate::remux::LONGEST_NAME);
                assert!(
                    output
                        .to_string_lossy()
                        .ends_with(&format!("-v{version}.mka"))
                );
            }
        }
        assert!(first.is_file() && short.source.is_file());
    }

    /// A track made with another setting that its name does not say is kept,
    /// and the new one goes beside it, where the next runs find it.
    #[cfg(unix)]
    #[test]
    fn a_track_made_with_other_settings_is_kept_unless_told_otherwise() {
        let (mut fakes, film, usual) = made("other-settings", "");
        let first = fs::read(&usual).unwrap();
        let jobs = std::slice::from_ref(&film);
        // The same settings: nothing to ask, whether the work is there or
        // was removed.
        assert_eq!(existing(&fakes.config, jobs), []);
        assert_eq!(told(&fakes, &film).1.resumed_at, None);
        assert_eq!(fs::read(&usual).unwrap(), first);
        fakes.separated(&film);
        assert_eq!(existing(&fakes.config, jobs), []);
        assert_eq!(told(&fakes, &film).1.outputs, std::slice::from_ref(&usual));
        assert!(!versioned(&usual, 2).exists());
        let first = fs::read(&usual).unwrap();

        fakes.config.iamf_opts = "--dialnorm -20".into();
        let before = holds(fakes.tools.dir());
        let found = existing(&fakes.config, jobs);
        assert_eq!(holds(fakes.tools.dir()), before);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, usual);
        let why = found[0].why();
        assert!(why.contains("none, now --dialnorm -20"), "{why}");
        let (said, outcome) = told(&fakes, &film);
        let second = versioned(&usual, 2);
        assert_eq!(outcome.outputs, std::slice::from_ref(&second));
        assert!(said.contains(&why) && said.contains("is kept"), "{said}");
        assert_eq!(fs::read(&usual).unwrap(), first);
        assert!(second.with_extension("log").is_file());

        // Found again under its number, by the job and by its tags alone.
        assert_eq!(existing(&fakes.config, jobs), []);
        let (_, again) = told(&fakes, &film);
        assert_eq!((again.resumed_at, again.outputs), (None, vec![second]));
        fakes.separated(&film);
        let (said, again) = told(&fakes, &film);
        assert_eq!(again.outputs, [versioned(&usual, 2)]);
        assert!(!said.contains("is kept"), "{said}");
        // And the first, once its settings are asked for again.
        fakes.config.iamf_opts.clear();
        assert_eq!(told(&fakes, &film).1.outputs, std::slice::from_ref(&usual));
        // A third way is a third file.
        fakes.config.iamf_opts = "--dialnorm -21".into();
        let (_, third) = told(&fakes, &film);
        assert_eq!(third.outputs, [versioned(&usual, 3)]);

        // Agreed to, for that file or for any, it is replaced.
        fakes.config.iamf_opts = "--dialnorm -10".into();
        let found = existing(&fakes.config, jobs);
        for (n, replace) in [Replace::These(found), Replace::Any]
            .into_iter()
            .enumerate()
        {
            fakes.config.iamf_opts = format!("--dialnorm -1{n}");
            let film = Options {
                replace,
                ..film.clone()
            };
            let (said, outcome) = told(&fakes, &film);
            assert_eq!(outcome.outputs, std::slice::from_ref(&usual));
            assert!(said.contains("will be replaced"), "{said}");
            let held = fs::read_to_string(&usual).unwrap();
            assert!(held.contains(&format!("--dialnorm -1{n}")), "{held}");
        }
        assert!(!versioned(&usual, 4).exists());
    }

    /// Nothing says how a file without our tags was made: it is not taken
    /// for the run's own, nor replaced without a word.
    #[cfg(unix)]
    #[test]
    fn a_track_that_does_not_say_its_settings_is_kept() {
        // Whether the job that wrote a track there is still there, or is
        // about to be made again.
        for kept in [true, false] {
            let (fakes, film, usual) = made(&format!("untagged-{kept}"), "");
            fs::write(&usual, "from elsewhere").unwrap();
            if !kept {
                fakes.separated(&film);
            }
            let found = existing(&fakes.config, std::slice::from_ref(&film));
            assert_eq!(found[0].why(), "its settings are not known");
            // Nothing is asked for a series that is not going to run.
            let twice = [film.clone(), film.clone()];
            assert_eq!(existing(&fakes.config, &twice), []);
            // Another file was shown than this one.
            let mut shown = found;
            shown[0].path = versioned(&usual, 2);
            let film = Options {
                replace: Replace::These(shown),
                ..film
            };
            let (_, outcome) = told(&fakes, &film);
            assert_eq!(outcome.outputs, [versioned(&usual, 2)]);
            assert_eq!(fs::read_to_string(&usual).unwrap(), "from elsewhere");
        }
    }

    /// What was agreed to is the file that was shown, not whatever has its
    /// name when the film's turn comes.
    #[cfg(unix)]
    #[test]
    fn a_track_that_changed_since_it_was_shown_is_kept() {
        let (mut fakes, film, usual) = made("changed-since", "");
        fakes.config.iamf_opts = "--dialnorm -20".into();
        let shown = existing(&fakes.config, std::slice::from_ref(&film));
        assert_eq!(shown[0].path, usual);
        // As the window hands it to the run.
        let shown = serde_json::to_string(&Replace::These(shown)).unwrap();
        let film = Options {
            replace: serde_json::from_str(&shown).unwrap(),
            ..film
        };
        let first = fs::read(&usual).unwrap();
        fs::write(&usual, "another run's").unwrap();
        let (said, outcome) = told(&fakes, &film);
        assert_eq!(outcome.outputs, [versioned(&usual, 2)]);
        assert!(said.contains("is kept"), "{said}");
        assert_eq!(fs::read_to_string(&usual).unwrap(), "another run's");
        // Of the same size, it still has another date.
        fs::remove_file(versioned(&usual, 2)).unwrap();
        fs::write(&usual, &first).unwrap();
        let file = fs::File::options().write(true).open(&usual).unwrap();
        file.set_modified(std::time::UNIX_EPOCH).unwrap();
        fakes.separated(&film);
        assert_eq!(told(&fakes, &film).1.outputs, [versioned(&usual, 2)]);
        assert_eq!(fs::read(&usual).unwrap(), first);
    }

    /// A track of ours added to the file since is another's to lose.
    #[cfg(unix)]
    #[test]
    fn a_file_that_holds_one_more_of_our_tracks_is_kept() {
        let (mut fakes, film, usual) = made("one-more", "");
        let first = fs::read_to_string(&usual).unwrap();
        fakes.config.iamf_opts = "--dialnorm -20".into();
        let second = told(&fakes, &film).1.outputs.remove(0);
        let both = first + &fs::read_to_string(second).unwrap();
        fs::write(&usual, &both).unwrap();
        fakes.config.iamf_opts.clear();
        assert_eq!(told(&fakes, &film).1.outputs, [versioned(&usual, 3)]);
        assert_eq!(fs::read_to_string(&usual).unwrap(), both);
    }

    /// A job is one run's from its manifest to its cleanup: another, with
    /// other options, is refused and touches nothing of it.
    #[cfg(unix)]
    #[test]
    fn a_second_run_of_a_job_is_refused_until_the_first_is_done() {
        let (mut fakes, film, usual) = made("two-runs", "");
        fs::remove_file(&usual).unwrap();
        fakes.config.keep_work = false;
        let dir = fakes.separated(&film).dir;
        let mkvmerge = fakes.config.tools.mkvmerge.take().unwrap();
        let (begun, go) = (dir.with_extension("begun"), dir.with_extension("go"));
        let slow = format!(
            "touch '{}'\nfor n in $(seq 200); do [ -e '{}' ] && break; sleep 0.05; done\n\
             '{}' \"$@\"",
            begun.display(),
            go.display(),
            mkvmerge.display()
        );
        fakes.config.tools.mkvmerge = Some(fakes.tools.script("mkvmerge-slow", &slow));
        let mut other = fakes.config.clone();
        other.iamf_opts = "--dialnorm -20".into();
        std::thread::scope(|scope| {
            let first = scope.spawn(|| told(&fakes, &film).1.outputs);
            while !begun.exists() && !first.is_finished() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let before = holds(&dir);
            let refused = run(&other, &film, &|_| {}).unwrap_err().to_string();
            let after = holds(&dir);
            fs::write(&go, "").unwrap();
            assert_eq!(first.join().unwrap(), [usual]);
            assert!(refused.contains("another run is at work"), "{refused}");
            assert_eq!(after, before);
        });
        assert!(!dir.exists());
        fakes.separated(&film);
        run(&other, &film, &|_| {}).unwrap();
    }

    /// A codec the free options name is not one that can be chosen, LPCM: a
    /// track of it says its settings all the same.
    #[cfg(unix)]
    #[test]
    fn a_track_of_a_codec_the_options_name_is_found_again() {
        let mut fakes = Fakes::new("lpcm");
        tagging(&mut fakes);
        iamf_encoder(&mut fakes, "");
        fakes.config.encoders = "iamf,iamf-bed".parse().unwrap();
        fakes.config.iamf_opts = "--codec lpcm".into();
        for mkv in [false, true] {
            let film = Options {
                mkv,
                ..fakes.film("film.mkv")
            };
            fakes.separated(&film);
            let first = told(&fakes, &film).1.outputs;
            assert_eq!(told(&fakes, &film).1.resumed_at, None);
            fakes.separated(&film);
            assert_eq!(told(&fakes, &film).1.outputs, first);
        }
    }

    /// `--replace` is about the usual name, whatever else is there or done.
    #[cfg(unix)]
    #[test]
    fn the_usual_name_is_replaced_when_a_version_or_the_job_has_the_settings() {
        let (mut fakes, film, usual) = made("usual-name", "");
        let first = fs::read(&usual).unwrap();
        fakes.config.iamf_opts = "--dialnorm -20".into();
        assert_eq!(told(&fakes, &film).1.outputs, [versioned(&usual, 2)]);
        let film = Options {
            replace: Replace::Any,
            ..film
        };
        // `-v2` has the settings asked for.
        assert_eq!(told(&fakes, &film).1.outputs, std::slice::from_ref(&usual));
        assert_ne!(fs::read(&usual).unwrap(), first);
        // The job is done, and another track came back under its name.
        fs::write(&usual, &first).unwrap();
        let (_, again) = told(&fakes, &film);
        assert_eq!(again.resumed_at, Some(Step::Remux));
        assert_ne!(fs::read(&usual).unwrap(), first);
        // Nothing is left to replace.
        assert_eq!(told(&fakes, &film).1.resumed_at, None);
    }

    /// What a file is replaced for is seen again at the end: how the new
    /// track was made after all, and whether the file is the one whose tags
    /// were read, another run having finished right after.
    #[cfg(unix)]
    #[test]
    fn a_track_is_replaced_by_one_made_as_it_was_and_not_after_another_run() {
        for (name, replace) in [("as-made", Replace::Nothing), ("as-told", Replace::Any)] {
            let (mut fakes, film, usual) = made(name, "");
            let mut job = fakes.separated(&film);
            if replace == Replace::Any {
                job.manifest.gain_db = 3.0;
            }
            let finished = fakes.tools.dir().join("finished");
            let put = |config: &Config, manifest: &Manifest, place: &Place| {
                fs::write(&finished, "new").unwrap();
                existing::put(config, &finished, place, manifest, 0).unwrap()
            };
            let places = |config: &Config| existing::places(config, &job, &replace);
            let first = fs::read(&usual).unwrap();
            let place = places(&fakes.config).remove(0);
            assert_eq!(place.version, 1);
            // Its stems were kept from a run with another engine.
            let mut other = job.manifest.clone();
            other.inference = crate::config::Inference::default();
            if replace == Replace::Nothing {
                assert_eq!(put(&fakes.config, &other, &place), 2);
                assert_eq!(fs::read(&usual).unwrap(), first);
            } else {
                // Agreed to, whatever was foreseen of it.
                let same = fakes.separated(&film);
                let place = existing::places(&fakes.config, &same, &replace).remove(0);
                assert!(!place.replaces());
                assert_eq!(put(&fakes.config, &other, &place), 1);
                fs::write(&usual, &first).unwrap();
            }
            // Another run finishes once the tags are read.
            let ffprobe = fakes.config.tools.ffprobe.take().unwrap();
            let after = format!(
                "'{}' \"$@\"\nfor file; do :; done\necho another run > \"$file\"",
                ffprobe.display()
            );
            fakes.config.tools.ffprobe = Some(fakes.tools.script("ffprobe-after", &after));
            let place = places(&fakes.config).remove(0);
            fakes.config.tools.ffprobe = Some(ffprobe);
            assert_eq!(place.version, 1);
            assert!(put(&fakes.config, &job.manifest, &place) > 1);
            assert_eq!(fs::read_to_string(&usual).unwrap(), "another run\n");
        }
    }

    /// How the models are run decides nothing of what is resumed, and is
    /// said all the same of a track to be made again; how much memory they
    /// are given is not.
    #[cfg(unix)]
    #[test]
    fn another_overlap_is_said_and_another_batch_is_not() {
        let (mut fakes, film, _) = made("overlap", "");
        let jobs = std::slice::from_ref(&film);
        fakes.config.inference.batch_size = 7;
        fakes.separated(&film);
        assert_eq!(existing(&fakes.config, jobs), []);
        fakes.config.inference = crate::config::Inference {
            overlap: 50,
            ..Default::default()
        };
        fakes.separated(&film);
        let why = existing(&fakes.config, jobs)[0].why();
        assert!(why.contains("original: msst, now pymss, 50 %"), "{why}");
    }

    /// Starting over keeps the stems that are still the run's, so the track
    /// they give is the one that is there, whatever overlap is asked for now.
    #[cfg(unix)]
    #[test]
    fn a_track_of_stems_that_are_kept_is_found_when_a_run_starts_over() {
        let (mut fakes, film, _) = made("over", "");
        let mut job = fakes.separated(&film);
        let made_with = fakes.config.inference;
        fakes.config.inference = crate::config::Inference::default();
        let again = Options {
            restart: true,
            ..film
        };
        for kept in [true, false] {
            let of = |signature: String| {
                Some(SeparateState {
                    signature: if kept { signature } else { "other".into() },
                    elements: vec!["10".into()],
                    made_with: vec![crate::job::MadeWith {
                        inference: made_with,
                        elements: vec!["10".into()],
                    }],
                    unrecorded: None,
                    lkfs: -20.0,
                    identical: None,
                })
            };
            job.manifest.separate_original = of(signature_original(&job.manifest));
            job.manifest.separate_dub = of(signature_dub(&job.manifest));
            job.save().unwrap();
            let found = existing(&fakes.config, std::slice::from_ref(&again));
            assert_eq!(found.is_empty(), kept, "{found:?}");
        }
    }

    /// Hours pass between the question and the end of a run: a file that
    /// came or changed meanwhile is not the one that was agreed to.
    #[cfg(unix)]
    #[test]
    fn a_track_that_came_during_the_run_is_never_replaced() {
        for there in [false, true] {
            let name = format!("meanwhile-{there}");
            let (mut fakes, film, usual) = made(&name, "");
            if !there {
                fs::remove_file(&usual).unwrap();
            }
            let program = fakes.tools.dir().join("harlettizer-iamf");
            fs::remove_file(program).unwrap();
            iamf_encoder(
                &mut fakes,
                &format!("echo another run > '{}'", usual.display()),
            );
            fakes.config.iamf_opts = "--dialnorm -20".into();
            let film = Options {
                replace: Replace::Any,
                ..film
            };
            let (said, outcome) = told(&fakes, &film);
            assert_eq!(outcome.outputs, [versioned(&usual, 2)]);
            assert_eq!(fs::read_to_string(&usual).unwrap(), "another run\n");
            assert!(said.contains("and is kept"), "{said}");
            // Which its tags say from then on.
            let film = Options {
                replace: Replace::Nothing,
                ..film
            };
            let (_, again) = told(&fakes, &film);
            assert_eq!(again.resumed_at, None);
            assert_eq!(again.outputs, [versioned(&usual, 2)]);
        }
    }

    /// Of several formats only those that differ go beside, and one `.mkv`
    /// that holds them all differs when any does.
    #[cfg(unix)]
    #[test]
    fn each_file_is_judged_by_the_tracks_it_holds() {
        for mkv in [false, true] {
            let mut fakes = Fakes::new(&format!("judged-{mkv}"));
            settings_encoders(&mut fakes);
            tagging(&mut fakes);
            fakes.config.encoders = "dtsx,dee".parse().unwrap();
            let film = Options {
                mkv,
                ..fakes.film("film.mkv")
            };
            fakes.separated(&film);
            let first = told(&fakes, &film).1.outputs;
            assert_eq!(first.len(), if mkv { 1 } else { 2 });
            fakes.separated(&film);
            assert_eq!(existing(&fakes.config, std::slice::from_ref(&film)), []);
            fakes.config.dts_opts = "--no-curves".into();
            // Two films, one of them new: one answer for both.
            let films = [film, fakes.film("new.mkv")];
            let found = existing(&fakes.config, &films);
            assert_eq!(found.len(), 1, "{found:?}");
            let (_, outcome) = told(&fakes, &films[0]);
            for (before, now) in first.iter().zip(&outcome.outputs) {
                let differs = *before == found[0].path;
                let expected = versioned(before, if differs { 2 } else { 1 });
                assert_eq!(*now, expected);
                assert!(before.is_file());
            }
        }
    }
}
