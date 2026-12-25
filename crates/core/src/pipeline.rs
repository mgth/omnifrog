//! A run, from a file to a track: the steps in order.
//!
//! What the command line asks for and what an egui client would ask for is
//! the same thing — one call, one stream of events — so the order of the
//! steps, the choice of tracks and the decision of where to pick up all
//! live here rather than in a front end.

use crate::config::{Config, Encoder, IamfCodec, Pairs};
use crate::job::{EncodeState, Job, Manifest, MasterState, SeparateState, Step};
use crate::master::{MasterSet, Revoiced, Trajectories};
use crate::models::Catalogue;
use crate::probe::{AudioTrack, Media};
use crate::progress::{Event, Progress};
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
    pub encoder: Option<Encoder>,
    /// Offset of the dub's voices against the original's dialogue.
    pub gain_db: f64,
    pub hz_opts: Option<String>,
    /// Options of `harlettizer iamf`, replacing the configuration's.
    pub iamf_opts: Option<String>,
    /// The IAMF codec, replacing the configuration's.
    pub iamf_codec: Option<IamfCodec>,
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
}

/// Where a run got to.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub dir: PathBuf,
    /// The track.
    pub output: PathBuf,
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
/// left at its encode. Its manifest alone is read here; when its turn comes
/// and it has more to do after all, [`run_logged`] closes the encoder first.
fn only_encodes(config: &Config, next: &Options) -> bool {
    !next.restart
        && next.encoder.unwrap_or(config.encoder) == Encoder::Hz
        && Job::left_at(&Job::directory(config, &next.source)) >= Step::Master.number()
}

fn check_series(config: &Config, jobs: &[Options]) -> Result<()> {
    let mut dirs = std::collections::HashSet::new();
    for job in jobs {
        let dir = Job::directory(config, &job.source);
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
    if options.mkv && options.start.is_some_and(|start| start > 0.0) {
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
    let mut manifest = Manifest::new(&media, original, dub, (model_original, model_dub), config);
    manifest.seconds = options.seconds;
    manifest.start = options.start.filter(|start| *start > 0.0);
    manifest.mkv = options.mkv;
    manifest.gain_db = options.gain_db;
    if let Some(encoder) = options.encoder {
        manifest.encoder = encoder;
    }
    if let Some(hz_opts) = &options.hz_opts {
        manifest.hz_opts = hz_opts.clone();
    }
    if let Some(iamf_opts) = &options.iamf_opts {
        manifest.iamf_opts = iamf_opts.clone();
    }
    if let Some(codec) = options.iamf_codec {
        manifest.iamf_codec = codec;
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

    let mut job = Job::new(config, manifest);
    let (previous, complaint) = job.previous();
    if let Some(complaint) = complaint {
        progress(Event::message(complaint));
    }
    // What the previous run measured and left behind, before anything is
    // asked about it: `gone` looks the recorded files up on disk.
    if let Some(previous) = &previous {
        job.manifest.carry_over(previous);
    }
    let from = if options.restart {
        Some(Step::Extract)
    } else {
        let by_parameters = job.manifest.resume_at(previous.as_ref());
        match (by_parameters, gone(&job, progress)) {
            (Some(step), Some(missing)) => Some(step.min(missing)),
            (None, missing) => missing,
            (step, None) => step,
        }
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
    }
    // A harlettizer that cannot write IAMF into an .mka, or not in the mode
    // asked for, is known now, not
    // after the hours of separation before the encode — and before the
    // manifest is touched, so a refused run leaves the job as it was.
    if job.manifest.encoder.is_iamf() && from.is_some_and(|from| from <= Step::Encode) {
        encode::require_iamf(config, job.manifest.encoder)?;
    }
    job.save()?;
    log.open(&job.log_path());
    let outcome = Outcome {
        dir: job.dir.clone(),
        output: job.output(),
        resumed_at: from,
    };
    let Some(from) = from else {
        progress(Event::message(format!(
            "job {} — every step is done with these parameters",
            job.dir.display()
        )));
        tell_earlier(&job.manifest, None, progress);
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
                // The dub's followers wait for their step beside this one.
                let beside = followed
                    .dub
                    .as_mut()
                    .map(separate::Followed::beside)
                    .unwrap_or_default();
                let done = separate::original(
                    config,
                    &job,
                    model_original,
                    &master,
                    job.manifest.pairs,
                    followed.original.take(),
                    &beside,
                    progress,
                )?;
                job.manifest.separate_original = Some(SeparateState {
                    signature,
                    elements: done.elements,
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
                let encoded = match job.manifest.encoder {
                    Encoder::Hz => {
                        let options = job.manifest.hz_opts.clone();
                        let encoded = encode::harlettizer_in(
                            config,
                            &job,
                            &revoiced,
                            &options,
                            progress,
                            series.as_mut().map(|series| &mut *series.batch),
                        );
                        if let Some(series) = &mut series
                            && !series.keep
                        {
                            series.batch.release();
                        }
                        encoded?
                    }
                    encoder @ (Encoder::Iamf | Encoder::IamfBed) => {
                        let options = job.manifest.encoder_options();
                        encode::iamf(config, &job, &revoiced, encoder, &options, progress)?
                    }
                    Encoder::Dee => {
                        let clusters = job
                            .manifest
                            .extract
                            .as_ref()
                            .map(|e| e.elements.len())
                            .unwrap_or(16);
                        encode::dee(config, &job, &revoiced, clusters, progress)?
                    }
                };
                progress(Event::message(format!(
                    "wrote {}: {}",
                    encoded.stream.display(),
                    encoded.summary
                )));
                job.manifest.encode = Some(EncodeState {
                    encoder: job.manifest.encoder,
                    stream: encoded
                        .stream
                        .strip_prefix(&job.dir)
                        .unwrap_or(&encoded.stream)
                        .to_path_buf(),
                    summary: encoded.summary,
                    depth: encoded.depth,
                });
            }
            Step::Remux => {
                announce(step, progress);
                let stream = job
                    .manifest
                    .encode
                    .as_ref()
                    .map(|state| job.dir.join(&state.stream))
                    .ok_or_else(|| Error::msg("the encode recorded no stream"))?;
                let tags = job.master_dir().join("tags.xml");
                crate::tags::write(&job.manifest, &catalogue, &tags)?;
                let output = job.output();
                let name = remux::track_name(job.manifest.encoder);
                if job.manifest.mkv {
                    remux::mkv(
                        config,
                        &media.path,
                        &job.manifest.original,
                        &job.manifest.dub,
                        &stream,
                        name,
                        &tags,
                        &output,
                        progress,
                    )?;
                } else {
                    remux::mka(
                        config,
                        &stream,
                        name,
                        &tags,
                        job.manifest.original_begin(),
                        &output,
                        progress,
                    )?;
                }
                progress(Event::message(format!("wrote {}", output.display())));
                job.manifest.output = Some(output);
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        job.finished(step, seconds)?;
        progress(took(step, seconds, false));
        // Known once the master set is on disk, and hours of separation
        // before the encoder would have said it. Checked after the step is
        // recorded, so a run with another encoder carries on from here.
        if step == Step::Extract
            && job.manifest.encoder == Encoder::Hz
            && let Some(extracted) = &job.manifest.extract
        {
            encode::overlay_fits(extracted.elements.len())?;
        }
    }
    finish(
        config.keep_work,
        || job.clean(),
        &job.dir,
        &outcome.output,
        log,
        progress,
    )?;
    Ok(outcome)
}

/// The end of a run that wrote its track: the job's temporaries go, unless
/// they are kept, and then the run's log is copied beside the track, under
/// its name with `.log`. The job's own log goes last, once everything the
/// run said is in the copy: until then it is the run's only record, and
/// a cleanup that fails writes its failure there (see [`run`]).
fn finish(
    keep_work: bool,
    clean: impl FnOnce() -> Result<()>,
    job_dir: &Path,
    output: &Path,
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
    let beside = output.with_extension("log");
    progress(Event::message(format!(
        "the run's log: {}",
        beside.display()
    )));
    match std::fs::copy(&path, &beside) {
        Ok(_) if !keep_work => {
            let _ = std::fs::remove_file(&path);
            // All the job's directory held by now.
            let _ = std::fs::remove_dir(job_dir);
        }
        Ok(_) => {}
        Err(e) => progress(Event::message(format!(
            "the log could not be copied there ({e}); it stays in {}",
            path.display()
        ))),
    }
    Ok(())
}

/// The signature of the dub's stems for this manifest.
fn signature_dub(manifest: &Manifest) -> String {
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
fn signature_original(manifest: &Manifest) -> String {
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
    if let Some(state) = &job.manifest.encode
        && !std::fs::metadata(job.dir.join(&state.stream)).is_ok_and(|m| m.len() > 0)
    {
        return complain(Step::Encode, "the encoded stream is not there");
    }
    if let Some(output) = &job.manifest.output {
        // Old encoder aliases still parse, but a completed job may have
        // written its track under a different name. Reuse the stream.
        if *output != job.output() {
            return complain(Step::Remux, "the output path has changed");
        }
        if !output.is_file() {
            return complain(
                Step::Remux,
                "the track that was written is not there any more",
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
    }

    use crate::job::tests::manifest;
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
            &output,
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
        finish(false, || Ok(()), &job, &output, &log, &progress).unwrap();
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
            &output,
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
    fn a_track_named_for_the_old_bed_encoder_is_remuxed_once() {
        let dir = std::env::temp_dir().join(format!("omnifrog-bed-name-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut m = crate::job::tests::manifest();
        // Exercise the file check in isolation, with no extraction on disk.
        m.done = 0;
        m.out_dir = Some(dir.clone());
        m.encoder = serde_yaml_ng::from_str("iamf-lit").unwrap();
        let mut job = Job::new(&Config::default(), m);
        let old = dir.join(job.output_name().replace("iamf-bed", "iamf-lit"));
        fs::write(&old, b"old track").unwrap();
        job.manifest.output = Some(old.clone());
        assert_eq!(gone(&job, &|_| {}), Some(Step::Remux));
        fs::write(job.output(), b"new track").unwrap();
        job.manifest.output = Some(job.output());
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
                encoder: Encoder::Hz,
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
"encode --help") echo --mono-prefix; exit ;;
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
            encoder: Some(Encoder::Iamf),
            ..film
        };
        assert!(!only_encodes(&fakes.config, &other));
    }
}
