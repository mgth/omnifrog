//! The window's state, and what loads in the background.

use crate::edit::Edit;
use crate::run::{Ending, Kind, Run};
use crate::task::{Asked, Dub, Request};
use crate::theme::{self, icon, palette};
use egui::{Button, RichText, Ui};
use omnifrog_core::config::{Config, Inference, Track};
use omnifrog_core::doctor::{self, Check, Status};
use omnifrog_core::gpu::Gpus;
use omnifrog_core::judge;
use omnifrog_core::models::Catalogue;
use omnifrog_core::probe::{self, Media};
use omnifrog_core::remote::{self, Agent, Verdict};
use omnifrog_core::setup::{self, Device, Recommendation};
use omnifrog_core::{pipeline, progress};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Film,
    Setup,
}

/// Why nothing is saved or run while `config_detached`.
pub const DETACHED: &str = "the configuration file has to be read again";

/// The button that reads it again.
pub fn reload_label() -> String {
    theme::with_icon(icon::ARROWS_CLOCKWISE, "Reload")
}

/// What a background thread hands back.
pub enum Loaded {
    Device(Device, Recommendation),
    Checks(Vec<Check>),
    /// What harlettizer can compute on, here: the answer to the question of
    /// that number, on the one the configuration named.
    Gpus(u64, Option<PathBuf>, Gpus),
    /// Each remote of the configuration, by host, as it answered, and
    /// where ssh found the agent for them.
    Remotes(Vec<(String, Verdict)>, Agent),
    Probe {
        /// Which `open` asked: only the latest one's answer counts.
        id: u64,
        path: PathBuf,
        result: Result<Media, String>,
        chosen: Option<(u32, u32)>,
    },
    Judged(Question, Judged),
}

/// The harlettizer configured and the options of each track it writes.
pub type Question = (Option<PathBuf>, Vec<(Track, String)>);
/// What it says of them.
pub type Judged = Vec<(Track, judge::Verdict)>;

/// What the film tab asks of a run, beside the tracks. The format and its
/// options are the configuration's, kept from one session to the next.
pub struct DubForm {
    pub mkv: bool,
    pub trial: bool,
    pub seconds: f64,
    /// Where in the film a trial starts, in seconds.
    pub start: f64,
    pub gain_db: f64,
    pub cancel_duplicates: bool,
    pub out_dir: Option<PathBuf>,
    pub restart: bool,
}

pub struct App {
    pub tab: Tab,
    pub config: Config,
    pub config_error: Option<String>,
    /// The window's configuration is not the file's: the file could not
    /// be read (`config` is then only the defaults), or it changed on disk
    /// since the window last read or wrote it. Saving would overwrite it,
    /// with the defaults or with a stale copy that undoes the edit (a TLS
    /// restriction, say), and a run would mix the two: nothing is written
    /// or run until a reload.
    pub config_detached: bool,
    /// The file as the window last read or wrote it.
    on_disk: Option<Config>,
    /// The setting being typed or dragged, if one is.
    pub edit: Option<Edit>,
    /// Whether `background` runs its work; off in the tests.
    background_work: bool,
    pub catalogue: Option<Catalogue>,
    pub device: Option<(Device, Recommendation)>,
    /// What the encoder said of the options it was last asked about.
    judged: Option<(Question, Judged)>,
    judging: bool,
    /// The answer under way is of tools since checked again: not kept.
    judging_past: bool,
    pub checks: Option<Vec<Check>>,
    pub checking: bool,
    /// What a harlettizer can compute on, and which one the configuration
    /// named then ([`Self::gpus`]).
    pub gpus: Option<(Option<PathBuf>, Gpus)>,
    /// The latest question's number.
    gpus_id: u64,
    /// Checks asked for while others ran, on a configuration since
    /// changed: run again once those are in.
    recheck_pending: bool,
    /// The other machines' GPUs, by host; `None` until they first answered.
    pub remotes: Option<Vec<(String, Verdict)>>,
    /// The same for the remotes.
    remotes_pending: bool,
    /// Where the agent was when the remotes were last asked: looking for
    /// it touches sockets, which is not done while drawing.
    pub agent: Option<Agent>,
    pub asking_remotes: bool,
    /// Why the last file chosen for a tool was refused.
    pub tool_refused: Option<String>,

    pub source: Option<PathBuf>,
    pub more: Vec<PathBuf>,
    pub media: Option<Result<Media, String>>,
    pub probing: bool,
    /// The latest `open`'s number.
    probe_id: u64,
    pub original: Option<u32>,
    pub dub: Option<u32>,
    pub form: DubForm,

    pub run: Option<Run>,
    /// What the last run asked instead of starting.
    pub asked: Option<Asked>,
    loaded_tx: Sender<Loaded>,
    loaded_rx: Receiver<Loaded>,
    ctx: egui::Context,
}

impl App {
    pub fn new(ctx: &egui::Context, film: Option<PathBuf>) -> Self {
        let mut app = Self::build(ctx, Config::load(), Catalogue::load().ok(), true);
        app.detect_device();
        app.recheck();
        app.check_remotes();
        if let Some(film) = film {
            app.open(film);
        }
        app
    }

    /// The window over `loaded`, the configuration as read, before it asks
    /// anything; `background_work` false keeps the questions that go out
    /// to the machine (the device, the checks, the remotes over SSH) from
    /// leaving, for the tests.
    pub(crate) fn build(
        ctx: &egui::Context,
        loaded: omnifrog_core::Result<Config>,
        catalogue: Option<Catalogue>,
        background_work: bool,
    ) -> Self {
        let on_disk = loaded.as_ref().ok().cloned();
        let (config, config_error, config_detached) = match loaded {
            Ok(config) => (config, None, false),
            Err(e) => (Config::default(), Some(e.to_string()), true),
        };
        let (loaded_tx, loaded_rx) = channel();
        let form = DubForm {
            mkv: false,
            trial: false,
            seconds: 300.0,
            start: 0.0,
            gain_db: 0.0,
            cancel_duplicates: config.cancel_duplicates,
            out_dir: None,
            restart: false,
        };
        Self {
            tab: Tab::Film,
            config,
            config_error,
            config_detached,
            on_disk,
            edit: None,
            catalogue,
            device: None,
            checks: None,
            checking: false,
            judged: None,
            judging: false,
            judging_past: false,
            gpus: None,
            gpus_id: 0,
            recheck_pending: false,
            remotes: None,
            remotes_pending: false,
            agent: None,
            asking_remotes: false,
            tool_refused: None,
            source: None,
            more: Vec::new(),
            media: None,
            probing: false,
            probe_id: 0,
            original: None,
            dub: None,
            form,
            run: None,
            asked: None,
            loaded_tx,
            loaded_rx,
            ctx: ctx.clone(),
            background_work,
        }
    }

    /// Run `work` on a thread of its own and hand its result to the window.
    fn background(&self, work: impl FnOnce() -> Loaded + Send + 'static) {
        if !self.background_work {
            return;
        }
        let tx = self.loaded_tx.clone();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(work());
            ctx.request_repaint();
        });
    }

    fn detect_device(&self) {
        self.background(|| {
            let device = setup::device();
            let advice = setup::recommend(&device);
            Loaded::Device(device, advice)
        });
    }

    /// Run every check again; they start the tools and the venv's Python,
    /// which takes a second or two.
    pub fn recheck(&mut self) {
        if self.checking {
            self.recheck_pending = true;
            return;
        }
        self.checking = true;
        // The tools may be others under the same name, which an answer under
        // way does not tell.
        self.judged = None;
        self.judging_past = self.judging;
        // Apart from the checks, which take a second or two: the menus
        // wait for this one. It may still run when the next one starts.
        self.gpus_id += 1;
        let id = self.gpus_id;
        let config = self.config.clone();
        self.background(move || {
            let gpus = Gpus::here(&config);
            Loaded::Gpus(id, config.tools.harlettizer, gpus)
        });
        let config = self.config.clone();
        self.background(move || Loaded::Checks(doctor::run(&config)));
    }

    fn question(&self) -> Question {
        let config = &self.config;
        (config.tools.harlettizer.clone(), judge::asked(config))
    }

    /// Ask the encoder about the options of the configuration when they are
    /// not those it was last asked about; one question at a time.
    fn judge(&mut self) {
        let question = self.question();
        if self.judging || self.judged.as_ref().is_some_and(|(q, _)| *q == question) {
            return;
        }
        self.judging = true;
        let config = self.config.clone();
        self.background(move || {
            let said = question
                .1
                .iter()
                .map(|(track, options)| (*track, judge::options(&config, *track, options)))
                .collect();
            Loaded::Judged(question, said)
        });
    }

    /// What the encoder says of the options as they are now; nothing until
    /// it answered.
    pub fn judged(&self) -> Judged {
        match &self.judged {
            Some((question, said)) if *question == self.question() => said.clone(),
            _ => Vec::new(),
        }
    }

    /// Ask every remote of the configuration what it is, all at once: a
    /// second each over SSH, ten for one that is off, two minutes at most
    /// for one that hangs.
    pub fn check_remotes(&mut self) {
        if self.asking_remotes {
            self.remotes_pending = true;
            return;
        }
        if self.config.remotes.is_empty() {
            return;
        }
        self.asking_remotes = true;
        let remotes = self.config.remotes.clone();
        self.background(move || {
            let verdicts = std::thread::scope(|scope| {
                let asked: Vec<_> = remotes
                    .iter()
                    .map(|remote| scope.spawn(move || Verdict::of(remote)))
                    .collect();
                remotes
                    .iter()
                    .zip(asked)
                    .map(|(remote, asked)| {
                        let verdict = asked.join().unwrap_or_else(|_| {
                            Verdict::Unreachable("the question could not be asked".into())
                        });
                        (remote.host.clone(), verdict)
                    })
                    .collect()
            });
            Loaded::Remotes(verdicts, remote::agent())
        });
    }

    /// The remotes that answered they can take passes.
    pub fn remotes_ready(&self) -> Vec<(&str, &Verdict)> {
        self.remotes
            .iter()
            .flatten()
            .filter(|(_, verdict)| matches!(verdict, Verdict::Ready { .. }))
            .map(|(host, verdict)| (host.as_str(), verdict))
            .collect()
    }

    pub fn open_many(&mut self, paths: Vec<PathBuf>) {
        let mut paths = paths.into_iter();
        if let Some(first) = paths.next() {
            self.more = paths.collect();
            self.open(first);
        }
    }

    /// Read the film's tracks, and which two a run would take.
    pub fn open(&mut self, path: PathBuf) {
        self.source = Some(path.clone());
        self.media = None;
        self.original = None;
        self.dub = None;
        self.probing = true;
        self.probe_id += 1;
        let id = self.probe_id;
        let config = self.config.clone();
        self.background(move || {
            let result = probe::media(&config, &path, &progress::quiet).map_err(|e| e.to_string());
            let chosen = result.as_ref().ok().and_then(|media| {
                let options = pipeline::Options {
                    source: path.clone(),
                    ..Default::default()
                };
                pipeline::choose(media, &options)
                    .ok()
                    .map(|(o, d)| (o.index, d.index))
            });
            Loaded::Probe {
                id,
                path,
                result,
                chosen,
            }
        });
    }

    /// The tab `drawn` was left with a setting typed and not yet entered,
    /// or the field went away with the tab still there, or the window is
    /// closing: it is in the configuration as typed, and `true` if that is
    /// to be written.
    pub fn edit_left(&mut self, drawn: Tab, ctx: &egui::Context) -> bool {
        let there = self.tab == drawn && self.edit.as_ref().is_none_or(|edit| edit.is_drawn(ctx));
        if there && !ctx.input(|i| i.viewport().close_requested()) {
            return false;
        }
        self.edit
            .take()
            .is_some_and(|edit| edit.changed(&self.config))
    }

    /// Write the configuration, and check again what depends on it. Not
    /// while the window and the file disagree (see `config_detached`).
    pub fn save_config(&mut self) {
        if self.config_detached || !self.in_step_with_file() {
            return;
        }
        match self.config.save() {
            Ok(()) => {
                self.config_error = None;
                self.on_disk = Config::load().ok();
            }
            Err(e) => self.config_error = Some(e.to_string()),
        }
        self.catalogue = Catalogue::load().ok();
        self.recheck();
    }

    /// Whether the file is still what the window last read or wrote: it
    /// can be edited while the window is open. If not (edited, or no
    /// longer readable), the window detaches from it, as for a file found
    /// unreadable at start: nothing is written or run until a reload.
    fn in_step_with_file(&mut self) -> bool {
        let problem = match Config::load() {
            Ok(disk) if Some(&disk) == self.on_disk.as_ref() => return true,
            Ok(_) => format!(
                "{} changed on disk since this window read it",
                Config::path().display()
            ),
            Err(e) => e.to_string(),
        };
        self.config_error = Some(problem);
        self.config_detached = true;
        false
    }

    /// Read the configuration file again, after the user fixed it.
    pub fn reload_config(&mut self) {
        match Config::load() {
            Ok(config) => self.adopt_config(config),
            Err(e) => self.config_error = Some(e.to_string()),
        }
        self.catalogue = Catalogue::load().ok();
        self.recheck();
    }

    /// Take `config`, just read from the file, as the window's, and bring
    /// what was drawn from the one it replaces up to date: the form's
    /// duplicate cancellation, the remotes' answers, the open film's probe
    /// (the tools it runs). Only what changed is asked again, so a fetch
    /// that changed nothing, or only an output tool, keeps the film's
    /// tracks as they were chosen.
    fn adopt_config(&mut self, config: Config) {
        let old = std::mem::replace(&mut self.config, config);
        self.edit = None;
        self.on_disk = Some(self.config.clone());
        self.config_error = None;
        self.config_detached = false;
        if old.cancel_duplicates != self.config.cancel_duplicates {
            self.form.cancel_duplicates = self.config.cancel_duplicates;
        }
        if old.remotes != self.config.remotes {
            self.remotes = None;
            self.check_remotes();
        }
        if probe_tools(&old) != probe_tools(&self.config)
            && let Some(source) = self.source.clone()
        {
            self.open(source);
        }
    }

    /// The configuration's error, if any, at the top of a tab; while the
    /// window is detached from the file, what to do and a way to read it
    /// again.
    pub fn config_banner(&mut self, ui: &mut Ui) {
        let Some(error) = &self.config_error else {
            return;
        };
        let mut reload = false;
        theme::banner(ui, Status::Missing, |ui| {
            theme::state(ui, Status::Missing, format!("Configuration: {error}"));
            if self.config_detached {
                ui.label(format!(
                    "Nothing is saved or run until this window reads {} again (fix it first if \
                     it does not read; what was changed here since is dropped).",
                    Config::path().display()
                ));
                reload = ui.button(reload_label()).clicked();
            }
        });
        if reload {
            self.reload_config();
        }
    }

    /// Everything a run may need is there, the configured encoders
    /// included. How a format is set is not of it: see
    /// [`Self::gpu_refused`].
    pub fn ready(&self) -> bool {
        self.checks.is_some() && self.missing().next().is_none()
    }

    /// The checks that say what is missing to run anything.
    pub fn missing(&self) -> impl Iterator<Item = &Check> {
        self.checks
            .iter()
            .flatten()
            .filter(|c| c.status == Status::Missing && !c.is_setting())
    }

    /// What the harlettizer of the configuration can compute on; `None`
    /// until it is known, a moment after the window is there or another one
    /// is chosen.
    pub fn gpus(&self) -> Option<Gpus> {
        let (of, gpus) = self.gpus.as_ref()?;
        (*of == self.config.tools.harlettizer).then(|| gpus.clone())
    }

    /// Why a format that is on cannot compute on the GPU it is told to. A
    /// run that has a stream of it to make is refused, which the pipeline
    /// knows: like a missing encoder, it does not hold a run back here.
    pub fn gpu_refused(&self) -> Option<String> {
        let gpus = self.gpus()?;
        self.config
            .encoders
            .iter()
            .find_map(|encoder| gpus.refusal(encoder, self.config.encoder_opts(encoder)))
    }

    /// Nothing is missing that every run needs. An encoder that is missing
    /// does not hold a run back here: one whose streams are all kept does
    /// without, and the pipeline, which knows, refuses the others at once.
    pub fn can_start(&self) -> bool {
        self.checks.as_deref().is_some_and(doctor::can_start)
    }

    /// The models that are not all on disk, among the two selected.
    pub fn models_to_fetch(&self) -> Vec<String> {
        let Some(catalogue) = &self.catalogue else {
            return Vec::new();
        };
        let mut keys = Vec::new();
        for key in [&self.config.models.vo, &self.config.models.vf] {
            if let Ok(model) = catalogue.get(key)
                && !model.local(&self.config).all_present()
                && !keys.contains(key)
            {
                keys.push(key.clone());
            }
        }
        keys
    }

    /// Why nothing can be started now, if so.
    pub fn held(&self) -> Option<&'static str> {
        if self.busy() {
            Some("a task is running")
        } else {
            self.config_detached.then_some(DETACHED)
        }
    }

    pub fn busy(&self) -> bool {
        self.asked.is_some() || self.run.as_ref().is_some_and(Run::active)
    }

    /// The whole machine made ready: the recommended inference settings
    /// (unless the configuration already has its own), the environment for
    /// the detected device, the two models.
    pub fn auto_setup(&mut self, force: bool) {
        let Some((device, advice)) = &self.device else {
            return;
        };
        let inference = (self.config.inference == Inference::default()
            || self.config.inference == advice.inference)
            .then_some(advice.inference);
        let request = Request::Setup {
            gpu: device.gpu.label().to_string(),
            force,
            inference,
            fetch: vec![self.config.models.vo.clone(), self.config.models.vf.clone()],
        };
        self.start(Kind::Setup, "Setting up", request);
    }

    pub fn fetch(&mut self, keys: Vec<String>) {
        let title = format!("Downloading {}", keys.join(", "));
        self.start(Kind::Fetch, title, Request::Fetch { keys });
    }

    /// Start the run of the form. Where a track made with other settings is
    /// in its place, it asks about it first, for every film, and
    /// [`App::answer`] starts it again.
    pub fn dub(&mut self) {
        if self.source.is_none() || self.busy() {
            return;
        }
        // Nothing starts on a file that changed behind the window.
        self.save_config();
        if self.config_detached {
            return;
        }
        if let Some(dub) = self.asked_for() {
            self.start_dub(dub);
        }
    }

    /// The run of the form, with the configuration as it is now.
    fn asked_for(&self) -> Option<Dub> {
        Some(Dub {
            config: self.config.clone(),
            source: self.source.clone()?,
            more: self.more.clone(),
            original: self.original,
            dub: self.dub,
            seconds: self.form.trial.then_some(self.form.seconds),
            start: (self.form.trial && self.form.start > 0.0).then_some(self.form.start),
            mkv: self.form.mkv && !self.form.trial,
            encoders: Some(self.config.encoders.clone()),
            gain_db: self.form.gain_db,
            cancel_duplicates: Some(self.form.cancel_duplicates),
            out_dir: self.form.out_dir.clone(),
            restart: self.form.restart,
            replace: None,
        })
    }

    /// Start the run that asked: over the tracks that were shown, or beside
    /// them; `None` drops it.
    pub fn answer(&mut self, replace: Option<bool>) {
        if let (Some(asked), Some(replace)) = (self.asked.take(), replace) {
            self.start_dub(asked.answered(replace));
        }
    }

    fn start_dub(&mut self, dub: Dub) {
        let name = dub.source.file_name().unwrap_or_default();
        let name = name.to_string_lossy().into_owned();
        self.start(Kind::Dub, name, Request::Dub(Box::new(dub)));
    }

    /// Not while the configuration is unreadable: the request would be
    /// built from the defaults, and a worker reading a file repaired since
    /// would act on, or save, a mix of the two. Reload first.
    fn start(&mut self, kind: Kind, title: impl Into<String>, request: Request) {
        if self.busy() || self.config_detached || !self.in_step_with_file() {
            return;
        }
        self.run = Some(Run::start(kind, title, &request, &self.ctx));
    }

    fn drain(&mut self) {
        while let Ok(loaded) = self.loaded_rx.try_recv() {
            match loaded {
                Loaded::Device(device, advice) => self.device = Some((device, advice)),
                Loaded::Gpus(id, of, gpus) => {
                    if id == self.gpus_id {
                        self.gpus = Some((of, gpus));
                    }
                }
                Loaded::Remotes(remotes, agent) => {
                    self.remotes = Some(remotes);
                    self.agent = Some(agent);
                    self.asking_remotes = false;
                    if std::mem::take(&mut self.remotes_pending) {
                        self.remotes = None;
                        self.check_remotes();
                    }
                }
                Loaded::Judged(question, said) => {
                    self.judging = false;
                    if !std::mem::take(&mut self.judging_past) {
                        self.judged = Some((question, said));
                    }
                }
                Loaded::Checks(checks) => {
                    // A first launch on a machine not set up opens where
                    // that is done, unless a film was asked for.
                    let first = self.checks.is_none();
                    self.checks = Some(checks);
                    self.checking = false;
                    if std::mem::take(&mut self.recheck_pending) {
                        self.recheck();
                    }
                    if first && !self.ready() && self.source.is_none() {
                        self.tab = Tab::Setup;
                    }
                }
                Loaded::Probe {
                    id,
                    path,
                    result,
                    chosen,
                } => {
                    // A film opened since, or the same one probed again on
                    // a configuration reloaded since, supersedes this one.
                    if id != self.probe_id || self.source.as_ref() != Some(&path) {
                        continue;
                    }
                    self.probing = false;
                    if let Some((original, dub)) = chosen {
                        self.original = Some(original);
                        self.dub = Some(dub);
                    }
                    self.media = Some(result);
                }
            }
        }
        let Some(run) = &mut self.run else {
            return;
        };
        if !run.pump() {
            return;
        }
        if let Some(asked) = run.question.take()
            && !matches!(run.ending, Some((Ending::Stopped, _)))
        {
            // Nothing was run: the question takes the place of its panel.
            self.asked = Some(asked);
            self.run = None;
        } else if matches!(run.kind, Kind::Setup | Kind::Fetch) {
            // setup writes the venv and MSST into the configuration. A file
            // edited into an unreadable one meanwhile is reported, and
            // protected, as at start.
            if !self.config_detached {
                match Config::load() {
                    Ok(config) => self.adopt_config(config),
                    Err(e) => {
                        self.config_error = Some(e.to_string());
                        self.config_detached = true;
                    }
                }
            }
            self.catalogue = Catalogue::load().ok();
            self.recheck();
        }
    }

    fn top_bar(&mut self, ui: &mut Ui) {
        let p = palette(ui);
        let incomplete = self.checks.is_some() && !self.ready();
        let mut tab = self.tab;
        egui::Sides::new().height(30.0).show(
            ui,
            |ui| {
                ui.label(theme::title("omnifrog").size(18.0).color(p.strong));
                ui.add_space(10.0);
                tab_button(ui, &mut tab, Tab::Film, icon::FILM_STRIP, "Film");
                tab_button(ui, &mut tab, Tab::Setup, icon::SLIDERS_HORIZONTAL, "Setup");
                if incomplete {
                    ui.label(RichText::new(icon::WARNING).size(16.0).color(p.warn))
                        .on_hover_text("the setup is not complete");
                }
            },
            |ui| {
                // Right to left: the other machines come after this one.
                let ready = self.remotes_ready();
                if !ready.is_empty() {
                    let hover = ready
                        .iter()
                        .map(|(host, verdict)| format!("{host}: {}", verdict.describe()))
                        .collect::<Vec<_>>()
                        .join("\n");
                    let label = match ready.len() {
                        1 => "+ 1 other machine".to_string(),
                        n => format!("+ {n} other machines"),
                    };
                    let label = theme::with_icon(icon::DESKTOP_TOWER, &label);
                    ui.weak(label).on_hover_text(hover);
                    ui.add_space(6.0);
                }
                if let Some((device, _)) = &self.device {
                    let device = theme::with_icon(icon::GRAPHICS_CARD, &device.describe());
                    ui.add(egui::Label::new(RichText::new(&device).color(p.muted)).truncate())
                        .on_hover_text("what the models run on here");
                } else {
                    ui.spinner();
                }
            },
        );
        self.tab = tab;
    }
}

fn tab_button(ui: &mut Ui, current: &mut Tab, tab: Tab, icon: &str, name: &str) {
    let on = *current == tab;
    let p = palette(ui);
    let text = theme::with_icon(icon, name);
    let text = if on {
        theme::title(text).color(p.accent)
    } else {
        RichText::new(text)
    };
    let button = Button::selectable(on, text).min_size(egui::vec2(84.0, 30.0));
    if ui.add(button).clicked() {
        *current = tab;
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.drain();
        if self.tab == Tab::Film {
            self.judge();
        }
        let tab = self.tab;
        let dropped: Vec<PathBuf> = ui.ctx().input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if !dropped.is_empty() && !self.busy() {
            self.tab = Tab::Film;
            self.open_many(dropped);
        }

        egui::Panel::top("top-bar")
            .frame(theme::bar(ui))
            .show(ui, |ui| self.top_bar(ui));
        // Start at the very bottom, so that it stays where it is when a run
        // opens its panel above it.
        if self.tab == Tab::Film && crate::view_film::can_ask(self) {
            egui::Panel::bottom("start")
                .frame(theme::bar(ui))
                .show(ui, |ui| crate::view_film::start_bar(self, ui));
        }
        crate::view_film::ask(self, ui);
        let mut dismissed = false;
        if let Some(run) = &mut self.run {
            dismissed = crate::run::shown(ui, run).inner;
            // Time moves while the worker is quiet: the clock and the
            // estimate have to be redrawn anyway.
            if run.active() {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(500));
            }
        }
        if dismissed {
            self.run = None;
        }
        egui::CentralPanel::default()
            .frame(theme::page(ui))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt(match self.tab {
                        Tab::Film => "film",
                        Tab::Setup => "setup",
                    })
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        theme::content(ui, |ui| match self.tab {
                            Tab::Film => crate::view_film::ui(self, ui),
                            Tab::Setup => crate::view_setup::ui(self, ui),
                        });
                    });
            });
        if self.edit_left(tab, ui.ctx()) {
            self.save_config();
        }
    }
}

/// The tools `probe::media` runs; the others (mkvmerge, harlettizer, the
/// encoders) do not change what the film is found to hold.
fn probe_tools(config: &Config) -> [&Option<PathBuf>; 3] {
    let tools = &config.tools;
    [&tools.ffprobe, &tools.ffmpeg, &tools.harletty]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::{child::tests::soon, task::Reply};
    use omnifrog_core::config::{ENV_CONFIG, ENV_DATA, Encoder};
    use std::fs;

    #[test]
    fn the_configuration_file_is_never_overwritten_behind_the_window() {
        let _held = crate::task::tests::ENVIRONMENT.lock();
        let dir = std::env::temp_dir().join(format!("omnifrog-gui-config-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.yaml");
        let broken = "work_dir: /films/work\ntls: {group: [X25519MLKEM768]}\n";
        fs::write(&path, broken).unwrap();
        // The only test of this binary that sets the environment.
        unsafe {
            std::env::set_var(ENV_CONFIG, &path);
            std::env::set_var(ENV_DATA, dir.join("data"));
        }
        let mut app = App::build(&egui::Context::default(), Config::load(), None, false);
        assert!(app.config_detached);
        app.config.keep_work = true;
        app.save_config();
        assert_eq!(fs::read_to_string(&path).unwrap(), broken);
        // Nor does anything run on the defaults, even once the file is
        // repaired behind the window's back.
        fs::write(&path, "work_dir: /films/work\n").unwrap();
        app.fetch(vec!["any".into()]);
        app.source = Some(dir.join("film.mkv"));
        app.dub();
        assert!(app.run.is_none());
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "work_dir: /films/work\n"
        );

        // Reloading reads it, and saving writes again.
        app.reload_config();
        assert!(!app.config_detached);
        assert_eq!(app.config.work_dir, Some(PathBuf::from("/films/work")));
        app.config.keep_work = true;
        app.save_config();
        let saved = fs::read_to_string(&path).unwrap();
        assert!(
            saved.contains("/films/work") && saved.contains("keep_work: true"),
            "{saved}"
        );

        // Edited into an unreadable file while the window is open: the
        // next save finds out, keeps the edit, and nothing runs.
        let edited = "models_dir: /mnt/models\ntls: {groups: [X25519, X25519]}\n";
        fs::write(&path, edited).unwrap();
        app.config.keep_work = false;
        app.save_config();
        assert!(app.config_detached && app.config_error.is_some());
        assert_eq!(fs::read_to_string(&path).unwrap(), edited);
        app.fetch(vec!["any".into()]);
        assert!(app.run.is_none());

        // Edited into another valid file while the window is open, a TLS
        // restriction here: the window's stale copy does not undo it.
        let restricted = "models_dir: /mnt/models\ntls: {groups: [X25519MLKEM768]}\n";
        fs::write(&path, restricted).unwrap();
        app.reload_config();
        assert!(!app.config_detached);
        let edited =
            "models_dir: /mnt/models\ntls: {groups: [X25519MLKEM768, P-384]}\nhz_opts: ''\n";
        fs::write(&path, edited).unwrap();
        app.config.keep_work = true;
        app.save_config();
        assert!(app.config_detached);
        assert!(
            app.config_error
                .as_ref()
                .unwrap()
                .contains("changed on disk")
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), edited);
        app.dub();
        assert!(app.run.is_none() && app.asked.is_none());
        app.reload_config();
        assert_eq!(
            app.config.tls.groups,
            [
                omnifrog_core::tls::Group::X25519Mlkem768,
                omnifrog_core::tls::Group::P384
            ]
        );
        app.config.keep_work = true;
        app.save_config();
        assert!(!app.config_detached);
        let saved = fs::read_to_string(&path).unwrap();
        assert!(
            saved.contains("X25519MLKEM768") && saved.contains("keep_work: true"),
            "{saved}"
        );
        // In step again: a second save goes through.
        app.config.keep_work = false;
        app.save_config();
        assert!(!app.config_detached);

        // A run takes its settings along, and nobody was asked yet.
        let dub = app.asked_for().unwrap();
        assert_eq!(dub.config, app.config);
        assert_ne!(dub.config, Config::default());
        assert_eq!(dub.replace, None);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A run that asked, over films and settings the window has not.
    #[cfg(unix)]
    fn that_asked() -> (App, Asked) {
        use omnifrog_core::existing::Existing;
        let mut dub = Dub {
            source: "/films/first.mkv".into(),
            ..Default::default()
        };
        dub.config.hz_opts = "--gpu hip".into();
        let asked = Asked {
            dub,
            existing: vec![Existing {
                path: "/films/first.mka".into(),
                stamp: Some((5, Some(-1))),
                differs: vec!["gain of the voices: 0 dB, now 3 dB".into()],
            }],
        };
        let ctx = egui::Context::default();
        let mut app = App::build(&ctx, Ok(Config::default()), None, false);
        app.run = Some(crate::run::tests::told(&[
            Reply::Ask(Box::new(asked.clone())),
            Reply::Done {
                outputs: Vec::new(),
            },
        ]));
        (app, asked)
    }

    #[cfg(unix)]
    #[test]
    fn a_run_that_asked_leaves_its_question_and_no_panel() {
        let (mut app, asked) = that_asked();
        assert!(soon(|| {
            app.drain();
            app.run.is_none()
        }));
        assert!(app.busy());
        let there = app.asked.take().unwrap();
        assert_eq!(there.existing, asked.existing);
        assert_eq!(there.dub.source, asked.dub.source);
        assert_eq!(there.dub.config, asked.dub.config);
        assert!(!app.busy());
    }

    #[cfg(unix)]
    #[test]
    fn a_run_stopped_before_its_question_is_read_asks_nothing() {
        let (mut app, _) = that_asked();
        app.run.as_mut().unwrap().stop();
        assert!(soon(|| {
            app.drain();
            !app.busy()
        }));
        assert!(app.asked.is_none());
        let ending = app.run.unwrap().ending;
        assert!(matches!(ending, Some((Ending::Stopped, _))));
    }

    #[test]
    fn checks_asked_for_while_others_run_follow_them() {
        // The defaults, nothing read from the machine, nothing asked of it.
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        // As if the first checks, on the configuration as it was, ran on.
        app.recheck();
        assert!(app.checking && !app.recheck_pending);
        app.recheck();
        assert!(app.recheck_pending);
        app.loaded_tx.send(Loaded::Checks(Vec::new())).unwrap();
        app.drain();
        // Their result is in, and the checks asked for since have started.
        assert!(!app.recheck_pending);
        assert!(app.checking);
    }

    /// The encoder may have been replaced at the same path: what the one
    /// before it said, come late, is not shown for the new one's.
    #[test]
    fn an_answer_asked_for_before_the_tools_were_checked_again_is_not_kept() {
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        let track = Track {
            encoder: Encoder::Hz,
            codec: None,
        };
        let said = |app: &App, why: &str| {
            let refused = vec![(track, judge::Verdict::Refused(why.into()))];
            app.loaded_tx
                .send(Loaded::Judged(app.question(), refused))
                .unwrap();
        };
        app.judge();
        assert!(app.judging);
        app.recheck();
        said(&app, "the old encoder's");
        app.drain();
        assert!(app.judged().is_empty());
        // The next frame asks the one that is there now, and keeps it.
        app.judge();
        assert!(app.judging);
        said(&app, "the new one's");
        app.drain();
        assert_eq!(
            app.judged(),
            [(track, judge::Verdict::Refused("the new one's".into()))]
        );
    }

    #[test]
    fn a_missing_encoder_leaves_the_setup_unfinished_and_a_run_free_to_start() {
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        let missing = |name: &str, encoding| Check {
            name: name.into(),
            status: Status::Missing,
            detail: String::new(),
            encoding,
        };
        // Nothing is known yet.
        assert!(!app.ready() && !app.can_start());
        app.loaded_tx
            .send(Loaded::Checks(vec![missing("harlettizer", true)]))
            .unwrap();
        app.drain();
        assert!(!app.ready() && app.can_start());
        // The window still opens where it is set up.
        assert_eq!(app.tab, Tab::Setup);
        app.checks = Some(vec![missing("harlettizer", true), missing("ffmpeg", false)]);
        assert!(!app.ready() && !app.can_start());
        app.checks = Some(Vec::new());
        assert!(app.ready() && app.can_start());
    }

    #[test]
    fn a_gpu_that_cannot_be_used_is_a_setting_not_a_missing_tool() {
        use omnifrog_core::gpu::Mode;
        let config = Config {
            encoders: "joc".parse().unwrap(),
            joc_opts: "--gpu cuda".into(),
            ..Config::default()
        };
        let mut app = App::build(&egui::Context::default(), Ok(config), None, false);
        // Nothing is said before it is known.
        assert_eq!(app.gpu_refused(), None);
        let gpus = Gpus {
            built: Some(vec![Mode::Hip]),
            cards: vec![Mode::Hip],
        };
        app.loaded_tx
            .send(Loaded::Gpus(app.gpus_id, None, gpus))
            .unwrap();
        let check = Check {
            name: "joc gpu".into(),
            status: Status::Missing,
            detail: "no NVIDIA card".into(),
            encoding: true,
        };
        app.loaded_tx.send(Loaded::Checks(vec![check])).unwrap();
        app.drain();
        assert!(app.ready());
        assert!(app.tab == Tab::Film);
        assert!(app.gpu_refused().unwrap().contains("no NVIDIA card"));
        // The options are left for the person to change.
        assert_eq!(app.config.joc_opts, "--gpu cuda");
        app.config.joc_opts = "--gpu hip".into();
        assert_eq!(app.gpu_refused(), None);
    }

    /// The checks run again, on another harlettizer, before the first one
    /// was done telling: its answer, come last, is not that of the new one.
    #[test]
    fn the_gpus_are_those_of_the_latest_checks() {
        use omnifrog_core::gpu::Mode;
        let ctx = egui::Context::default();
        let mut app = App::build(&ctx, Ok(Config::default()), None, false);
        let of = |mode| Gpus {
            built: Some(vec![mode]),
            cards: vec![mode],
        };
        app.recheck();
        let first = app.gpus_id;
        app.loaded_tx.send(Loaded::Checks(Vec::new())).unwrap();
        app.drain();
        app.recheck();
        for (id, mode) in [(app.gpus_id, Mode::Hip), (first, Mode::Cuda)] {
            app.loaded_tx
                .send(Loaded::Gpus(id, None, of(mode)))
                .unwrap();
        }
        app.drain();
        assert_eq!(app.gpus(), Some(of(Mode::Hip)));

        // Another one is chosen, while checks run: what is known, and what
        // they will answer, is of the one before.
        app.recheck();
        app.config.tools.harlettizer = Some("another".into());
        assert_eq!(app.gpus(), None);
        app.recheck();
        assert!(app.recheck_pending);
        let late = Loaded::Gpus(app.gpus_id, None, of(Mode::Cuda));
        app.loaded_tx.send(late).unwrap();
        app.drain();
        assert_eq!(app.gpus(), None);
    }

    #[test]
    fn a_probe_answer_counts_only_for_the_latest_open() {
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        let film = PathBuf::from("/films/film.mkv");
        app.open(film.clone());
        let stale = app.probe_id;
        // The same film again, as a reload does.
        app.open(film.clone());
        let answer = |id| Loaded::Probe {
            id,
            path: film.clone(),
            result: Err(format!("probe {id}")),
            chosen: None,
        };
        app.loaded_tx.send(answer(stale)).unwrap();
        app.drain();
        assert!(app.probing && app.media.is_none());
        app.loaded_tx.send(answer(app.probe_id)).unwrap();
        app.drain();
        assert!(!app.probing);
        let expected = format!("probe {}", app.probe_id);
        assert!(matches!(&app.media, Some(Err(e)) if *e == expected));
    }

    #[test]
    fn a_configuration_taken_from_the_file_refreshes_what_depends_on_it() {
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        let film = PathBuf::from("/films/film.mkv");
        app.open(film.clone());
        let probed = app.probe_id;

        // As a fetch that changed nothing in the file: nothing asked again.
        app.adopt_config(Config::default());
        assert_eq!(app.probe_id, probed);
        assert!(!app.asking_remotes);

        // As the file edited during a setup: another ffprobe, a remote, no
        // duplicate cancellation.
        let mut edited = Config::default();
        edited.tools.ffprobe = Some(PathBuf::from("/opt/ffmpeg/bin/ffprobe"));
        edited.remotes = vec![omnifrog_core::config::Remote::new("gpu-box")];
        edited.cancel_duplicates = false;
        edited.keep_work = true;
        assert!(app.form.cancel_duplicates);
        app.adopt_config(edited.clone());
        assert_eq!(app.config, edited);
        assert!(app.probing && app.probe_id == probed + 1);
        assert!(app.asking_remotes && app.remotes.is_none());
        assert!(!app.form.cancel_duplicates);
    }

    #[test]
    fn an_output_tool_changed_keeps_the_chosen_tracks() {
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        app.open(PathBuf::from("/films/film.mkv"));
        app.probing = false;
        app.original = Some(3);
        app.dub = Some(5);
        let probed = app.probe_id;
        let mut edited = Config::default();
        edited.tools.mkvmerge = Some(PathBuf::from("/opt/mkvtoolnix/mkvmerge"));
        edited.tools.harlettizer = Some(PathBuf::from("/opt/harlettizer"));
        edited.tools.dee = Some(PathBuf::from("/opt/dee"));
        app.adopt_config(edited);
        assert_eq!(app.probe_id, probed);
        assert_eq!((app.original, app.dub), (Some(3), Some(5)));
        assert!(!app.probing);
    }

    /// The card and the other machines, whatever they are called, in the
    /// narrowest window.
    #[test]
    fn the_top_bar_fits_the_narrowest_window() {
        let word = "w".repeat(150);
        let ctx = egui::Context::default();
        let mut app = App::build(&ctx, Ok(Config::default()), None, false);
        app.checks = Some(vec![Check {
            name: word.clone(),
            status: Status::Missing,
            detail: String::new(),
            encoding: false,
        }]);
        let device = Device {
            gpu: setup::Gpu::Cpu,
            name: word.clone(),
            memory: Some(u64::MAX),
        };
        let advice = setup::recommend(&device);
        app.device = Some((device, advice));
        let ready = || Verdict::Ready {
            probe: remote::Probe {
                version: word.clone(),
                protocol: remote::protocol(),
                device: word.clone(),
                vram: None,
                missing: Vec::new(),
            },
            busy: false,
        };
        for machines in [0, 1, 128] {
            app.remotes = Some((0..machines).map(|n| (n.to_string(), ready())).collect());
            crate::view_film::tests::texts(380.0, |ui| app.top_bar(ui));
        }
    }
}
