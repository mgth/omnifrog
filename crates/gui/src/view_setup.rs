//! The setup tab: the device and what suits it, what is installed, the
//! two models, the folders — and one button that does all of it.

use crate::app::App;
use crate::edit::settle;
use egui::{Color32, RichText, Ui};
use omnifrog_core::config::{Config, DEFAULT_BATCH_SIZE, Engine};
use omnifrog_core::doctor::Status;
use omnifrog_core::models::Role;
use omnifrog_core::remote::{Agent, Verdict};
use omnifrog_core::setup::Gpu;
use omnifrog_core::tools::{self, Tool};
use std::path::PathBuf;

const GREEN: Color32 = Color32::from_rgb(90, 190, 110);
const AMBER: Color32 = Color32::from_rgb(220, 170, 60);
const RED: Color32 = Color32::from_rgb(230, 90, 80);

pub fn ui(app: &mut App, ui: &mut Ui) {
    ui.add_space(6.0);
    app.config_banner(ui);
    device(app, ui);
    batches(app, ui);
    other_machines(app, ui);
    ui.add_space(10.0);
    automatic(app, ui);
    ui.add_space(12.0);
    checks(app, ui);
    ui.add_space(12.0);
    models(app, ui);
    ui.add_space(12.0);
    folders(app, ui);
    ui.add_space(8.0);
    ui.weak(format!("Configuration file: {}", Config::path().display()));
}

fn device(app: &mut App, ui: &mut Ui) {
    ui.heading("This machine");
    let Some((device, advice)) = app.device.clone() else {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label("Looking at the graphics card…");
        });
        return;
    };
    egui::Grid::new("device")
        .num_columns(2)
        .spacing([14.0, 6.0])
        .show(ui, |ui| {
            ui.label("Device");
            ui.label(RichText::new(device.describe()).strong());
            ui.end_row();
            ui.label("Suits it");
            ui.vertical(|ui| {
                ui.label(advice.inference.describe());
                ui.small(RichText::new(&advice.reason).weak());
            });
            ui.end_row();
            ui.label("Configured");
            ui.horizontal(|ui| {
                ui.label(app.config.inference.describe());
                if app.config.inference != advice.inference
                    && ui
                        .button("Use what suits the device")
                        .on_hover_text(
                            "an estimate from one card; `omnifrog bench-vram` measures this one",
                        )
                        .clicked()
                {
                    app.config.inference = advice.inference;
                    app.save_config();
                }
            });
            ui.end_row();
        });
    let note = match device.gpu {
        Gpu::Cpu if cfg!(windows) => Some(
            "No NVIDIA card: torch has no build for other cards on Windows, so the processor runs \
             the models — many hours a film.",
        ),
        Gpu::Cpu => {
            Some("No GPU torch can use: the processor runs the models — many hours a film.")
        }
        Gpu::Mps => {
            Some("Apple silicon: the models run through Metal (mps), a first for this program.")
        }
        _ => None,
    };
    if let Some(note) = note {
        ui.colored_label(AMBER, note);
    }
    if app.config.inference.engine == Engine::Msst {
        ui.small(
            RichText::new("MSST: the least memory, about three times slower than pymss.").weak(),
        );
    }
}

/// Independent values even when a remote cannot be reached at setup time.
fn batches(app: &mut App, ui: &mut Ui) {
    ui.add_space(10.0);
    ui.heading("Batch size");
    ui.weak("Model windows processed together. Use 1 to limit GPU memory, or 0 for the model’s own setting.");
    let save = batch_fields(app, ui);
    if app.config.inference.batch_size > 1 || app.config.remotes.iter().any(|r| r.batch_size > 1) {
        ui.colored_label(AMBER, "Larger batches use more VRAM and can change sample values slightly. Both models can occupy the same card.");
    }
    if save {
        app.save_config();
    }
}

/// The fields of [`batches`]; whether one was changed for good.
fn batch_fields(app: &mut App, ui: &mut Ui) -> bool {
    let drawn = app.config.clone();
    ui.add_enabled_ui(!app.busy() && !app.config_detached, |ui| {
        ui.horizontal_wrapped(|ui| {
            let config = &mut app.config;
            batch_field(ui, "This machine", &mut config.inference.batch_size);
            for remote in &mut config.remotes {
                ui.separator();
                batch_field(ui, &remote.host, &mut remote.batch_size);
            }
        });
    });
    settle(ui, &mut app.edit, drawn, &mut app.config)
}

fn batch_field(ui: &mut Ui, device: &str, value: &mut u32) {
    ui.label(device);
    ui.add(egui::DragValue::new(value).range(0..=u32::MAX).speed(0.1))
        .on_hover_text("Drag or click to enter a value for this GPU.");
    if *value != DEFAULT_BATCH_SIZE && ui.small_button("Reset to 1").clicked() {
        *value = DEFAULT_BATCH_SIZE;
    }
}

/// The configuration's `remotes`: each one's GPU, or why it cannot take
/// passes. Nothing when there are none.
fn other_machines(app: &mut App, ui: &mut Ui) {
    if app.config.remotes.is_empty() {
        return;
    }
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        ui.heading("Other machines");
        if app.asking_remotes {
            ui.spinner();
        } else if ui
            .small_button("Check again")
            .on_hover_text("ask each one over SSH what it is")
            .clicked()
        {
            app.check_remotes();
        }
    });
    let Some(remotes) = app.remotes.clone() else {
        ui.label("Asking them over SSH…");
        return;
    };
    // Rows rather than a grid, as for the checks: a wrapped column of a
    // grid gets the width of its narrowest cell.
    for (host, verdict) in &remotes {
        let (mark, color, detail) = match verdict {
            Verdict::Ready { probe, busy: false } => (
                "✔",
                GREEN,
                format!("{} · omnifrog {}", probe.describe(), probe.version),
            ),
            Verdict::Ready { probe, busy: true } => (
                "?",
                AMBER,
                format!(
                    "{} · busy now: its worker waits for the other programs there",
                    probe.describe()
                ),
            ),
            Verdict::LeftOut(why) => ("✖", RED, format!("left out: {why}")),
            Verdict::Unreachable(why) => ("✖", RED, format!("unreachable: {why}")),
        };
        ui.horizontal_top(|ui| {
            let row = ui.spacing().interact_size.y;
            ui.add_sized(
                [16.0, row],
                egui::Label::new(RichText::new(mark).color(color)),
            );
            ui.label(RichText::new(host).strong());
            ui.add(egui::Label::new(detail).wrap());
        });
    }
    ui.small(
        RichText::new(
            "They take passes beside this machine, each keeping its GPU until the step ends \
             (`remotes` in the configuration file).",
        )
        .weak(),
    );
    if remotes
        .iter()
        .any(|(_, verdict)| matches!(verdict, Verdict::Unreachable(_)))
    {
        let hint = match app.agent {
            Some(Agent::None) => {
                "This window sees no ssh agent: SSH_AUTH_SOCK is not set where it was started, \
                 and no agent socket is under $XDG_RUNTIME_DIR. A key with a passphrase cannot \
                 be used without one."
            }
            Some(Agent::Known | Agent::Found(_)) | None => {
                "ssh has to get in with a key and no question: is the machine on, and is the key \
                 in the agent (`ssh-add -l`; a key with a passphrase is added once a session \
                 with `ssh-add`)?"
            }
        };
        ui.small(RichText::new(hint).weak());
    }
}

fn automatic(app: &mut App, ui: &mut Ui) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            let enabled = !app.busy() && app.device.is_some();
            if ui
                .add_enabled(
                    enabled,
                    egui::Button::new(RichText::new("⚙  Set up automatically").size(15.0))
                        .min_size(egui::vec2(200.0, 30.0)),
                )
                .clicked()
            {
                app.auto_setup(false);
            }
            ui.vertical(|ui| {
                let gpu = app
                    .device
                    .as_ref()
                    .map(|(d, _)| d.gpu.label())
                    .unwrap_or("…");
                ui.label(format!(
                    "Builds the Python environment with torch for {gpu} and MSST, downloads the \
                     two models, and sizes the inference for the card. Several gigabytes; what \
                     is already there is kept."
                ));
                if ui
                    .add_enabled(
                        enabled,
                        egui::Button::new("Rebuild the environment").small(),
                    )
                    .on_hover_text("remove the venv and MSST and install them again")
                    .clicked()
                {
                    app.auto_setup(true);
                }
            });
        });
    });
}

fn checks(app: &mut App, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.heading("What is installed");
        if app.checking {
            ui.spinner();
        } else if ui.small_button("Check again").clicked() {
            app.recheck();
        }
    });
    let Some(checks) = app.checks.clone() else {
        return;
    };
    let mut browse: Option<Tool> = None;
    let mut fetch: Option<Vec<String>> = None;
    // Rows rather than a grid: a grid gives a wrapped column the width of
    // its narrowest cell, and a path then breaks at every slash.
    let busy = app.busy();
    for check in checks.iter().filter(|c| c.name != "device") {
        let (mark, color) = match check.status {
            Status::Ok => ("✔", GREEN),
            Status::Warning => ("?", AMBER),
            Status::Missing => ("✖", RED),
        };
        ui.horizontal_top(|ui| {
            let row = ui.spacing().interact_size.y;
            ui.add_sized(
                [16.0, row],
                egui::Label::new(RichText::new(mark).color(color)),
            );
            ui.allocate_ui_with_layout(
                egui::vec2(92.0, row),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_width(92.0);
                    ui.label(&check.name);
                },
            );
            let detail = (ui.available_width() - 96.0).max(160.0);
            ui.allocate_ui_with_layout(
                egui::vec2(detail, row),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(detail);
                    ui.add_space(3.0);
                    ui.add(egui::Label::new(RichText::new(&check.detail).small()).wrap());
                },
            );
            let tool = Tool::here().find(|t| t.name() == check.name);
            if let Some(tool) = tool {
                if ui
                    .small_button("Choose…")
                    .on_hover_text(format!("where {} is", tool.name()))
                    .clicked()
                {
                    browse = Some(tool);
                }
            } else if check.name.starts_with("model")
                && check.status != Status::Ok
                && ui
                    .add_enabled(!busy, egui::Button::new("Download").small())
                    .clicked()
            {
                fetch = Some(app.models_to_fetch());
            }
        });
    }
    if let Some(tool) = browse
        && let Some(path) = pick_program(tool)
    {
        match tools::not_a_program(&path) {
            Some(why) => {
                let hint = tool
                    .which_file()
                    .map(|hint| format!(" — {hint}"))
                    .unwrap_or_default();
                app.tool_refused = Some(format!(
                    "Not used for {}: {} is {why}{hint}.",
                    tool.name(),
                    path.display()
                ));
            }
            None => {
                app.tool_refused = None;
                *tool_slot(&mut app.config, tool) = Some(path);
                app.save_config();
            }
        }
    }
    if let Some(refused) = &app.tool_refused {
        ui.colored_label(RED, refused);
    }
    if let Some(keys) = fetch
        && !keys.is_empty()
    {
        app.fetch(keys);
    }
    let missing_tools: Vec<Tool> = checks
        .iter()
        .filter(|c| c.status == Status::Missing)
        .filter_map(|c| Tool::here().find(|t| t.name() == c.name))
        .collect();
    if !missing_tools.is_empty() {
        ui.add_space(4.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Where to get them").strong());
            for tool in missing_tools {
                ui.label(format!("{}: {}", tool.name(), where_to_get(tool)));
            }
            if cfg!(windows) {
                ui.small(
                    RichText::new(
                        "A program in a tools folder beside omnifrog-gui.exe is found without \
                         being chosen.",
                    )
                    .weak(),
                );
            }
        });
    }
}

fn models(app: &mut App, ui: &mut Ui) {
    ui.heading("Models");
    let Some(catalogue) = app.catalogue.clone() else {
        ui.colored_label(RED, "The model catalogue could not be read.");
        return;
    };
    let mut changed = false;
    // What is on disk is read against the configuration as it was.
    let config = app.config.clone();
    egui::Grid::new("models")
        .num_columns(2)
        .spacing([14.0, 6.0])
        .show(ui, |ui| {
            for (label, hint, key, preferred) in [
                (
                    "Original",
                    "takes the dialogue out of the original's elements",
                    &mut app.config.models.vo,
                    Role::Objects,
                ),
                (
                    "Dub",
                    "takes the dialogue out of the dubbed track",
                    &mut app.config.models.vf,
                    Role::Voices,
                ),
            ] {
                ui.label(label).on_hover_text(hint);
                let current = catalogue
                    .get(key)
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|_| format!("{key} (not in the catalogue)"));
                egui::ComboBox::from_id_salt(label)
                    .width(420.0)
                    .selected_text(current)
                    .show_ui(ui, |ui| {
                        // The models trained for this side first; the role is
                        // a hint, not a rule.
                        let mut list: Vec<_> = catalogue.visible().collect();
                        list.sort_by_key(|m| {
                            (m.role != preferred && m.role != Role::Both, m.name.clone())
                        });
                        for model in list {
                            let on_disk = if model.local(&config).all_present() {
                                "  ✔"
                            } else {
                                ""
                            };
                            let text =
                                format!("{}  ·  {}{on_disk}", model.name, model.role.label());
                            if ui
                                .selectable_label(*key == model.key, text)
                                .on_hover_text(&model.notes)
                                .clicked()
                                && *key != model.key
                            {
                                *key = model.key.clone();
                                changed = true;
                            }
                        }
                    });
                ui.end_row();
            }
        });
    if changed {
        app.save_config();
    }
    let to_fetch = app.models_to_fetch();
    if !to_fetch.is_empty() {
        ui.horizontal(|ui| {
            ui.colored_label(AMBER, format!("Not on disk: {}", to_fetch.join(", ")));
            if ui
                .add_enabled(!app.busy(), egui::Button::new("Download"))
                .clicked()
            {
                app.fetch(to_fetch);
            }
        });
    }
}

fn folders(app: &mut App, ui: &mut Ui) {
    ui.heading("Folders");
    let mut changed = false;
    egui::Grid::new("folders")
        .num_columns(3)
        .spacing([14.0, 6.0])
        .show(ui, |ui| {
            let work = app.config.work_dir();
            let models = app.config.models_dir();
            for (label, hint, current, slot) in [
                (
                    "Work",
                    "the jobs' temporaries: 30 to 45 GB a film",
                    work,
                    &mut app.config.work_dir,
                ),
                (
                    "Models",
                    "checkpoints and their configurations",
                    models,
                    &mut app.config.models_dir,
                ),
            ] {
                ui.label(label).on_hover_text(hint);
                ui.label(current.display().to_string());
                ui.horizontal(|ui| {
                    if ui.small_button("Choose…").clicked()
                        && let Some(dir) =
                            rfd::FileDialog::new().set_directory(&current).pick_folder()
                    {
                        *slot = Some(dir);
                        changed = true;
                    }
                    if slot.is_some() && ui.small_button("default").clicked() {
                        *slot = None;
                        changed = true;
                    }
                });
                ui.end_row();
            }
            ui.label("Keep");
            ui.checkbox(
                &mut app.config.keep_work,
                "keep a job's temporaries after it succeeds",
            )
            .changed()
            .then(|| changed = true);
            ui.end_row();
        });
    if changed {
        app.save_config();
    }
}

/// Ask where a tool is. On Windows the dialog shows programs first, so a
/// library or an archive from the same release is not one click away.
fn pick_program(tool: Tool) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new().set_title(format!("Where {} is", tool.name()));
    if cfg!(windows) {
        dialog = dialog
            .add_filter("Programs", &["exe", "cmd", "bat"])
            .add_filter("All files", &["*"]);
    }
    dialog.pick_file()
}

fn tool_slot(config: &mut Config, tool: Tool) -> &mut Option<PathBuf> {
    let t = &mut config.tools;
    match tool {
        Tool::Ffmpeg => &mut t.ffmpeg,
        Tool::Ffprobe => &mut t.ffprobe,
        Tool::Mkvmerge => &mut t.mkvmerge,
        Tool::Harletty => &mut t.harletty,
        Tool::Harlettizer => &mut t.harlettizer,
        Tool::Dee => &mut t.dee,
        Tool::Wine => &mut t.wine,
    }
}

fn where_to_get(tool: Tool) -> &'static str {
    let windows = cfg!(windows);
    let mac = cfg!(target_os = "macos");
    match tool {
        Tool::Ffmpeg | Tool::Ffprobe if windows => {
            "the \"release essentials\" build from gyan.dev/ffmpeg (ffmpeg.exe and ffprobe.exe)"
        }
        Tool::Ffmpeg | Tool::Ffprobe if mac => "brew install ffmpeg",
        Tool::Ffmpeg | Tool::Ffprobe => "your distribution's ffmpeg package",
        Tool::Mkvmerge if windows => "MKVToolNix, from mkvtoolnix.download",
        Tool::Mkvmerge if mac => "brew install mkvtoolnix",
        Tool::Mkvmerge => "your distribution's mkvtoolnix package",
        Tool::Harletty => {
            "the harletty-cli zip for this system from a harletty-bridge release, \
             github.com/harletty/harletty-bridge"
        }
        Tool::Harlettizer => {
            "the harlettizer release for this system, github.com/harletty/harlettizer"
        }
        Tool::Dee => "only for the Dee encoder: your own copy of it",
        Tool::Wine => "only for the Dee encoder on Linux: your distribution's wine package",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::Tab;
    use egui::{Event, Key, Modifiers, RawInput};
    use omnifrog_core::config::Remote;

    /// The window as far as the batch sizes go, a frame at a time.
    struct Window {
        ctx: egui::Context,
        app: App,
        /// Whether the tab, open, has its fields: one may have a wait or an
        /// error in their place.
        fields: bool,
        /// How many times the configuration was to be written.
        saves: u32,
    }

    impl Window {
        fn new() -> Self {
            let ctx = egui::Context::default();
            let config = Config {
                remotes: vec![Remote::new("user@gpu-box")],
                ..Config::default()
            };
            let mut app = App::build(&ctx, Ok(config), None, false);
            app.tab = Tab::Setup;
            let mut window = Self {
                ctx,
                app,
                fields: true,
                saves: 0,
            };
            window.frame(Vec::new());
            window
        }

        /// What [`App`] draws and does with what is typed, but for writing
        /// the file.
        fn frame(&mut self, events: Vec<Event>) {
            self.draw(RawInput {
                events,
                ..Default::default()
            });
        }

        /// The frame drawn when the window is asked to close, its last.
        fn close(&mut self) {
            let mut input = RawInput::default();
            let window = input.viewports.entry(egui::ViewportId::ROOT).or_default();
            window.events.push(egui::ViewportEvent::Close);
            self.draw(input);
        }

        fn draw(&mut self, input: RawInput) {
            let (app, saves) = (&mut self.app, &mut self.saves);
            let fields = self.fields;
            let mut output = self.ctx.run_ui(input, |ui| {
                if app.tab == Tab::Setup && fields {
                    *saves += u32::from(batch_fields(app, ui));
                }
                *saves += u32::from(app.edit_left(Tab::Setup, ui.ctx()));
            });
            // No renderer takes the font atlas here.
            output.textures_delta.clear();
        }

        fn press(&mut self, key: Key) {
            self.press_with(Modifiers::NONE, key);
        }

        fn press_with(&mut self, modifiers: Modifiers, key: Key) {
            for pressed in [true, false] {
                self.frame(vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers,
                }]);
            }
        }

        /// Go to the field of `device` from the first one's left, and type
        /// `text` over what it holds.
        fn type_in(&mut self, device: usize, text: &str) {
            for _ in 0..=device {
                self.press(Key::Tab);
            }
            for digit in text.chars() {
                self.frame(vec![Event::Text(digit.to_string())]);
            }
        }

        fn sizes(&self) -> [u32; 2] {
            let config = &self.app.config;
            [config.inference.batch_size, config.remotes[0].batch_size]
        }
    }

    fn with(device: usize, value: u32) -> [u32; 2] {
        let mut sizes = [DEFAULT_BATCH_SIZE; 2];
        sizes[device] = value;
        sizes
    }

    /// The id of a device's field, from a window where it has the focus.
    fn field(device: usize) -> egui::Id {
        let mut window = Window::new();
        window.type_in(device, "");
        window.ctx.memory(|m| m.focused()).unwrap()
    }

    #[test]
    fn a_batch_size_typed_is_kept_when_the_tab_is_left() {
        for device in 0..2 {
            let mut window = Window::new();
            window.type_in(device, "12");
            // Nothing is written at each digit.
            assert_eq!((window.sizes(), window.saves), (with(device, 12), 0));
            // The tab changes before the fields are drawn again.
            window.app.tab = Tab::Film;
            window.frame(Vec::new());
            assert_eq!((window.sizes(), window.saves), (with(device, 12), 1));
            window.app.tab = Tab::Setup;
            window.frame(Vec::new());
            window.frame(Vec::new());
            assert_eq!((window.sizes(), window.saves), (with(device, 12), 1));
        }
    }

    /// As when a film is dropped on the window: its tab stays, without the
    /// fields until the film is read, and for good if it cannot be.
    #[test]
    fn a_batch_size_typed_is_kept_when_its_field_goes_away() {
        let mut window = Window::new();
        window.type_in(0, "12");
        assert_eq!(window.saves, 0);
        window.fields = false;
        window.frame(Vec::new());
        assert_eq!((window.sizes(), window.saves), (with(0, 12), 1));
        window.frame(Vec::new());
        window.fields = true;
        window.frame(Vec::new());
        window.frame(Vec::new());
        assert_eq!((window.sizes(), window.saves), (with(0, 12), 1));
    }

    #[test]
    fn a_batch_size_typed_is_kept_when_the_window_is_closed() {
        let mut window = Window::new();
        window.type_in(0, "12");
        window.close();
        assert_eq!((window.sizes(), window.saves), (with(0, 12), 1));
        // Nothing is written for a window that changed nothing.
        let mut window = Window::new();
        window.type_in(0, "");
        window.close();
        assert_eq!(window.saves, 0);
    }

    #[test]
    fn escape_puts_a_batch_size_back() {
        for device in 0..2 {
            let mut window = Window::new();
            window.type_in(device, "4");
            window.press(Key::Escape);
            window.frame(Vec::new());
            assert_eq!(window.sizes(), with(device, 1));
            window.app.tab = Tab::Film;
            window.frame(Vec::new());
            assert_eq!((window.sizes(), window.saves), (with(device, 1), 0));
        }
    }

    #[test]
    fn a_batch_size_entered_or_left_for_another_is_written_once() {
        for key in [Key::Enter, Key::Tab] {
            let mut window = Window::new();
            window.type_in(0, "4");
            window.press(key);
            window.frame(Vec::new());
            assert_eq!((window.sizes(), window.saves), (with(0, 4), 1), "{key:?}");
        }
        // One looked at and left as it was is not.
        let mut window = Window::new();
        window.type_in(0, "");
        window.press(Key::Enter);
        window.app.tab = Tab::Film;
        window.frame(Vec::new());
        assert_eq!((window.sizes(), window.saves), (with(0, 1), 0));
    }

    #[test]
    fn a_field_only_gone_through_is_not_written() {
        // From the remote's back to this machine's, and out.
        let mut window = Window::new();
        window.type_in(1, "");
        window.press_with(Modifiers::SHIFT, Key::Tab);
        window.press(Key::Enter);
        window.frame(Vec::new());
        assert_eq!((window.sizes(), window.saves), ([1, 1], 0));
        // Changed on the way, the remote's is, once.
        let mut window = Window::new();
        window.type_in(1, "4");
        window.press_with(Modifiers::SHIFT, Key::Tab);
        window.frame(Vec::new());
        assert_eq!((window.sizes(), window.saves), ([1, 4], 1));
    }

    #[test]
    fn a_batch_size_set_by_an_accessibility_tool_is_written() {
        use egui::accesskit::{Action, ActionData, ActionRequest, TreeId};
        for device in 0..2 {
            let field = field(device);
            let mut window = Window::new();
            window.frame(vec![Event::AccessKitActionRequest(ActionRequest {
                action: Action::SetValue,
                target_tree: TreeId::ROOT,
                target_node: field.accesskit_id(),
                data: Some(ActionData::NumericValue(8.0)),
            })]);
            window.frame(Vec::new());
            assert_eq!((window.sizes(), window.saves), (with(device, 8), 1));
        }
    }

    #[test]
    fn a_batch_size_dragged_is_written_once_let_go() {
        for device in 0..2 {
            let field = field(device);
            let mut window = Window::new();
            let from = window.ctx.read_response(field).unwrap().rect.center();
            let button = |pos, pressed| Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            window.frame(vec![Event::PointerMoved(from)]);
            window.frame(vec![button(from, true)]);
            let mut to = from;
            for _ in 0..10 {
                to.x += 10.0;
                window.frame(vec![Event::PointerMoved(to)]);
            }
            let dragged = window.sizes()[device];
            assert!(dragged > 1, "{dragged}");
            assert_eq!(window.saves, 0);
            window.frame(vec![button(to, false)]);
            window.frame(Vec::new());
            assert_eq!((window.sizes(), window.saves), (with(device, dragged), 1));
        }
    }
}
