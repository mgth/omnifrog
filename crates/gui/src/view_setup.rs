//! The setup tab: the device and what suits it, what is installed, the
//! two models, the folders — and one button that does all of it.

use crate::app::{App, DETACHED};
use crate::edit::settle;
use crate::theme::{self, icon, palette};
use egui::{Button, Label, RichText, Ui};
use omnifrog_core::config::{Config, DEFAULT_BATCH_SIZE, Engine};
use omnifrog_core::doctor::{Check, Status};
use omnifrog_core::models::Role;
use omnifrog_core::remote::{Agent, Verdict};
use omnifrog_core::setup::Gpu;
use omnifrog_core::tools::{self, Tool};
use std::path::PathBuf;

/// What the checks' and the machines' names are given, so details line up.
const NAME_WIDTH: f32 = 112.0;

/// The least a state's detail is given beside its name.
const DETAIL_WIDTH: f32 = 170.0;

pub fn ui(app: &mut App, ui: &mut Ui) {
    app.config_banner(ui);
    automatic(app, ui);
    theme::columns(ui, app, device, |app, ui| {
        models(app, ui);
        folders(app, ui);
    });
    other_machines(app, ui);
    checks(app, ui);
    theme::note(
        ui,
        format!("Configuration file: {}", Config::path().display()),
    );
    licenses(ui);
}

/// The notices of the fonts built into the program: whoever has it has them,
/// however it was packed.
fn licenses(ui: &mut Ui) {
    let id = egui::Id::new("licenses");
    theme::fold(ui, id, "Licenses", "the text font, the icons", |ui| {
        for (font, text) in theme::LICENSES {
            ui.label(theme::title(font));
            ui.label(RichText::new(text).monospace().size(11.5));
        }
    });
}

fn device(app: &mut App, ui: &mut Ui) {
    theme::card(ui, icon::GRAPHICS_CARD, "This machine", |ui| {
        let Some((device, advice)) = app.device.clone() else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Looking at the graphics card…");
            });
            return;
        };
        let p = palette(ui);
        theme::row(ui, "Device", |ui| {
            ui.label(theme::title(device.describe()).color(p.strong));
        });
        theme::row_stacked(ui, "Suits it", |ui| {
            ui.horizontal_wrapped(|ui| ui.label(advice.inference.describe()));
            theme::note(ui, &advice.reason);
        });
        theme::row_stacked(ui, "Configured", |ui| {
            ui.horizontal_wrapped(|ui| ui.label(app.config.inference.describe()));
            let text = theme::with_icon(icon::CHECK, "Use what suits the device");
            if app.config.inference != advice.inference
                && ui
                    .add_enabled(!app.config_detached, Button::new(text))
                    .on_hover_text(
                        "an estimate from one card; `omnifrog bench-vram` measures this one",
                    )
                    .clicked()
            {
                app.config.inference = advice.inference;
                app.save_config();
            }
        });
        let note = match device.gpu {
            Gpu::Cpu if cfg!(windows) => Some(
                "No NVIDIA card: torch has no build for other cards on Windows, so the processor \
                 runs the models — many hours a film.",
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
            theme::state(ui, Status::Warning, note);
        }
        if app.config.inference.engine == Engine::Msst {
            theme::note(
                ui,
                "MSST: the least memory, about three times slower than pymss.",
            );
        }
        ui.separator();
        batches(app, ui);
    });
}

/// Independent values even when a remote cannot be reached at setup time.
fn batches(app: &mut App, ui: &mut Ui) {
    let p = palette(ui);
    ui.label(theme::title("Batch size").color(p.strong));
    theme::note(
        ui,
        "Model windows processed together. Use 1 to limit GPU memory, or 0 for the model’s own \
         setting.",
    );
    let save = batch_fields(app, ui);
    if app.config.inference.batch_size > 1 || app.config.remotes.iter().any(|r| r.batch_size > 1) {
        theme::state(
            ui,
            Status::Warning,
            "Larger batches use more VRAM and can change sample values slightly. Both models can \
             occupy the same card.",
        );
    }
    if save {
        app.save_config();
    }
}

/// The fields of [`batches`]; whether one was changed for good.
fn batch_fields(app: &mut App, ui: &mut Ui) -> bool {
    let drawn = app.config.clone();
    ui.add_enabled_ui(!app.busy() && !app.config_detached, |ui| {
        let config = &mut app.config;
        batch_field(ui, "This machine", &mut config.inference.batch_size);
        for remote in &mut config.remotes {
            batch_field(ui, &remote.host, &mut remote.batch_size);
        }
    });
    settle(ui, &mut app.edit, drawn, &mut app.config)
}

fn batch_field(ui: &mut Ui, device: &str, value: &mut u32) {
    theme::row(ui, device, |ui| {
        ui.add(egui::DragValue::new(value).range(0..=u32::MAX).speed(0.1))
            .on_hover_text("Drag or click to enter a value for this GPU.");
        if *value != DEFAULT_BATCH_SIZE
            && ui
                .button(icon::ARROW_COUNTER_CLOCKWISE)
                .on_hover_text("Reset to 1")
                .clicked()
        {
            *value = DEFAULT_BATCH_SIZE;
        }
    });
}

/// The configuration's `remotes`: each one's GPU, or why it cannot take
/// passes. Nothing when there are none.
fn other_machines(app: &mut App, ui: &mut Ui) {
    if app.config.remotes.is_empty() {
        return;
    }
    let mut ask = false;
    let asking = app.asking_remotes;
    theme::card_with(
        ui,
        icon::DESKTOP_TOWER,
        "Other machines",
        |ui| ask = again(ui, asking, "ask each one over SSH what it is"),
        |ui| {
            let Some(remotes) = &app.remotes else {
                ui.label("Asking them over SSH…");
                return;
            };
            for (host, verdict) in remotes {
                let (status, detail) = match verdict {
                    Verdict::Ready { probe, busy: false } => (
                        Status::Ok,
                        format!("{} · omnifrog {}", probe.describe(), probe.version),
                    ),
                    Verdict::Ready { probe, busy: true } => (
                        Status::Warning,
                        format!(
                            "{} · busy now: its worker waits for the other programs there",
                            probe.describe()
                        ),
                    ),
                    Verdict::LeftOut(why) => (Status::Missing, format!("left out: {why}")),
                    Verdict::Unreachable(why) => (Status::Missing, format!("unreachable: {why}")),
                };
                state_row(ui, status, host, &detail, 0.0, |_| ());
            }
            theme::note(
                ui,
                "They take passes beside this machine, each keeping its GPU until the step ends \
                 (`remotes` in the configuration file).",
            );
            if remotes
                .iter()
                .any(|(_, verdict)| matches!(verdict, Verdict::Unreachable(_)))
            {
                theme::note(
                    ui,
                    match app.agent {
                        Some(Agent::None) => {
                            "This window sees no ssh agent: SSH_AUTH_SOCK is not set where it was \
                             started, and no agent socket is under $XDG_RUNTIME_DIR. A key with a \
                             passphrase cannot be used without one."
                        }
                        Some(Agent::Known | Agent::Found(_)) | None => {
                            "ssh has to get in with a key and no question: is the machine on, and \
                             is the key in the agent (`ssh-add -l`; a key with a passphrase is \
                             added once a session with `ssh-add`)?"
                        }
                    },
                );
            }
        },
    );
    if ask {
        app.check_remotes();
    }
}

/// « Check again », or a spinner while it is under way; whether it was
/// clicked.
fn again(ui: &mut Ui, checking: bool, about: &str) -> bool {
    if checking {
        ui.spinner();
        return false;
    }
    ui.button(theme::with_icon(icon::ARROWS_CLOCKWISE, "Check again"))
        .on_hover_text(about)
        .clicked()
}

/// A line of a list of states: its mark, a name, the detail, which wraps,
/// and an action at the right end, in the `keep` points left to it. Not a
/// grid: one gives a wrapped column the width of its narrowest cell, and a
/// path then breaks at every slash. Where that leaves the detail no room,
/// it goes under the name and the action.
fn state_row(
    ui: &mut Ui,
    status: Status,
    name: &str,
    detail: &str,
    keep: f32,
    action: impl FnOnce(&mut Ui),
) {
    let p = palette(ui);
    if ui.available_width() < NAME_WIDTH + 26.0 + DETAIL_WIDTH + keep {
        egui::Sides::new().shrink_left().truncate().show(
            ui,
            |ui| {
                theme::status(ui, status);
                ui.label(RichText::new(name).color(p.strong));
            },
            action,
        );
        theme::note(ui, detail);
        return;
    }
    ui.horizontal_top(|ui| {
        let row = ui.spacing().interact_size.y;
        let centred = egui::Layout::left_to_right(egui::Align::Center);
        let size = egui::vec2(NAME_WIDTH + 26.0, row);
        ui.allocate_ui_with_layout(size, centred, |ui| {
            ui.set_min_size(size);
            theme::status(ui, status);
            ui.add(Label::new(RichText::new(name).color(p.strong)).truncate());
        });
        let width = ui.available_width() - keep;
        ui.allocate_ui_with_layout(
            egui::vec2(width, row),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_width(width);
                ui.add_space(5.0);
                theme::note(ui, detail);
            },
        );
        action(ui);
    });
}

fn automatic(app: &mut App, ui: &mut Ui) {
    let held = app.held();
    let enabled = held.is_none() && app.device.is_some();
    let held = held.unwrap_or("looking at the graphics card");
    let needed = app.checks.is_some() && !app.ready();
    theme::card(ui, icon::MAGIC_WAND, "Automatic setup", |ui| {
        let gpu = app
            .device
            .as_ref()
            .map(|(d, _)| d.gpu.label())
            .unwrap_or("…");
        ui.add(
            Label::new(format!(
                "Builds the Python environment with torch for {gpu} and MSST, downloads the two \
                 models, and sizes the inference for the card. Several gigabytes; what is \
                 already there is kept."
            ))
            .wrap(),
        );
        ui.horizontal_wrapped(|ui| {
            // The thing to do here as long as something is missing.
            let set_up = if needed {
                theme::action(ui, enabled, icon::MAGIC_WAND, "Set up automatically")
            } else {
                let text = theme::with_icon(icon::MAGIC_WAND, "Set up automatically");
                ui.add_enabled(enabled, Button::new(text))
            };
            if set_up.on_disabled_hover_text(held).clicked() {
                app.auto_setup(false);
            }
            let text = theme::with_icon(icon::ARROWS_CLOCKWISE, "Rebuild the environment");
            if ui
                .add_enabled(enabled, Button::new(text))
                .on_hover_text("remove the venv and MSST and install them again")
                .on_disabled_hover_text(held)
                .clicked()
            {
                app.auto_setup(true);
            }
        });
    });
}

/// What a click in the list of checks asked for.
#[derive(Default)]
struct Asked {
    browse: Option<Tool>,
    fetch: bool,
}

fn checks(app: &mut App, ui: &mut Ui) {
    let mut recheck = false;
    let checking = app.checking;
    let mut asked = Asked::default();
    theme::card_with(
        ui,
        icon::PACKAGE,
        "What is installed",
        |ui| recheck = again(ui, checking, "look for every tool again"),
        |ui| {
            let Some(checks) = &app.checks else {
                return;
            };
            let held = app.held();
            let detached = app.config_detached;
            let row = |ui: &mut Ui, check: &Check, asked: &mut Asked| {
                check_row(ui, check, held, detached, asked);
            };
            let (fine, rest): (Vec<&Check>, Vec<&Check>) = checks
                .iter()
                .filter(|c| c.name != "device")
                .partition(|c| c.status == Status::Ok);
            // What needs a look first, in full; what is fine on a line.
            for check in rest {
                row(ui, check, &mut asked);
            }
            if let Some(refused) = &app.tool_refused {
                theme::state(ui, Status::Missing, refused);
            }
            where_to_get_them(ui, checks);
            let names: Vec<&str> = fine.iter().map(|c| c.name.as_str()).collect();
            let title = format!("{} found", fine.len());
            theme::fold(
                ui,
                egui::Id::new("fine-checks"),
                &title,
                &names.join(", "),
                |ui| {
                    for check in fine {
                        row(ui, check, &mut asked);
                    }
                },
            );
        },
    );
    if recheck {
        app.recheck();
    }
    if let Some(tool) = asked.browse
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
    if asked.fetch {
        let keys = app.models_to_fetch();
        if !keys.is_empty() {
            app.fetch(keys);
        }
    }
}

/// A check, with what sees to it: `held` is why nothing can be started, and
/// `detached` whether a choice could not be saved.
fn check_row(ui: &mut Ui, check: &Check, held: Option<&str>, detached: bool, asked: &mut Asked) {
    state_row(
        ui,
        check.status.clone(),
        &check.name,
        &check.detail,
        124.0,
        |ui| {
            if let Some(tool) = Tool::here().find(|t| t.name() == check.name) {
                let text = theme::with_icon(icon::FOLDER_OPEN, "Choose…");
                if ui
                    .add_enabled(!detached, Button::new(text))
                    .on_hover_text(format!("where {} is", tool.name()))
                    .on_disabled_hover_text(DETACHED)
                    .clicked()
                {
                    asked.browse = Some(tool);
                }
            } else if check.name.starts_with("model") && check.status != Status::Ok {
                asked.fetch |= download(ui, held);
            }
        },
    );
}

/// The button that fetches the models; whether it was clicked.
fn download(ui: &mut Ui, held: Option<&str>) -> bool {
    let text = theme::with_icon(icon::DOWNLOAD_SIMPLE, "Download");
    ui.add_enabled(held.is_none(), Button::new(text))
        .on_disabled_hover_text(held.unwrap_or_default())
        .clicked()
}

/// Where the tools that are missing come from.
fn where_to_get_them(ui: &mut Ui, checks: &[Check]) {
    let missing: Vec<Tool> = checks
        .iter()
        .filter(|c| c.status == Status::Missing)
        .filter_map(|c| Tool::here().find(|t| t.name() == c.name))
        .collect();
    if missing.is_empty() {
        return;
    }
    let p = palette(ui);
    ui.add_space(4.0);
    ui.label(theme::title("Where to get them").color(p.strong));
    for tool in missing {
        ui.label(format!("{}: {}", tool.name(), where_to_get(tool)));
    }
    if cfg!(windows) {
        theme::note(
            ui,
            "A program in a tools folder beside omnifrog-gui.exe is found without being chosen.",
        );
    }
    ui.add_space(4.0);
}

fn models(app: &mut App, ui: &mut Ui) {
    let Some(catalogue) = app.catalogue.clone() else {
        theme::card(ui, icon::BRAIN, "Models", |ui| {
            theme::state(
                ui,
                Status::Missing,
                "The model catalogue could not be read.",
            );
        });
        return;
    };
    let mut changed = false;
    let mut fetch = false;
    let to_fetch = app.models_to_fetch();
    // What is on disk is read against the configuration as it was.
    let config = app.config.clone();
    let held = app.held();
    let detached = app.config_detached;
    theme::card(ui, icon::BRAIN, "Models", |ui| {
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
            let current = catalogue
                .get(key)
                .map(|m| m.name.clone())
                .unwrap_or_else(|_| format!("{key} (not in the catalogue)"));
            theme::row(ui, label, |ui| {
                if detached {
                    ui.disable();
                }
                theme::menu(ui, label, 420.0)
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
                                format!("  {}", icon::CHECK)
                            } else {
                                String::new()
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
                    })
                    .response
                    .on_hover_text(hint);
            });
        }
        if !to_fetch.is_empty() {
            ui.horizontal_wrapped(|ui| {
                theme::state(
                    ui,
                    Status::Warning,
                    format!("Not on disk: {}", to_fetch.join(", ")),
                );
                fetch = download(ui, held);
            });
        }
    });
    if changed {
        app.save_config();
    }
    if fetch {
        app.fetch(to_fetch);
    }
}

fn folders(app: &mut App, ui: &mut Ui) {
    let mut changed = false;
    let work = app.config.work_dir();
    let models = app.config.models_dir();
    let detached = app.config_detached;
    theme::card(ui, icon::FOLDERS, "Folders", |ui| {
        // Nothing chosen would be saved.
        if detached {
            ui.disable();
        }
        for (label, hint, current, slot) in [
            (
                "Work",
                "the jobs' temporaries: 30 to 45 GB a film, and a folder apart for its trials",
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
            theme::row_stacked(ui, label, |ui| {
                let path = current.display().to_string();
                ui.horizontal(|ui| {
                    if ui
                        .button(theme::with_icon(icon::FOLDER_OPEN, "Choose…"))
                        .on_hover_text(hint)
                        .clicked()
                        && let Some(dir) =
                            rfd::FileDialog::new().set_directory(&current).pick_folder()
                    {
                        *slot = Some(dir);
                        changed = true;
                    }
                    if slot.is_some()
                        && ui
                            .button(icon::ARROW_COUNTER_CLOCKWISE)
                            .on_hover_text("back to the default folder")
                            .clicked()
                    {
                        *slot = None;
                        changed = true;
                    }
                    ui.add(Label::new(&path).truncate())
                        .on_hover_text(format!("{path}\n{hint}"));
                });
            });
        }
        theme::row(ui, "Keep", |ui| {
            changed |= theme::checkbox(
                ui,
                &mut app.config.keep_work,
                "a job's temporaries after it succeeds",
            )
            .on_hover_text(
                "a film has two folders there, its own and its trials': each goes when its run \
                 succeeds, unless they are kept",
            )
            .changed();
        });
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
    use crate::view_film::tests::texts;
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

    /// The notices of the fonts are in the program, for whoever has it.
    #[test]
    fn the_licenses_of_the_fonts_can_be_read() {
        let mut app = App::build(
            &egui::Context::default(),
            Ok(Config::default()),
            None,
            false,
        );
        let texts = texts(1040.0, |root| {
            theme::set_open(root.ctx(), egui::Id::new("licenses"), true);
            theme::content(root, |root| ui(&mut app, root));
        })
        .join("\n");
        for notice in [
            "SIL OPEN FONT LICENSE Version 1.1",
            "The Inter Project Authors",
            "Copyright (c) 2020-2021 Phosphor Icons",
            "Permission is hereby granted",
        ] {
            assert!(texts.contains(notice), "{notice}");
        }
    }

    /// Nothing can be started, nor chosen, while the window and the file
    /// disagree: it would be refused without a word.
    #[test]
    fn nothing_is_offered_while_the_file_is_not_the_window_s() {
        let ctx = egui::Context::default();
        let mut app = App::build(&ctx, Ok(Config::default()), None, false);
        assert_eq!(app.held(), None);
        app.config_detached = true;
        assert_eq!(app.held(), Some(DETACHED));
        let check = |name: &str| Check {
            name: name.into(),
            status: Status::Missing,
            detail: "absent".into(),
            encoding: false,
        };
        // Enter on every control that takes it.
        for (held, detached, asks) in [(None, false, true), (Some(DETACHED), true, false)] {
            for name in ["model vo", "mkvmerge"] {
                let check = check(name);
                let ctx = egui::Context::default();
                let mut asked = Asked::default();
                for key in [None, Some(Key::Tab), Some(Key::Enter)] {
                    let input = RawInput {
                        events: key.map(pressed).into_iter().collect(),
                        ..Default::default()
                    };
                    let mut output = ctx.run_ui(input, |ui| {
                        check_row(ui, &check, held, detached, &mut asked);
                    });
                    output.textures_delta.clear();
                }
                assert_eq!(asked.fetch || asked.browse.is_some(), asks, "{name}");
            }
        }
    }

    fn pressed(key: Key) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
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

    /// The lists of machines and of checks, from the narrowest window to a
    /// wide one: what is wrong is said in full, what is fine is folded.
    #[test]
    fn what_is_wrong_is_in_view() {
        let check = |name: &str, status, detail: &str| Check {
            name: name.into(),
            status,
            detail: detail.into(),
            encoding: false,
        };
        // The first is the narrowest window with its text twice as large.
        for width in [380.0, 760.0, 1040.0, 1900.0] {
            let ctx = egui::Context::default();
            let mut app = App::build(&ctx, Ok(Config::default()), None, false);
            app.config.remotes = vec![Remote::new("gpu-box"), Remote::new("attic")];
            app.remotes = Some(vec![
                ("gpu-box".into(), Verdict::LeftOut("an old one".into())),
                ("attic".into(), Verdict::Unreachable("no route".into())),
            ]);
            app.checks = Some(vec![
                check("ffmpeg", Status::Ok, "/usr/bin/ffmpeg"),
                check("mkvmerge", Status::Missing, &"not found ".repeat(40)),
                check("model vo", Status::Warning, "1 to fetch"),
            ]);
            let texts = texts(width, |ui| {
                theme::content(ui, |ui| {
                    super::ui(&mut app, ui);
                });
            });
            for what in ["unreachable: no route", "left out: an old one", "mkvmerge"] {
                assert!(texts.iter().any(|t| t == what), "{what} at {width}");
            }
            for what in [
                "Choose…",
                "Download",
                "1 found",
                "ssh has to get in",
                "Rebuild the environment",
                "Check again",
            ] {
                assert!(texts.iter().any(|t| t.contains(what)), "{what} at {width}");
            }
            assert!(!texts.iter().any(|t| t == "/usr/bin/ffmpeg"));
        }
    }

    /// What the machine, the files and the other machines call themselves,
    /// as long as can be.
    #[test]
    fn the_longest_values_fit_any_window() {
        use crate::view_film::tests::{WIDTHS, long_path};
        use omnifrog_core::config::Inference;
        use omnifrog_core::remote::{Probe, protocol};
        use omnifrog_core::setup::{Device, Recommendation};
        let word = "w".repeat(150);
        let path = long_path().display().to_string();
        let ctx = egui::Context::default();
        let mut app = App::build(&ctx, Ok(Config::default()), None, false);
        app.catalogue = omnifrog_core::models::Catalogue::load().ok();
        let ready = |busy| Verdict::Ready {
            probe: Probe {
                version: word.clone(),
                protocol: protocol(),
                device: word.clone(),
                vram: Some((123.4, 128.0)),
                missing: Vec::new(),
            },
            busy,
        };
        let verdicts = [
            ready(false),
            ready(true),
            Verdict::LeftOut(path.clone()),
            Verdict::Unreachable(path.clone()),
        ];
        let host = |n: usize| format!("{n}{word}");
        app.config.remotes = (0..verdicts.len()).map(|n| Remote::new(host(n))).collect();
        for remote in &mut app.config.remotes {
            remote.batch_size = u32::MAX;
        }
        let verdicts = verdicts.into_iter().enumerate();
        app.remotes = Some(verdicts.map(|(n, verdict)| (host(n), verdict)).collect());
        app.config.work_dir = Some(long_path());
        app.config.models_dir = Some(long_path());
        app.config_error = Some(path.clone());
        app.tool_refused = Some(path.clone());
        app.checks = Some(
            [Status::Ok, Status::Warning, Status::Missing]
                .into_iter()
                .flat_map(|status| {
                    ["harlettizer", "model vo", &word].map(|name| Check {
                        name: name.into(),
                        status: status.clone(),
                        detail: path.clone(),
                        encoding: false,
                    })
                })
                .collect(),
        );
        for gpu in [Gpu::Cpu, Gpu::Mps] {
            for (inference, asking) in [(Inference::default(), false), (Inference::msst(), true)] {
                app.device = Some((
                    Device {
                        gpu,
                        name: word.clone(),
                        memory: Some(u64::MAX),
                    },
                    Recommendation {
                        inference: Inference::default(),
                        reason: path.clone(),
                    },
                ));
                app.config.inference = inference;
                app.config.inference.batch_size = u32::MAX;
                (app.asking_remotes, app.checking) = (asking, asking);
                app.config_detached = asking;
                if asking {
                    app.config.models.vo = word.clone();
                    app.config.models.vf = word.clone();
                }
                for width in WIDTHS {
                    let texts = texts(width, |ui| {
                        theme::set_open(ui.ctx(), egui::Id::new("licenses"), true);
                        theme::content(ui, |ui| super::ui(&mut app, ui));
                    });
                    assert!(texts.iter().any(|t| t == "Other machines"), "{texts:?}");
                }
            }
        }
    }
}
