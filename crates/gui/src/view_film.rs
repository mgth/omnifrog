//! The film tab: the file, its two tracks, the formats, the output; and,
//! under them wherever the view is scrolled to, Start.

use crate::app::{App, DubForm, Tab};
use crate::edit::settle;
use crate::run::clock;
use crate::theme::{self, icon, palette};
use crate::view_formats;
use egui::{Align, Button, CursorIcon, Label, Layout, RichText, Sense, TextWrapMode, Ui, vec2};
use omnifrog_core::config::{Config, Track};
use omnifrog_core::doctor::Status;
use omnifrog_core::probe::{AudioTrack, Media};
use std::time::Duration;

pub fn ui(app: &mut App, ui: &mut Ui) {
    app.config_banner(ui);
    not_ready(app, ui);
    if app.source.is_none() {
        no_film(app, ui);
        return;
    }
    film(app, ui);
    let Some(Ok(media)) = &app.media else {
        return;
    };
    let media = media.clone();
    theme::card(ui, icon::WAVEFORM, "Tracks", |ui| {
        tracks(app, ui, &media);
    });
    theme::columns(ui, app, formats, |app, ui| output(app, ui, &media));
}

/// What is missing before anything can run, and where to see to it.
fn not_ready(app: &mut App, ui: &mut Ui) {
    if app.checks.is_none() || app.ready() {
        return;
    }
    let missing = app
        .missing()
        .map(|c| c.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    // A missing encoder holds back only a run that has a stream to make with
    // it, and the pipeline refuses that one before it starts.
    let (status, what, then) = if app.can_start() {
        (
            Status::Warning,
            "An encoder is not ready:",
            " Only a run that has a stream to make with it is refused.",
        )
    } else {
        (Status::Missing, "Not ready to run:", "")
    };
    theme::banner(ui, status.clone(), |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::status(ui, status);
            ui.label(theme::title(what));
            ui.label(format!("missing {missing}.{then}"));
            if ui
                .button(theme::with_icon(icon::SLIDERS_HORIZONTAL, "Open Setup"))
                .clicked()
            {
                app.tab = Tab::Setup;
            }
        });
    });
}

/// Ask for films and open them.
fn choose_films(app: &mut App) {
    if let Some(paths) = rfd::FileDialog::new()
        .add_filter("Films", &["mkv", "mka", "m2ts", "mp4", "mk3d"])
        .add_filter("All files", &["*"])
        .pick_files()
    {
        app.open_many(paths);
    }
}

/// Nothing chosen yet: the two ways to choose, in the middle.
fn no_film(app: &mut App, ui: &mut Ui) {
    let p = palette(ui);
    theme::card_frame(ui, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(36.0);
            ui.label(RichText::new(icon::FILM_STRIP).size(44.0).color(p.accent));
            ui.add_space(4.0);
            ui.label(theme::title("Drop a film here").size(17.0).color(p.strong));
            ui.label(
                RichText::new("one with a spatial track and a dubbed one, or several films")
                    .color(p.muted),
            );
            ui.add_space(8.0);
            if theme::action(ui, !app.busy(), icon::FOLDER_OPEN, "Choose films…")
                .on_disabled_hover_text("a task is running")
                .clicked()
            {
                choose_films(app);
            }
            ui.add_space(36.0);
        });
    });
}

/// The film: its name, what it holds, and the films that follow it.
fn film(app: &mut App, ui: &mut Ui) {
    let Some(path) = app.source.clone() else {
        return;
    };
    let p = palette(ui);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    theme::card_frame(ui, |ui| {
        let mut choose = false;
        egui::Sides::new().shrink_left().truncate().show(
            ui,
            |ui| {
                ui.label(RichText::new(icon::FILM_STRIP).size(17.0).color(p.accent));
                ui.label(theme::title(name).size(15.0).color(p.strong))
                    .on_hover_text(path.display().to_string());
            },
            |ui| {
                choose = ui
                    .add_enabled(
                        !app.busy(),
                        Button::new(theme::with_icon(icon::FOLDER_OPEN, "Choose films…")),
                    )
                    .on_hover_text("or drop files on the window")
                    .on_disabled_hover_text("a task is running")
                    .clicked();
            },
        );
        if choose {
            choose_films(app);
        }
        if app.probing {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Reading the tracks…");
            });
        }
        match &app.media {
            Some(Ok(media)) => {
                let folder = path.parent().unwrap_or(&path).display();
                let line = format!("{} · {folder}", holds(media));
                ui.add(Label::new(RichText::new(line).color(p.muted)).truncate());
            }
            Some(Err(error)) => {
                theme::state(ui, Status::Missing, error);
            }
            None => {}
        }
        if !app.more.is_empty() {
            let films = format!("{} films in order", app.more.len() + 1);
            theme::fold(ui, egui::Id::new("films"), &films, "", |ui| {
                for (i, path) in std::iter::once(&path).chain(&app.more).enumerate() {
                    ui.add(Label::new(format!("{}.  {}", i + 1, path.display())).truncate());
                }
            });
            theme::note(
                ui,
                "The tracks below apply to the first film. Each later film uses automatic track \
                 selection. Other settings apply to all films.",
            );
        }
    });
    ui.add_space(theme::GAP - ui.spacing().item_spacing.y);
}

/// What a film holds, on one line.
fn holds(media: &Media) -> String {
    format!(
        "{}{} · {} · {}",
        media
            .title
            .as_deref()
            .map(|t| format!("{t} · "))
            .unwrap_or_default(),
        count(media.audio.len(), "audio track"),
        count(media.subtitles, "subtitle"),
        if media.duration > 0.0 {
            clock(Duration::from_secs_f64(media.duration))
        } else {
            "duration unknown".into()
        }
    )
}

fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// The tracks, each with the one part it can take: a scene is the original,
/// a channel track is the dub. A click on a track gives it that part.
fn tracks(app: &mut App, ui: &mut Ui, media: &Media) {
    theme::note(
        ui,
        "The original is the spatial track whose dialogue is replaced; the dub is the channel \
         track the new dialogue is taken from.",
    );
    let p = palette(ui);
    let chosen = [app.original, app.dub];
    let rows: Vec<bool> = media
        .audio
        .iter()
        .map(|track| chosen.contains(&Some(track.index)))
        .collect();
    // Short of room, as with the text made larger, what a track is goes
    // under one heading, over its description.
    let stacked = ui.available_width() < TRACKS_WIDTH;
    let headings: &[&str] = if stacked {
        &["Original", "Dub", "#", "Track"]
    } else {
        &[
            "Original", "Dub", "#", "Codec", "Channels", "Bitrate", "Language", "Track",
        ]
    };
    egui::Grid::new(("tracks", stacked))
        .num_columns(headings.len())
        .min_col_width(20.0)
        .spacing([14.0, 4.0])
        .with_row_color(move |row, _| {
            let chosen = *rows.get(row.checked_sub(1)?)?;
            chosen.then_some(p.tint)
        })
        .show(ui, |ui| {
            for name in headings {
                ui.label(RichText::new(*name).small().color(p.muted));
            }
            ui.end_row();
            for track in &media.audio {
                track_row(app, ui, track, stacked);
                ui.end_row();
            }
        });
    if media.audio.iter().all(|t| !t.is_spatial()) {
        theme::state(
            ui,
            Status::Missing,
            "No spatial track (TrueHD Atmos, E-AC-3 JOC, DTS:X, Auro-3D) in this file.",
        );
    }
}

/// The width the tracks need to have a column for each thing said of them.
const TRACKS_WIDTH: f32 = 560.0;

fn track_row(app: &mut App, ui: &mut Ui, track: &AudioTrack, stacked: bool) {
    let p = palette(ui);
    let spatial = track.is_spatial();
    let this = Some(track.index);
    let middle = |ui: &mut Ui, add: &mut dyn FnMut(&mut Ui)| {
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            ui.add_space(8.0);
            add(ui);
        });
    };
    middle(ui, &mut |ui| {
        ui.add_enabled_ui(spatial, |ui| {
            theme::radio(ui, &mut app.original, this, "")
                .on_disabled_hover_text("no scene in this track: nothing to re-voice");
        });
    });
    middle(ui, &mut |ui| {
        ui.add_enabled_ui(!spatial, |ui| {
            theme::radio(ui, &mut app.dub, this, "")
                .on_disabled_hover_text("a scene: the dub is taken from a channel track");
        });
    });
    let chosen = this == app.original || this == app.dub;
    let color = if chosen { p.strong } else { p.text };
    let mut clicked = false;
    let mut cell = |ui: &mut Ui, wrap: TextWrapMode, text: RichText| {
        clicked |= ui
            .add(
                Label::new(text)
                    .wrap_mode(wrap)
                    .selectable(false)
                    .sense(Sense::click()),
            )
            .on_hover_cursor(CursorIcon::PointingHand)
            .clicked();
    };
    let whole = TextWrapMode::Extend;
    cell(
        ui,
        whole,
        RichText::new(track.index.to_string()).color(p.muted),
    );
    let rate = match track.bit_rate {
        0 => "—".to_string(),
        rate => format!("{} kb/s", rate / 1000),
    };
    let language = track.language.as_deref().unwrap_or("und");
    let (codec, layout) = (track.codec.name(), track.layout());
    if !stacked {
        cell(ui, whole, theme::title(codec).color(color));
        for text in [&*layout, &*rate, language] {
            cell(ui, whole, RichText::new(text).color(color));
        }
    }
    // The last column takes what is left, so the row is as wide as the card.
    let width = ui.available_width();
    ui.vertical(|ui| {
        ui.set_min_width(width);
        if stacked {
            let text = format!("{codec} · {layout} · {rate} · {language}");
            let text = theme::title(text).color(color);
            cell(ui, TextWrapMode::Truncate, text);
        }
        let row = vec2(width, ui.spacing().interact_size.y);
        ui.allocate_ui_with_layout(row, Layout::left_to_right(Align::Center), |ui| {
            let text = RichText::new(description(track)).color(color);
            cell(ui, TextWrapMode::Truncate, text);
        });
        if let Some(why) = &track.probe_error {
            theme::state(
                ui,
                Status::Warning,
                format!("the decoder could not read it: {why}"),
            );
        }
    });
    if clicked {
        if spatial {
            app.original = this;
        } else {
            app.dub = this;
        }
    }
}

/// What tells a track from the others, beyond its codec: the scene it
/// carries, its title, whether it is the programme.
fn description(track: &AudioTrack) -> String {
    let kind = if track.is_spatial() {
        icon::CUBE
    } else {
        icon::SPEAKER_HIGH
    };
    let mut parts = Vec::new();
    parts.extend(track.spatial.as_ref().map(|spatial| spatial.summary()));
    parts.extend(track.title.as_ref().map(|title| format!("« {title} »")));
    if track.side {
        parts.push("[side track]".into());
    }
    theme::with_icon(kind, &parts.join("  "))
}

fn formats(app: &mut App, ui: &mut Ui) {
    let drawn = app.config.clone();
    theme::card(ui, icon::STACK, "Formats", |ui| {
        theme::note(
            ui,
            if track_count(&app.config) > 1 {
                "The film is separated once, and encoded as each track that is asked for."
            } else {
                "The run writes a track for each format that is on."
            },
        );
        let judged = app.judged();
        let gpus = app.gpus();
        view_formats::ui(ui, &mut app.config, &judged, gpus.as_ref());
    });
    if settle(ui, &mut app.edit, drawn, &mut app.config) {
        app.save_config();
    }
}

/// How many tracks a run writes: an IAMF in both codecs is two.
fn track_count(config: &Config) -> usize {
    Track::of(&config.encoders, &config.iamf_codecs, &config.iamf_opts).len()
}

/// What the two choices of file say, for a run of this many tracks.
fn written_as(tracks: usize) -> (&'static str, &'static str) {
    if tracks > 1 {
        (
            ".mka — each new track alone",
            ".mkv — the whole film with them",
        )
    } else {
        (
            ".mka — the new track alone",
            ".mkv — the whole film with it",
        )
    }
}

fn output(app: &mut App, ui: &mut Ui, media: &Media) {
    let tracks = track_count(&app.config);
    let form = &mut app.form;
    theme::card(ui, icon::EXPORT, "Output", |ui| {
        theme::row_stacked(ui, "File", |ui| {
            let (mka, mkv) = written_as(tracks);
            theme::radio(ui, &mut form.mkv, false, mka);
            ui.add_enabled_ui(!form.trial, |ui| {
                theme::radio(ui, &mut form.mkv, true, mkv)
                    .on_disabled_hover_text("a trial writes an .mka to listen to");
            });
        });
        theme::row(ui, "Folder", |ui| folder(ui, form));
        theme::row_stacked(ui, "Trial", |ui| trial(ui, form, media));
        theme::row_stacked(ui, "Voices", |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut form.gain_db)
                        .range(-12.0..=12.0)
                        .speed(0.1)
                        .fixed_decimals(1)
                        .suffix(" dB"),
                )
                .on_hover_text("on top of the levelling against the original's dialogue");
                theme::note(ui, "louder or softer");
            });
            theme::checkbox(ui, &mut form.cancel_duplicates, "cancel the duplicates")
                .on_hover_text(
                    "move the dub's voices onto the original's clock and take out the music and \
                     effects they still carry",
                );
        });
        theme::row(ui, "Earlier run", |ui| {
            theme::checkbox(ui, &mut form.restart, "start over, whatever it left").on_hover_text(
                "otherwise a run picks up at the first step not done with these settings",
            );
        });
    });
}

fn folder(ui: &mut Ui, form: &mut DubForm) {
    if ui
        .button(theme::with_icon(icon::FOLDER_OPEN, "Choose…"))
        .clicked()
        && let Some(dir) = rfd::FileDialog::new().pick_folder()
    {
        form.out_dir = Some(dir);
    }
    let Some(dir) = &form.out_dir else {
        ui.label("beside the film");
        return;
    };
    let dir = dir.display().to_string();
    if ui
        .button(icon::ARROW_COUNTER_CLOCKWISE)
        .on_hover_text("beside the film")
        .clicked()
    {
        form.out_dir = None;
    }
    ui.add(Label::new(&dir).truncate()).on_hover_text(&dir);
}

/// A trial's switch, then its length and where it starts.
fn trial(ui: &mut Ui, form: &mut DubForm, media: &Media) {
    if theme::checkbox(ui, &mut form.trial, "only a passage, to listen to").changed() && form.trial
    {
        form.mkv = false;
    }
    ui.add_enabled_ui(form.trial, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::DragValue::new(&mut form.seconds)
                    .range(10.0..=36_000.0)
                    .speed(5.0)
                    .suffix(" s"),
            );
            ui.label("from");
            let end = if media.duration > 0.0 {
                media.duration
            } else {
                36_000.0
            };
            ui.add(
                egui::DragValue::new(&mut form.start)
                    .range(0.0..=end)
                    .speed(1.0)
                    .custom_formatter(|s, _| time_of_day(s))
                    .custom_parser(omnifrog_core::extract::parse_clock),
            )
            .on_hover_text(
                "where in the film the trial starts, as h:mm:ss; it starts at the original's \
                 first keyframe there, a tenth of a second later at most",
            );
            if form.start > 0.0
                && ui
                    .button(icon::ARROW_COUNTER_CLOCKWISE)
                    .on_hover_text("from the beginning")
                    .clicked()
            {
                form.start = 0.0;
            }
        });
    });
    if form.trial {
        theme::note(
            ui,
            "written to a file of its own, from a work folder of its own: the film's track and \
             where its run stopped are left as they are",
        );
    }
}

/// Whether there is a film to start on, and so a [`start_bar`] to draw.
pub fn can_ask(app: &App) -> bool {
    app.source.is_some() && matches!(app.media, Some(Ok(_)))
}

/// Why Start is not to be clicked now.
fn why_not(app: &App) -> Option<&'static str> {
    if app.busy() {
        Some("a task is running")
    } else if app.config_detached {
        Some(crate::app::DETACHED)
    } else if app.checks.is_none() {
        Some("checking the setup")
    } else if !app.can_start() {
        Some("the setup is not complete")
    } else if app.original.is_none() || app.dub.is_none() {
        Some("choose the original and the dub")
    } else {
        None
    }
}

/// Start, in view wherever the tab is scrolled to, beside what it will
/// write or why it cannot.
pub fn start_bar(app: &mut App, ui: &mut Ui) {
    let detached = app.config_detached;
    let why_not = why_not(app);
    let gpu_refused = app.gpu_refused();
    let p = palette(ui);
    let (mut start, mut reload) = (false, false);
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), 34.0),
        Layout::right_to_left(Align::Center),
        |ui| {
            let button = theme::action(ui, why_not.is_none(), icon::PLAY, "Start");
            start = match why_not {
                Some(why) => {
                    button.on_disabled_hover_text(why);
                    false
                }
                None => button.clicked(),
            };
            // The banner that has it may be scrolled out of view.
            if detached && !app.busy() {
                reload = ui.button(crate::app::reload_label()).clicked();
            }
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                let writes = writes(app);
                match why_not.or(gpu_refused.as_deref()) {
                    // Only to wait for: nothing here to see to.
                    Some(why) if app.busy() || (app.checks.is_none() && !detached) => {
                        ui.label(RichText::new(why).color(p.muted));
                    }
                    Some(why) => {
                        let why = theme::with_icon(icon::WARNING, why);
                        ui.add(Label::new(RichText::new(&why).color(p.warn)).truncate())
                            .on_hover_text(&why);
                    }
                    None => {
                        ui.add(Label::new(RichText::new(&writes).color(p.muted)).truncate())
                            .on_hover_text(&writes);
                    }
                }
            });
        },
    );
    if start {
        app.dub();
    }
    if reload {
        app.reload_config();
    }
}

/// The question before a run that would write over tracks made with other
/// settings: one for all its films, before the first starts.
pub fn ask(app: &mut App, ui: &Ui) {
    let Some(crate::task::Asked { existing, .. }) = &app.asked else {
        return;
    };
    let mut answer = None;
    let frame = egui::Frame::popup(ui.style()).inner_margin(16);
    let modal = egui::Modal::new(egui::Id::new("existing")).frame(frame);
    // What is around the list, with the note on two lines: the buttons stay
    // in view in the smallest window with its text twice as large.
    let around = 170.0;
    let room = ui.ctx().content_rect().height() - around;
    let modal = modal.show(ui.ctx(), |ui| {
        ui.set_width(ui.available_width().min(560.0));
        ui.label(theme::title(match existing.len() {
            1 => "A track is already there".to_string(),
            n => format!("{n} tracks are already there"),
        }));
        egui::ScrollArea::vertical()
            .max_height(room.min(320.0))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for found in existing {
                    let name = found.path.file_name().unwrap_or_default();
                    ui.add_space(4.0);
                    ui.add(Label::new(name.to_string_lossy()).wrap())
                        .on_hover_text(found.path.display().to_string());
                    theme::note(ui, found.why());
                }
            });
        ui.add_space(8.0);
        theme::note(
            ui,
            "Kept, a track stays as it is, and the new one is written beside it with a number, -v2.",
        );
        ui.horizontal_wrapped(|ui| {
            if theme::action(ui, true, icon::STACK, "Keep both").clicked() {
                answer = Some(Some(false));
            }
            if ui.button("Replace").clicked() {
                answer = Some(Some(true));
            }
            if ui.button("Cancel").clicked() {
                answer = Some(None);
            }
        });
    });
    if modal.should_close() {
        answer = answer.or(Some(None));
    }
    if let Some(answer) = answer {
        app.answer(answer);
    }
}

/// What a run would write, in one line.
fn writes(app: &App) -> String {
    let form = &app.form;
    let mut text = String::new();
    let films = app.more.len() + 1;
    let seconds = form.seconds;
    let from = match form.start {
        start if start > 0.0 => format!(" from {}", time_of_day(start)),
        _ => String::new(),
    };
    text += &match (form.trial, films) {
        (false, 1) => String::new(),
        (false, _) => format!("{films} films · "),
        (true, 1) => format!("A trial of {seconds} s{from} · "),
        (true, _) => format!("{films} films, a trial of {seconds} s of each{from} · "),
    };
    text += &view_formats::chosen(&app.config).join(", ");
    text += if form.mkv && !form.trial {
        " · .mkv"
    } else {
        " · .mka"
    };
    match &form.out_dir {
        Some(dir) => text + " in " + &dir.display().to_string(),
        None => text + " beside the film",
    }
}

/// Seconds into the film as `h:mm:ss`, with the fraction of one that is
/// asked for: a trial's file is named for it.
fn time_of_day(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    let s = seconds as u64;
    let text = seconds.to_string();
    let rest = text.find('.').map_or("", |at| &text[at..]);
    format!("{}:{:02}:{:02}{rest}", s / 3600, s / 60 % 60, s % 60)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use omnifrog_core::doctor::Check;
    use omnifrog_core::extract::parse_clock;
    use omnifrog_core::probe::{Codec, Spatial};
    use std::path::PathBuf;

    /// The choices of file count the tracks a run writes: one format in two
    /// codecs is two, and free options that name the codec leave one.
    #[test]
    fn the_files_offered_are_told_by_the_tracks_written() {
        let offered = |encoders: &str, codecs: &str, free: &str| {
            let (encoders, codecs) = (encoders.parse().unwrap(), codecs.parse().unwrap());
            written_as(Track::of(&encoders, &codecs, free).len()).0
        };
        let (one, each) = (written_as(1).0, written_as(2).0);
        assert_ne!(one, each);
        assert_eq!(offered("iamf", "flac", ""), one);
        assert_eq!(offered("iamf", "flac,opus", ""), each);
        assert_eq!(offered("iamf", "flac,opus", "--codec opus"), one);
        assert_eq!(offered("hz,iamf", "flac,opus", "--codec opus"), each);
    }

    /// The first is the narrowest window with its text twice as large.
    pub const WIDTHS: [f32; 4] = [380.0, 760.0, 1040.0, 1900.0];

    /// What `draw` puts on a screen of `size` once `events` are in, each
    /// shape with the part of the screen it may show in.
    fn shapes(
        ctx: &egui::Context,
        size: egui::Vec2,
        events: Vec<egui::Event>,
        draw: &mut dyn FnMut(&mut Ui),
    ) -> Vec<(egui::Rect, egui::Shape)> {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            events,
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, draw);
        output.textures_delta.clear();
        let mut shapes = Vec::new();
        for shape in output.shapes {
            let parts = match shape.shape {
                egui::Shape::Vec(parts) => parts,
                one => vec![one],
            };
            // A shadow may fall past the edge.
            let shadow = |part: &egui::Shape| match part {
                egui::Shape::Rect(rect) => rect.blur_width > 0.0,
                _ => false,
            };
            let parts = parts.into_iter().filter(|part| !shadow(part));
            shapes.extend(parts.map(|part| (shape.clip_rect, part)));
        }
        shapes
    }

    /// Where the button that says `name` is, and the part of the screen it
    /// may show in.
    fn button(shapes: &[(egui::Rect, egui::Shape)], name: &str) -> (egui::Rect, egui::Rect) {
        let named = shapes.iter().find_map(|(clip, shape)| match shape {
            egui::Shape::Text(text) if text.galley.text().ends_with(name) => {
                // Its padding, which theme::install sets.
                Some((text.visual_bounding_rect().expand2(vec2(10.0, 4.0)), *clip))
            }
            _ => None,
        });
        named.unwrap_or_else(|| panic!("{name} is not drawn"))
    }

    /// What `draw` puts on a screen this wide, as its texts.
    pub fn texts(width: f32, mut draw: impl FnMut(&mut Ui)) -> Vec<String> {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut drawn = Vec::new();
        for _ in 0..3 {
            // What is below the screen is not drawn, and so not looked at.
            drawn = shapes(&ctx, vec2(width, 20_000.0), Vec::new(), &mut draw);
        }
        // Every one that runs past the edge, to be told all at once.
        let mut past = Vec::new();
        let texts: Vec<_> = drawn
            .iter()
            .filter_map(|(clip, shape)| {
                let clip = clip.right();
                // Cards, menus and fields too, not only what is written. What
                // draws nothing has no place: a button without a name has an
                // empty text.
                let rect = shape.visual_bounding_rect();
                let right = match rect.is_finite() {
                    false => 0.0,
                    // A field shows a part of what is typed in it.
                    true if clip < width => rect.right().min(clip),
                    true => rect.right(),
                };
                match shape {
                    egui::Shape::Text(text) if text.galley.text().is_empty() => None,
                    egui::Shape::Text(text) => {
                        let text = text.galley.text().to_string();
                        if right > width {
                            past.push(format!("{right}: {text:?}"));
                        }
                        Some(text)
                    }
                    shape => {
                        // A rule across the window ends with half its thickness.
                        if right > width + 0.5 {
                            past.push(format!("{right}: {shape:?}"));
                        }
                        None
                    }
                }
            })
            .collect();
        assert!(past.is_empty(), "past {width}:\n{}", past.join("\n"));
        assert!(
            !texts
                .iter()
                .any(|t| t.contains("use of") && t.contains("ID")),
            "{texts:?}"
        );
        texts
    }

    fn track(index: u32, codec: Codec, spatial: Option<Spatial>) -> AudioTrack {
        AudioTrack {
            index,
            stream: index,
            codec,
            profile: None,
            channels: 6,
            sample_rate: 48_000,
            bit_rate: 640_000,
            language: None,
            title: Some("a title that goes on and on ".repeat(8)),
            default: false,
            start: 0.0,
            side: index == 3,
            spatial,
            probe_error: (index == 3).then(|| "no such thing".into()),
        }
    }

    /// The whole tab, from the narrowest window to a wide one: nothing runs
    /// off its edge, no two controls share an identity, and what matters is
    /// there.
    #[test]
    fn the_tab_fits_any_window() {
        let scene = Spatial {
            label: "TrueHD".into(),
            kind: "atmos".into(),
            objects: Some(13),
            fixed: Some(1),
            presentation: None,
            experimental: false,
        };
        for width in WIDTHS {
            let ctx = egui::Context::default();
            let mut app = App::build(&ctx, Ok(Config::default()), None, false);
            app.config.encoders = "hz,dee,joc,dtsx,iamf".parse().unwrap();
            app.checks = Some(vec![Check {
                name: "harletty".into(),
                status: Status::Missing,
                detail: "not found".into(),
                encoding: false,
            }]);
            app.source = Some(PathBuf::from("/films/".to_string() + &"long".repeat(40)));
            app.more = vec!["/films/second.mkv".into()];
            app.media = Some(Ok(Media {
                path: "/films/first.mkv".into(),
                duration: 60.0,
                title: None,
                audio: vec![
                    track(1, Codec::TrueHd, Some(scene.clone())),
                    track(2, Codec::Ac3, None),
                    track(3, Codec::Ac3, None),
                ],
                subtitles: 1,
                video: 1,
            }));
            app.original = Some(1);
            app.dub = Some(2);
            let before = app.config.clone();
            let texts = texts(width, |ui| {
                theme::content(ui, |ui| super::ui(&mut app, ui));
                start_bar(&mut app, ui);
            });
            assert_eq!(app.config, before);
            for what in ["Tracks", "Formats", "Output", "missing harletty."] {
                assert!(texts.iter().any(|t| t == what), "{what} at {width}");
            }
            for what in [
                "Start",
                "the setup is not complete",
                "2 films in order",
                "a title that",
                "640 kb/s",
            ] {
                assert!(texts.iter().any(|t| t.contains(what)), "{what} at {width}");
            }
        }
    }

    /// Said beside Start, which stays: a run whose streams are all kept
    /// does without the GPU.
    #[test]
    fn a_gpu_that_cannot_be_used_does_not_hold_start() {
        use omnifrog_core::gpu::{Gpus, Mode};
        let mut app = ready(&egui::Context::default());
        app.config.encoders = "hz".parse().unwrap();
        app.config.hz_opts = "--gpu cuda".into();
        let mut bar = |cards| {
            app.gpus = Some((
                None,
                Gpus {
                    built: Some(vec![Mode::Cuda]),
                    cards,
                },
            ));
            assert_eq!(why_not(&app), None);
            texts(1040.0, |ui| start_bar(&mut app, ui)).join("\n")
        };
        let said = bar(vec![Mode::Hip]);
        assert!(said.contains("no NVIDIA card"), "{said}");
        let said = bar(vec![Mode::Cuda]);
        assert!(!said.contains("NVIDIA"), "{said}");
    }

    /// The settings of every format open, each with all it can show, in the
    /// narrowest window: they stay in it.
    #[test]
    fn the_settings_of_every_format_fit_the_narrowest_window() {
        for format in ["hz", "dee", "joc", "dtsx", "iamf,iamf-bed"] {
            let mut app = ready(&egui::Context::default());
            app.config.encoders = format.parse().unwrap();
            app.config.hz_opts = "--gpu cuda --thorough --drc off".into();
            app.config.joc_opts = "--gpu cuda --bitrate 1024 --dialnorm -24".into();
            app.config.dts_opts = "--gpu cuda --bits 16".into();
            app.config.iamf_codecs = "flac,opus".parse().unwrap();
            app.config.iamf_bitrate = 256;
            // The GPU of the options is not to be had, which the row says.
            app.gpus = Some((
                None,
                omnifrog_core::gpu::Gpus {
                    built: Some(vec![omnifrog_core::gpu::Mode::Hip]),
                    cards: vec![omnifrog_core::gpu::Mode::Hip],
                },
            ));
            let before = app.config.clone();
            let texts = texts(380.0, |ui| {
                crate::view_formats::tests::unfold(ui.ctx());
                theme::content(ui, |ui| super::ui(&mut app, ui));
            });
            assert_eq!(app.config, before);
            let setting = match format {
                "hz" => "Search",
                "dee" => "Elements",
                "joc" => "Bitrate",
                "dtsx" => "Speakers",
                _ => "Codecs",
            };
            assert!(texts.iter().any(|t| t == setting), "{format}: {texts:?}");
        }
    }

    /// A path with nowhere to break a line, longer than any window.
    pub fn long_path() -> PathBuf {
        ["", &"f".repeat(120), &"g".repeat(120), &"h".repeat(120)]
            .join("/")
            .into()
    }

    /// Everything that is typed, chosen or read from a file, as long as it
    /// can be, from the narrowest window to a wide one: what is long is cut or
    /// wraps, and nothing pushes its card out.
    #[test]
    fn the_longest_values_fit_any_window() {
        let word = "w".repeat(150);
        let mut app = ready(&egui::Context::default());
        app.config.encoders = "hz,dee,joc,dtsx,iamf,iamf-bed".parse().unwrap();
        app.config.hz_opts = format!("--gpu {word} --drc {word} --thorough --curves");
        app.config.joc_opts = format!("--gpu {word} --bitrate {word} --dialnorm -23.123456789012");
        app.config.dts_opts = format!("--gpu {word} --layout {word} --bits {word}");
        app.config.iamf_codecs = "flac,opus".parse().unwrap();
        app.config.iamf_bitrate = u32::MAX;
        app.config_error = Some(long_path().display().to_string());
        app.source = Some(long_path().with_extension("mkv"));
        app.more = vec![long_path(); 12];
        let named = |index, codec, scene: bool| AudioTrack {
            channels: 24,
            bit_rate: 24_567_000,
            language: Some("zh-hant-hk".into()),
            title: Some(word.clone()),
            probe_error: Some(long_path().display().to_string()),
            ..track(
                index,
                codec,
                scene.then(|| Spatial {
                    label: word.clone(),
                    kind: "dtsx".into(),
                    objects: Some(118),
                    fixed: Some(16),
                    presentation: Some(word.clone()),
                    experimental: true,
                }),
            )
        };
        app.media = Some(Ok(Media {
            path: long_path(),
            duration: 0.0,
            title: Some(word.clone()),
            audio: vec![
                named(101, Codec::TrueHd, true),
                named(102, Codec::Ac3, false),
            ],
            subtitles: 128,
            video: 1,
        }));
        (app.original, app.dub) = (Some(101), Some(102));
        app.form.out_dir = Some(long_path());
        app.form.gain_db = -12.0;
        app.form.trial = true;
        let missing = |name: &str, encoding| Check {
            name: name.into(),
            status: Status::Missing,
            detail: long_path().display().to_string(),
            encoding,
        };
        let options = ["", "--codec opus --headphones", "--codec \"opus"];
        let times = [
            (300.0, 3723.025),
            (35_999.123_456_789, 35_999.123_456_789),
            (12.000_000_000_1, 0.000_000_000_1),
        ];
        for (n, (seconds, start)) in times.into_iter().enumerate() {
            // Before the GPUs are known, with none, and with one.
            app.gpus = (n > 0).then(|| {
                let modes = vec![omnifrog_core::gpu::Mode::Hip; n - 1];
                (
                    None,
                    omnifrog_core::gpu::Gpus {
                        built: Some(modes.clone()),
                        cards: modes,
                    },
                )
            });
            (app.form.seconds, app.form.start) = (seconds, start);
            app.config.iamf_opts = match n {
                // The controls in use, then the free options in their place.
                0 => String::new(),
                _ => format!("{} {word}", options[n]),
            };
            app.config_detached = n == 1;
            app.checks = Some(match n {
                0 => Vec::new(),
                1 => vec![missing("harlettizer", true), missing(&word, true)],
                _ => vec![missing("ffmpeg", false), missing(&word, false)],
            });
            for width in WIDTHS {
                let texts = texts(width, |ui| {
                    crate::view_formats::tests::unfold(ui.ctx());
                    theme::set_open(ui.ctx(), egui::Id::new("films"), true);
                    theme::content(ui, |ui| super::ui(&mut app, ui));
                    start_bar(&mut app, ui);
                });
                assert!(texts.iter().any(|t| *t == time_of_day(start)), "{texts:?}");
            }
        }
        // A film that does not read, and one being read.
        app.media = Some(Err(long_path().display().to_string()));
        app.probing = true;
        texts(380.0, |ui| theme::content(ui, |ui| super::ui(&mut app, ui)));
    }

    /// An app with a film whose two tracks are chosen, on a machine where
    /// nothing is missing.
    pub fn ready(ctx: &egui::Context) -> App {
        let mut app = App::build(ctx, Ok(Config::default()), None, false);
        app.checks = Some(Vec::new());
        app.source = Some("/films/first.mkv".into());
        app.media = Some(Ok(Media {
            path: "/films/first.mkv".into(),
            duration: 60.0,
            title: None,
            audio: vec![track(1, Codec::TrueHd, None), track(2, Codec::Ac3, None)],
            subtitles: 0,
            video: 1,
        }));
        app.original = Some(1);
        app.dub = Some(2);
        app
    }

    /// Beside Start: how many films, and how much of each.
    #[test]
    fn start_says_how_many_films_a_trial_takes() {
        let mut app = ready(&egui::Context::default());
        app.form.trial = true;
        app.form.seconds = 60.0;
        assert!(writes(&app).starts_with("A trial of 60 s · "));
        app.form.start = 3723.5;
        assert!(writes(&app).starts_with("A trial of 60 s from 1:02:03.5 · "));
        app.form.start = 0.0;
        app.more = vec!["/films/second.mkv".into(), "/films/third.mkv".into()];
        assert!(writes(&app).starts_with("3 films, a trial of 60 s of each · "));
        app.form.trial = false;
        assert!(writes(&app).starts_with("3 films · "));
    }

    /// One question for all the films, at any width, before any starts; and
    /// what is agreed to is what was shown.
    #[test]
    fn a_run_asks_before_it_replaces_a_track_made_otherwise() {
        use omnifrog_core::existing::{Existing, Replace};
        let asked = |existing| crate::task::Asked {
            dub: crate::task::Dub {
                source: "/films/first.mkv".into(),
                more: vec!["/films/second.mkv".into()],
                ..Default::default()
            },
            existing,
        };
        let mut app = ready(&egui::Context::default());
        assert!(texts(1040.0, |ui| ask(&mut app, ui)).is_empty());

        let found = |name: &str, differs: &[&str]| Existing {
            path: format!("/films/{name}.mka").into(),
            stamp: Some((name.len() as u64, None)),
            differs: differs.iter().map(|text| text.to_string()).collect(),
        };
        let long = "options of hz: --gpu hip, now --gpu hip --thorough --overlay-level=-3";
        let shown = vec![found("first", &[long]), found("second", &[])];
        app.asked = Some(asked(shown.clone()));
        assert!(app.busy());
        for width in WIDTHS {
            let said = texts(width, |ui| ask(&mut app, ui)).join("\n");
            for part in [
                "2 tracks are already there",
                "first.mka",
                long,
                "second.mka",
                "its settings are not known",
                "Keep both",
                "Replace",
                "Cancel",
            ] {
                assert!(said.contains(part), "{part}: {said}");
            }
        }
        // Drawn, it waits for its answer.
        assert!(app.asked.is_some());

        // A name with nowhere to break, and a setting.
        let endless = Existing {
            path: long_path(),
            stamp: None,
            differs: vec!["w".repeat(150)],
        };
        app.asked = Some(asked(vec![endless; 3]));
        for width in WIDTHS {
            let said = texts(width, |ui| ask(&mut app, ui)).join("\n");
            assert!(said.contains("3 tracks are already there"), "{said}");
        }

        let jobs = asked(shown.clone()).answered(true).jobs();
        assert_eq!(jobs.len(), 2);
        assert!(
            jobs.iter()
                .all(|job| job.replace == Replace::These(shown.clone()))
        );
        let jobs = asked(shown).answered(false).jobs();
        assert!(jobs.iter().all(|job| job.replace == Replace::Nothing));
        app.answer(None);
        assert!(!app.busy() && app.run.is_none());
    }

    /// However many tracks it lists, the question can be answered.
    #[test]
    fn the_buttons_of_the_question_stay_on_screen() {
        let found = omnifrog_core::existing::Existing {
            path: format!("/films/{}.mka", "a long name ".repeat(12)).into(),
            stamp: None,
            differs: vec!["options of hz: --gpu hip, now --thorough".into(); 3],
        };
        let mut app = ready(&egui::Context::default());
        app.asked = Some(crate::task::Asked {
            dub: Default::default(),
            existing: vec![found; 12],
        });
        // The smallest window, and with its text twice as large.
        for size in [vec2(380.0, 280.0), vec2(760.0, 560.0)] {
            let ctx = egui::Context::default();
            theme::install(&ctx);
            let mut drawn = Vec::new();
            for _ in 0..3 {
                drawn = shapes(&ctx, size, Vec::new(), &mut |ui| ask(&mut app, ui));
            }
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, size);
            for name in ["Keep both", "Replace", "Cancel"] {
                let (place, clip) = button(&drawn, name);
                assert!(
                    screen.intersect(clip).contains_rect(place),
                    "{name} at {place:?} in {size:?}"
                );
            }
        }
    }

    /// While the window and the file disagree nothing starts, so Start says
    /// why, with the way out beside it.
    #[test]
    fn start_says_to_reload_a_configuration_changed_on_disk() {
        let mut app = ready(&egui::Context::default());
        let shown = |app: &mut App| texts(1040.0, |ui| start_bar(app, ui)).join("\n");
        let bar = shown(&mut app);
        assert!(
            bar.contains("beside the film") && !bar.contains("Reload"),
            "{bar}"
        );
        app.config_detached = true;
        // Even while the checks are not in.
        for checks in [Some(Vec::new()), None] {
            app.checks = checks;
            let bar = shown(&mut app);
            assert!(bar.contains(crate::app::DETACHED), "{bar}");
            assert!(bar.contains("Reload"), "{bar}");
            assert!(!bar.contains("beside the film"), "{bar}");
        }
    }

    #[test]
    fn a_time_is_read_as_it_is_written() {
        assert_eq!(time_of_day(3723.0), "1:02:03");
        assert_eq!(time_of_day(3723.025), "1:02:03.025");
        assert_eq!(parse_clock("1:02:03.025"), Some(3723.025));
        for text in ["1:02:03", "62:03", "3723"] {
            assert_eq!(parse_clock(text), Some(3723.0), "{text}");
        }
        assert_eq!(parse_clock("1:2:3:4"), None);
        assert_eq!(parse_clock("-5"), None);
    }
}
