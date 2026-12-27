//! The film tab: the file, its two tracks, the run's options, Start.

use crate::app::{App, Tab};
use crate::run::clock;
use egui::{Color32, RichText, Ui};
use omnifrog_core::config::{Encoder, Encoders, IAMF_BITS, IamfCodec};
use omnifrog_core::encode::dts_is_x;
use std::time::Duration;

pub fn ui(app: &mut App, ui: &mut Ui) {
    ui.add_space(6.0);
    app.config_banner(ui);
    if let Some(checks) = &app.checks
        && !app.ready()
    {
        let missing = checks
            .iter()
            .filter(|c| c.status == omnifrog_core::doctor::Status::Missing)
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let (what, then) = if app.can_start() {
            (
                "⚠ An encoder is not ready:",
                " Only a run that has a stream to make with it is refused.",
            )
        } else {
            ("⚠ Not ready to run:", "")
        };
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::from_rgb(220, 170, 60), what);
                ui.label(format!("missing {missing}.{then}"));
                if ui.button("Open Setup").clicked() {
                    app.tab = Tab::Setup;
                }
            });
        });
        ui.add_space(6.0);
    }

    ui.horizontal(|ui| {
        let busy = app.busy();
        if ui
            .add_enabled(!busy, egui::Button::new("Choose films…"))
            .clicked()
            && let Some(paths) = rfd::FileDialog::new()
                .add_filter("Films", &["mkv", "mka", "m2ts", "mp4", "mk3d"])
                .add_filter("All files", &["*"])
                .pick_files()
        {
            app.open_many(paths);
        }
        match &app.source {
            Some(path) => {
                ui.label(RichText::new(path.display().to_string()).strong());
            }
            None => {
                ui.weak("or drop files on the window");
            }
        }
    });
    ui.add_space(6.0);

    if !app.more.is_empty() {
        ui.collapsing(format!("{} films in order", app.more.len() + 1), |ui| {
            for path in &app.more {
                ui.label(path.display().to_string());
            }
        });
        ui.label("The tracks below apply to the first film. Each later film uses automatic track selection. Other settings apply to all films.");
    }
    if app.probing {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label("Reading the tracks…");
        });
        return;
    }
    let Some(media) = &app.media else {
        return;
    };
    let media = match media {
        Ok(media) => media.clone(),
        Err(error) => {
            ui.colored_label(Color32::from_rgb(230, 90, 80), error);
            return;
        }
    };

    ui.weak(format!(
        "{}{} audio tracks · {} subtitles · {}",
        media
            .title
            .as_deref()
            .map(|t| format!("{t} · "))
            .unwrap_or_default(),
        media.audio.len(),
        media.subtitles,
        if media.duration > 0.0 {
            clock(Duration::from_secs_f64(media.duration))
        } else {
            "duration unknown".into()
        }
    ));
    ui.add_space(4.0);

    ui.heading("Tracks");
    ui.label(
        "The original is the spatial track whose dialogue is replaced; the dub is the channel \
         track the new dialogue is taken from.",
    );
    ui.add_space(4.0);
    egui::Grid::new("tracks")
        .striped(true)
        .num_columns(4)
        .spacing([14.0, 6.0])
        .show(ui, |ui| {
            ui.strong("Original");
            ui.strong("Dub");
            ui.strong("#");
            ui.strong("Track");
            ui.end_row();
            for track in &media.audio {
                let spatial = track.is_spatial();
                ui.add_enabled_ui(spatial, |ui| {
                    ui.radio_value(&mut app.original, Some(track.index), "")
                        .on_disabled_hover_text("no scene in this track: nothing to re-voice");
                });
                ui.add_enabled_ui(!spatial, |ui| {
                    ui.radio_value(&mut app.dub, Some(track.index), "")
                        .on_disabled_hover_text("a scene: the dub is taken from a channel track");
                });
                ui.label(track.index.to_string());
                ui.vertical(|ui| {
                    let summary = track.summary();
                    let text = RichText::new(summary.trim_end()).monospace();
                    if Some(track.index) == app.original || Some(track.index) == app.dub {
                        ui.label(text.strong());
                    } else {
                        ui.label(text);
                    }
                    if let Some(why) = &track.probe_error {
                        ui.small(
                            RichText::new(format!("the decoder could not read it: {why}"))
                                .color(Color32::from_rgb(220, 170, 60)),
                        );
                    }
                });
                ui.end_row();
            }
        });
    if media.audio.iter().all(|t| !t.is_spatial()) {
        ui.colored_label(
            Color32::from_rgb(230, 90, 80),
            "No spatial track (TrueHD Atmos, E-AC-3 JOC, DTS:X, Auro-3D) in this file.",
        );
    }

    ui.add_space(10.0);
    ui.heading("Output");
    let form = &mut app.form;
    let config = &mut app.config;
    let mut save = false;
    egui::Grid::new("options")
        .num_columns(2)
        .spacing([14.0, 8.0])
        .show(ui, |ui| {
            ui.label("Write");
            ui.horizontal(|ui| {
                // A run with several formats writes a track for each.
                let (mka, mkv) = if config.encoders.len() > 1 {
                    (
                        ".mka — each new track alone",
                        ".mkv — the whole film with them",
                    )
                } else {
                    (
                        ".mka — the new track alone",
                        ".mkv — the whole film with it",
                    )
                };
                ui.radio_value(&mut form.mkv, false, mka);
                ui.add_enabled_ui(!form.trial, |ui| {
                    ui.radio_value(&mut form.mkv, true, mkv)
                        .on_disabled_hover_text("a trial writes an .mka to listen to");
                });
            });
            ui.end_row();

            ui.label("Trial");
            ui.horizontal(|ui| {
                if ui.checkbox(&mut form.trial, "only").changed() && form.trial {
                    form.mkv = false;
                }
                ui.add_enabled(
                    form.trial,
                    egui::DragValue::new(&mut form.seconds)
                        .range(10.0..=36_000.0)
                        .speed(5.0)
                        .suffix(" s"),
                );
                ui.add_enabled_ui(form.trial, |ui| {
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
                            .custom_parser(parse_time),
                    )
                    .on_hover_text(
                        "where in the film the trial starts, as h:mm:ss; it starts at the \
                         original's first keyframe there, a tenth of a second later at most",
                    );
                    if form.start > 0.0 && ui.small_button("beginning").clicked() {
                        form.start = 0.0;
                    }
                });
            });
            ui.end_row();

            ui.label("Format");
            ui.vertical(|ui| {
                // A switch each, not a choice of one: the run writes a track
                // for every format that is on, all from the one separation.
                ui.horizontal_wrapped(|ui| {
                    let encoders = &mut config.encoders;
                    save |= format_switch(
                        ui,
                        encoders,
                        &[Encoder::Hz],
                        "TrueHD · harlettizer",
                        "TrueHD Atmos that keeps the original's elements and pans the new \
                         voices onto them",
                    );
                    save |= format_switch(
                        ui,
                        encoders,
                        &[Encoder::Dee],
                        "TrueHD · Dee",
                        "TrueHD Atmos by Dee, an encoder you supply, which re-clusters the \
                         whole scene",
                    );
                    save |= format_switch(
                        ui,
                        encoders,
                        &[Encoder::Joc],
                        "E-AC-3 JOC",
                        "E-AC-3 with joint object coding, the lossy Atmos a streaming service \
                         carries, by harlettizer: a 5.1 core and the scene beside it as objects, \
                         fifteen at most; its options are the configuration's joc_opts",
                    );
                    let (label, about) = dts_format(&config.dts_opts);
                    save |= format_switch(ui, encoders, &[Encoder::Dtsx], label, about);
                    // One switch for IAMF, which starts as the overlay;
                    // what becomes of the voices is chosen under it.
                    save |= format_switch(
                        ui,
                        encoders,
                        &[Encoder::Iamf, Encoder::IamfBed],
                        "IAMF",
                        "the open format browsers and televisions decode, by harlettizer: the \
                         master's elements as IAMF objects, no TrueHD anywhere",
                    );
                });
                if config.encoders.len() > 1 {
                    ui.weak(
                        "one run, a track for each format: the film is separated once and \
                         encoded as each",
                    );
                }
                if config.encoders.any_iamf() {
                    ui.horizontal(|ui| {
                        let before = IamfModes::of(&config.encoders);
                        let mut modes = before;
                        ui.label("Voices");
                        ui.radio_value(&mut modes, IamfModes::Objects, "panned onto the objects")
                            .on_hover_text(
                                "the same objects as the TrueHD overlay, the voices projected \
                                 onto them the same way, under the same guards",
                            );
                        ui.radio_value(&mut modes, IamfModes::Bed, "on the bed")
                            .on_hover_text(
                                "the voices put on the fixed bed, the original's other objects \
                                 left independent; written beside the other, as …-iamf-bed.mka",
                            );
                        ui.radio_value(&mut modes, IamfModes::Both, "both")
                            .on_hover_text("a track of each, from the same run");
                        if modes != before {
                            modes.choose(&mut config.encoders);
                            save = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        let before = config.iamf_codec;
                        ui.label("Codec");
                        ui.radio_value(&mut config.iamf_codec, IamfCodec::Flac, "FLAC")
                            .on_hover_text("lossless, about half the size of the samples");
                        let bits_before = config.iamf_bits;
                        ui.add_enabled_ui(config.iamf_codec == IamfCodec::Flac, |ui| {
                            egui::ComboBox::from_id_salt("flac-bits")
                                .selected_text(bits_label(config.iamf_bits))
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut config.iamf_bits,
                                        None,
                                        bits_label(None),
                                    )
                                    .on_hover_text(
                                        "measured on the original: 16 for a master at 16 bits or \
                                         fewer, 24 otherwise; FLAC drops the bits no sample sets",
                                    );
                                    for bits in IAMF_BITS {
                                        ui.selectable_value(
                                            &mut config.iamf_bits,
                                            Some(bits),
                                            bits_label(Some(bits)),
                                        );
                                    }
                                })
                                .response
                                .on_disabled_hover_text("FLAC only: Opus has no depth");
                        });
                        save |= config.iamf_bits != bits_before;
                        ui.radio_value(&mut config.iamf_codec, IamfCodec::Opus, "Opus")
                            .on_hover_text(
                                "lossy, what a browser or a streaming service is sent; the \
                                 file is named for its bitrate, …-iamf-opus64.mka",
                            );
                        save |= config.iamf_codec != before;
                        let opus = config.iamf_codec == IamfCodec::Opus;
                        let rate = ui
                            .add_enabled(
                                opus,
                                egui::DragValue::new(&mut config.iamf_bitrate)
                                    .range(6..=256)
                                    .speed(1.0)
                                    .suffix(" kbit/s a channel"),
                            )
                            .on_hover_text(
                                "a coupled pair is coded at twice it and the LFE at a quarter: \
                                 64 puts a 7.1.4 bed at about 720 kbit/s; YouTube's IAMF runs \
                                 at about 46",
                            )
                            .on_disabled_hover_text("Opus only: FLAC is lossless");
                        save |= rate.drag_stopped() || rate.lost_focus();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Options");
                        let edit = ui
                            .add(
                                egui::TextEdit::singleline(&mut config.iamf_opts)
                                    .hint_text("harlettizer's defaults")
                                    .desired_width(320.0),
                            )
                            .on_hover_text(
                                "passed to `harlettizer iamf` as they are, after the codec: \
                                 --bits 16|24 for FLAC; for the overlay, its guards as for \
                                 TrueHD (--overlay-cost 0, …). A --codec or --bitrate here \
                                 replaces the choice above",
                            );
                        save |= edit.lost_focus();
                    });
                }
            });
            ui.end_row();

            ui.label("Voices");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut form.gain_db)
                        .range(-12.0..=12.0)
                        .speed(0.1)
                        .fixed_decimals(1)
                        .suffix(" dB"),
                )
                .on_hover_text("on top of the levelling against the original's dialogue");
                ui.checkbox(&mut form.cancel_duplicates, "cancel the duplicates")
                    .on_hover_text(
                        "move the dub's voices onto the original's clock and take out the music \
                         and effects they still carry",
                    );
            });
            ui.end_row();

            ui.label("Into");
            ui.horizontal(|ui| {
                match &form.out_dir {
                    Some(dir) => {
                        ui.label(dir.display().to_string());
                        if ui.small_button("beside the film").clicked() {
                            form.out_dir = None;
                        }
                    }
                    None => {
                        ui.label("beside the film");
                    }
                }
                if ui.small_button("Choose…").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    form.out_dir = Some(dir);
                }
            });
            ui.end_row();

            ui.label("");
            ui.checkbox(
                &mut form.restart,
                "start over, whatever an earlier run left",
            )
            .on_hover_text(
                "otherwise a run picks up at the first step not done with these settings",
            );
            ui.end_row();
        });

    if save {
        app.save_config();
    }

    ui.add_space(12.0);
    let why_not = if app.busy() {
        Some("a task is running")
    } else if !app.can_start() {
        Some("the setup is not complete")
    } else if app.original.is_none() || app.dub.is_none() {
        Some("choose the original and the dub")
    } else {
        None
    };
    let start = ui.add_enabled(
        why_not.is_none(),
        egui::Button::new(RichText::new("▶  Start").size(16.0)).min_size(egui::vec2(140.0, 32.0)),
    );
    if let Some(why) = why_not {
        start.on_disabled_hover_text(why);
    } else if start.clicked() {
        app.dub();
    }
}

/// Which of IAMF's two modes a run writes, as the Film tab's choice shows
/// them: one, the other, or a track of each — which a configuration may
/// name too, and the choice must not hide.
#[derive(Clone, Copy, PartialEq, Debug)]
enum IamfModes {
    Objects,
    Bed,
    Both,
}

impl IamfModes {
    /// What `encoders` names; the overlay when it names no IAMF, which is
    /// what its switch turns on.
    fn of(encoders: &Encoders) -> Self {
        match (
            encoders.contains(Encoder::Iamf),
            encoders.contains(Encoder::IamfBed),
        ) {
            (true, true) => Self::Both,
            (false, true) => Self::Bed,
            _ => Self::Objects,
        }
    }

    /// Make `encoders` name these modes, each staying where it stood among
    /// the others: one takes the other's place, a second goes in beside
    /// the first, and the one given up goes out.
    fn choose(self, encoders: &mut Encoders) {
        match self {
            Self::Both => {
                encoders.set(Encoder::Iamf, true);
                encoders.set(Encoder::IamfBed, true);
            }
            Self::Objects | Self::Bed => {
                let (kept, dropped) = if self == Self::Objects {
                    (Encoder::Iamf, Encoder::IamfBed)
                } else {
                    (Encoder::IamfBed, Encoder::Iamf)
                };
                if !encoders.replace(dropped, kept) {
                    encoders.set(dropped, false);
                }
            }
        }
    }
}

/// A format's switch: on, the run writes a track of it. `modes` are the
/// encoders that write it — the first is the one switched on, all of them
/// go when it is switched off. The only format on cannot be switched off,
/// since a run writes at least one track; whether the choice changed.
fn format_switch(
    ui: &mut Ui,
    encoders: &mut Encoders,
    modes: &[Encoder],
    label: &str,
    about: &str,
) -> bool {
    let mut on = modes.iter().any(|mode| encoders.contains(*mode));
    let only = on && encoders.iter().all(|encoder| modes.contains(&encoder));
    let switch = ui
        .add_enabled(!only, egui::Checkbox::new(&mut on, label))
        .on_hover_text(about)
        .on_disabled_hover_text(format!(
            "{about} — the only format chosen, and a run writes at least one track"
        ));
    if !switch.changed() {
        return false;
    }
    if on {
        return encoders.set(modes[0], true);
    }
    // Every one of them, not up to the first that was on.
    let mut changed = false;
    for mode in modes {
        changed |= encoders.set(*mode, false);
    }
    changed
}

/// The label of the DTS switch and what it says of it, for the
/// configuration's `dts_opts`: nothing else in the window shows them, and a
/// layout named there leaves the DTS:X extension out.
fn dts_format(dts_opts: &str) -> (&'static str, &'static str) {
    if dts_is_x(dts_opts) {
        (
            "DTS:X",
            "DTS-HD Master Audio with the DTS:X extension, by harlettizer: the scene \
             rendered to a fixed 7.1.4, lossless, beside a 5.1 core — channels, not \
             objects, and not yet heard through a receiver's own decoder",
        )
    } else {
        (
            "DTS-HD MA",
            "DTS-HD Master Audio without the DTS:X extension, by harlettizer: the \
             configuration's dts_opts name a layout that has none, and the scene is rendered \
             to its channels, lossless; without --layout there it is DTS:X, 7.1.4",
        )
    }
}

/// What the FLAC depth menu says for a choice.
fn bits_label(bits: Option<u32>) -> String {
    match bits {
        None => "the source's depth".to_string(),
        Some(bits) => format!("{bits} bits"),
    }
}

/// Seconds into the film as `h:mm:ss`.
fn time_of_day(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// `h:mm:ss`, `mm:ss` or seconds.
fn parse_time(text: &str) -> Option<f64> {
    let parts: Vec<&str> = text.trim().split(':').collect();
    if parts.len() > 3 {
        return None;
    }
    let mut seconds = 0.0;
    for part in parts {
        let value: f64 = part.trim().parse().ok()?;
        if value < 0.0 {
            return None;
        }
        seconds = seconds * 60.0 + value;
    }
    Some(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput};

    /// Click the switch of the format `modes` write, drawn alone, and say
    /// whether the click changed the choice.
    fn click(encoders: &mut Encoders, modes: &[Encoder]) -> bool {
        let ctx = egui::Context::default();
        let mut at = Pos2::ZERO;
        let mut changed = false;
        let button = |at, pressed| Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        // Laid out, pointed at, pressed, released, and once more for a
        // click that is told a frame late.
        for step in 0..5 {
            let events = match step {
                1 => vec![Event::PointerMoved(at)],
                2 => vec![button(at, true)],
                3 => vec![button(at, false)],
                _ => Vec::new(),
            };
            let input = RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                // Inside the box of the switch, at its left end.
                at = ui.cursor().min + egui::vec2(8.0, 8.0);
                changed |= format_switch(ui, encoders, modes, "IAMF", "about");
            });
            // No renderer takes the font atlas here.
            output.textures_delta.clear();
        }
        changed
    }

    #[test]
    fn a_format_is_switched_on_beside_the_one_already_chosen() {
        let iamf = [Encoder::Iamf, Encoder::IamfBed];
        let mut encoders = Encoders::one(Encoder::Hz);
        assert!(click(&mut encoders, &iamf));
        // IAMF starts as the overlay, after the TrueHD track.
        assert_eq!(encoders.as_slice(), [Encoder::Hz, Encoder::Iamf]);
        // Off again, whichever of its modes were on.
        let mut encoders: Encoders = "hz,iamf,iamf-bed".parse().unwrap();
        assert!(click(&mut encoders, &iamf));
        assert_eq!(encoders, Encoders::one(Encoder::Hz));
    }

    #[test]
    fn the_choice_of_iamf_modes_shows_and_keeps_what_the_configuration_names() {
        let chosen = |from: &str, modes: IamfModes| {
            let mut encoders: Encoders = from.parse().unwrap();
            modes.choose(&mut encoders);
            assert_eq!(IamfModes::of(&encoders), modes, "{from}");
            encoders.codes()
        };
        // Both named by hand are shown as both, not as the first of them.
        let both: Encoders = "iamf,iamf-bed".parse().unwrap();
        assert_eq!(IamfModes::of(&both), IamfModes::Both);
        assert_eq!(chosen("hz,iamf", IamfModes::Both), "hz+iamf+iamf-bed");
        assert_eq!(chosen("hz,iamf,iamf-bed", IamfModes::Bed), "hz+iamf-bed");
        assert_eq!(chosen("iamf,iamf-bed", IamfModes::Objects), "iamf");
        // One mode for the other keeps its place: IAMF first stays first,
        // and with it the film's default track.
        assert_eq!(chosen("iamf,hz", IamfModes::Bed), "iamf-bed+hz");
        assert_eq!(chosen("iamf-bed", IamfModes::Objects), "iamf");
    }

    #[test]
    fn the_dts_switch_promises_the_extension_only_when_the_options_leave_it() {
        for x in ["", "--layout 7.1.4", "--bits 16"] {
            let (label, about) = dts_format(x);
            assert_eq!(label, "DTS:X", "{x}");
            assert!(about.contains("7.1.4"), "{about}");
        }
        for plain in ["--layout 7.1", "--layout=5.1"] {
            let (label, about) = dts_format(plain);
            assert_eq!(label, "DTS-HD MA", "{plain}");
            assert!(about.contains("without the DTS:X extension"), "{about}");
            assert!(about.contains("dts_opts"), "{about}");
        }
    }

    #[test]
    fn the_only_format_chosen_cannot_be_switched_off() {
        let mut encoders = Encoders::one(Encoder::Hz);
        assert!(!click(&mut encoders, &[Encoder::Hz]));
        assert_eq!(encoders, Encoders::one(Encoder::Hz));
        // Both modes of the one format are still one format.
        let mut encoders: Encoders = "iamf,iamf-bed".parse().unwrap();
        assert!(!click(&mut encoders, &[Encoder::Iamf, Encoder::IamfBed]));
        assert_eq!(encoders.len(), 2);
        // With another beside it, it can.
        let mut encoders: Encoders = "hz,dee".parse().unwrap();
        assert!(click(&mut encoders, &[Encoder::Hz]));
        assert_eq!(encoders, Encoders::one(Encoder::Dee));
    }
}
