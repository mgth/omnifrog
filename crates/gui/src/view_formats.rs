//! The settings of the formats a run writes, a block for each that is on.
//!
//! Except for IAMF's codecs and Dee's elements, which the configuration has
//! keys for, a control here *is* an option of the encoder: it reads the flag
//! in the format's free options (`joc_opts`, `dts_opts`, …) and writes it
//! back there. The field at the end of each block shows the same options, so
//! what has no control can be typed, and neither ever hides the other.

use crate::view_film::IamfModes;
use egui::{Color32, Ui};
use omnifrog_core::config::{
    Config, DEE_ELEMENTS, Encoder, IAMF_BITS, IamfCodec, has_switch, names_codec, option_value,
    set_option, set_switch,
};
use omnifrog_core::encode::{dts_is_x, split};
use std::ops::RangeInclusive;

/// What a menu offers: a value of the option and what it is called; `None`
/// leaves the option out.
type Choices<'a> = &'a [(Option<&'a str>, &'a str)];

const JOC_RATES: Choices = &[
    (None, "448 kbit/s (the encoder's own)"),
    (Some("384"), "384 kbit/s"),
    (Some("448"), "448 kbit/s"),
    (Some("576"), "576 kbit/s"),
    (Some("640"), "640 kbit/s"),
    (Some("768"), "768 kbit/s"),
    (Some("896"), "896 kbit/s"),
    (Some("1024"), "1024 kbit/s"),
];

const GPU: Choices = &[
    (None, "CPU"),
    (Some("hip"), "GPU, AMD (hip)"),
    (Some("cuda"), "GPU, NVIDIA (cuda)"),
];

const GPU_ABOUT: &str =
    "what the encoder computes on; the GPU needs a harlettizer built for it (--gpu)";

/// The settings of every format that is on.
pub fn ui(ui: &mut Ui, config: &mut Config) {
    let encoders = config.encoders.clone();
    let mut iamf = false;
    for encoder in encoders.iter() {
        // One block for IAMF, whichever of its modes are on.
        if encoder.is_iamf() && std::mem::replace(&mut iamf, true) {
            continue;
        }
        // An identity for each block: two of them have a menu of one flag.
        ui.push_id(name(encoder), |ui| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.strong(name(encoder));
                match encoder {
                    Encoder::Hz => truehd(ui, &mut config.hz_opts),
                    Encoder::Dee => dee(ui, &mut config.dee_elements),
                    Encoder::Joc => joc(ui, &mut config.joc_opts),
                    Encoder::Dtsx => dts(ui, &mut config.dts_opts),
                    Encoder::Iamf | Encoder::IamfBed => iamf_block(ui, config),
                };
            });
        });
    }
}

fn name(encoder: Encoder) -> &'static str {
    match encoder {
        Encoder::Hz => "TrueHD · harlettizer",
        Encoder::Dee => "TrueHD · Dee",
        Encoder::Joc => "E-AC-3 JOC",
        Encoder::Dtsx => "DTS",
        Encoder::Iamf | Encoder::IamfBed => "IAMF",
    }
}

fn truehd(ui: &mut Ui, options: &mut String) {
    ui.horizontal_wrapped(|ui| {
        switch(
            ui,
            options,
            "--presentations",
            "2.0, 5.1 and 7.1 folds",
            "a decoder that stops before the objects plays a real fold of them",
        );
        ui.label("Search");
        let before = match (
            has_switch(options, "--fast"),
            has_switch(options, "--thorough"),
        ) {
            (true, false) => "--fast",
            (false, true) => "--thorough",
            _ => "",
        };
        let mut effort = before;
        let mut picked = false;
        let label = |effort: &str| match effort {
            "--fast" => "fast",
            "--thorough" => "thorough",
            _ => "normal",
        };
        egui::ComboBox::from_id_salt("hz-effort")
            .selected_text(label(effort))
            .show_ui(ui, |ui| {
                for choice in ["--fast", "", "--thorough"] {
                    picked |= ui
                        .selectable_value(&mut effort, choice, label(choice))
                        .clicked();
                }
            })
            .response
            .on_hover_text(
                "lossless all the same: a thorough search makes a smaller file and takes longer",
            );
        // Normal is shown for both flags at once too, and takes both out.
        if picked {
            for flag in ["--fast", "--thorough"] {
                set_switch(options, flag, effort == flag);
            }
        }
        menu(
            ui,
            options,
            "Dynamic range",
            "--drc",
            &[(None, "measured"), (Some("off"), "not stated")],
            "what a decoder set to a night mode goes by; the sound that is coded is the same",
        );
        menu(ui, options, "On", "--gpu", GPU, GPU_ABOUT);
    });
    free(
        ui,
        options,
        "harlettizer encode",
        "the overlay's guards (--overlay-cost 0, …), --curves, --fold-depth",
    )
}

fn dee(ui: &mut Ui, elements: &mut Option<u32>) {
    let label = |elements: Option<u32>| match elements {
        None => "as many as the original".to_string(),
        Some(n) => n.to_string(),
    };
    ui.horizontal(|ui| {
        ui.label("Elements");
        egui::ComboBox::from_id_salt("dee-elements")
            .selected_text(label(*elements))
            .show_ui(ui, |ui| {
                for choice in std::iter::once(None).chain(DEE_ELEMENTS.map(Some)) {
                    ui.selectable_value(elements, choice, label(choice));
                }
            })
            .response
            .on_hover_text(
                "how many the whole scene is re-clustered into; more keep its objects further \
                 apart, in a larger file",
            );
    });
}

fn joc(ui: &mut Ui, options: &mut String) {
    ui.horizontal_wrapped(|ui| {
        menu(
            ui,
            options,
            "Bitrate",
            "--bitrate",
            JOC_RATES,
            "of the whole track, the 5.1 core and the objects; streaming services use 768 at \
             most. Any other rate up to 1024 goes in the options. Other than 768, the file is \
             named for it, …-joc-640.mka",
        );
        level(
            ui,
            options,
            "state a dialogue level",
            "by which a decoder sets how loud it plays; not stated, it is −31, which turns \
             nothing down",
        );
        menu(ui, options, "On", "--gpu", GPU, GPU_ABOUT);
    });
    free(
        ui,
        options,
        "harlettizer ac3 --eac3 --joc",
        "--no-coupling, --curves",
    )
}

fn dts(ui: &mut Ui, options: &mut String) {
    ui.horizontal_wrapped(|ui| {
        let speakers = menu(
            ui,
            options,
            "Speakers",
            "--layout",
            &[
                (None, "7.1.4, DTS:X"),
                (Some("7.1"), "7.1, DTS-HD MA"),
                (Some("5.1"), "5.1, DTS-HD MA"),
            ],
            "what the scene is rendered to; without the heights it is DTS-HD Master Audio and \
             no DTS:X",
        );
        let x = dts_is_x(options);
        if speakers && x {
            // The heights need all 24 bits; 16 would be refused.
            set_option(options, "--bits", None);
        }
        ui.add_enabled_ui(!x, |ui| {
            menu(
                ui,
                options,
                "Depth",
                "--bits",
                &[(None, "24 bits"), (Some("16"), "16 bits")],
                "of the lossless layer; 7.1.4 is 24 bits",
            );
        });
        menu(ui, options, "On", "--gpu", GPU, GPU_ABOUT);
    });
    free(ui, options, "harlettizer dts", "--adpcm, --core-residual")
}

fn iamf_block(ui: &mut Ui, config: &mut Config) {
    ui.horizontal_wrapped(|ui| {
        let before = IamfModes::of(&config.encoders);
        let mut modes = before;
        ui.label("Voices");
        ui.radio_value(&mut modes, IamfModes::Objects, "panned onto the objects")
            .on_hover_text(
                "the same objects as the TrueHD overlay, the voices projected onto them the same \
                 way, under the same guards",
            );
        ui.radio_value(&mut modes, IamfModes::Bed, "on the bed")
            .on_hover_text(
                "the voices put on the fixed bed, the original's other objects left independent; \
                 written beside the other, as …-iamf-bed.mka",
            );
        ui.radio_value(&mut modes, IamfModes::Both, "both")
            .on_hover_text("a track of each, from the same run");
        if modes != before {
            modes.choose(&mut config.encoders);
        }
    });
    // Options that say what to code with say it for the one track there is.
    let free_codec = names_codec(&config.iamf_opts);
    ui.add_enabled_ui(!free_codec, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Codec");
            codec_switch(
                ui,
                config,
                IamfCodec::Flac,
                "lossless, about half the size of the samples",
            );
            ui.add_enabled_ui(config.iamf_codecs.contains(IamfCodec::Flac), |ui| {
                egui::ComboBox::from_id_salt("flac-bits")
                    .selected_text(bits_label(config.iamf_bits))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut config.iamf_bits, None, bits_label(None))
                            .on_hover_text(
                                "measured on the original: 16 for a master at 16 bits or fewer, \
                                 24 otherwise; FLAC drops the bits no sample sets",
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
            codec_switch(
                ui,
                config,
                IamfCodec::Opus,
                "lossy, what a browser or a streaming service is sent; the file is named for its \
                 bitrate, …-iamf-opus64.mka",
            );
            let bitrate = config.iamf_bitrate;
            ui.add_enabled(
                config.iamf_codecs.contains(IamfCodec::Opus),
                egui::DragValue::new(&mut config.iamf_bitrate)
                    .range(holding(6..=256, bitrate))
                    .speed(1.0)
                    .suffix(" kbit/s a channel"),
            )
            .on_hover_text(
                "a coupled pair is coded at twice it and the LFE at a quarter: 64 puts a \
                     7.1.4 bed at about 720 kbit/s; YouTube's IAMF runs at about 46",
            )
            .on_disabled_hover_text("Opus only: FLAC is lossless");
        });
    });
    if free_codec {
        ui.weak(
            "the options below say what to code with (--codec, --bitrate or --bits): one track, \
             whatever is chosen above",
        );
    } else if config.iamf_codecs.only().is_none() {
        ui.weak("a track in each codec");
    }
    ui.horizontal_wrapped(|ui| {
        menu(
            ui,
            &mut config.iamf_opts,
            "Headphones",
            "--headphones",
            &[
                (None, "stereo fold"),
                (Some("binaural"), "binaural rendering"),
            ],
            "what a decoder playing to headphones does with the bed",
        );
    });
    free(
        ui,
        &mut config.iamf_opts,
        "harlettizer iamf",
        "the overlay's guards as for TrueHD (--overlay-cost 0, …), --positions, --frame-size; a \
         --codec, --bitrate or --bits here replaces the choice above",
    )
}

/// The switch of an IAMF codec: on, a track is written in it. The only one
/// on cannot be switched off.
fn codec_switch(ui: &mut Ui, config: &mut Config, codec: IamfCodec, about: &str) {
    let codecs = &mut config.iamf_codecs;
    let mut on = codecs.contains(codec);
    let switch = ui
        .add_enabled(
            codecs.only() != Some(codec),
            egui::Checkbox::new(&mut on, codec.label()),
        )
        .on_hover_text(about)
        .on_disabled_hover_text(format!("{about} — the only codec chosen"));
    if switch.changed() {
        codecs.set(codec, on);
    }
}

/// What the FLAC depth menu says for a choice.
fn bits_label(bits: Option<u32>) -> String {
    match bits {
        None => "the source's depth".to_string(),
        Some(bits) => format!("{bits} bits"),
    }
}

/// A menu of an option's values; whether one was chosen, be it the one
/// shown: the default takes out a flag left without its value too. A value
/// typed by hand that is not among them is shown as it is.
fn menu(
    ui: &mut Ui,
    options: &mut String,
    label: &str,
    flag: &str,
    choices: Choices,
    about: &str,
) -> bool {
    let before = option_value(options, flag);
    let mut chosen = before.clone();
    let mut picked = false;
    let shown = choices
        .iter()
        .find(|(value, _)| *value == before.as_deref())
        .map(|(_, name)| name.to_string())
        .or(before.clone())
        .unwrap_or_default();
    ui.label(label);
    egui::ComboBox::from_id_salt(flag)
        .selected_text(shown)
        .show_ui(ui, |ui| {
            for (value, name) in choices {
                picked |= ui
                    .selectable_value(&mut chosen, value.map(str::to_string), *name)
                    .clicked();
            }
        })
        .response
        .on_hover_text(about);
    if picked {
        set_option(options, flag, chosen.as_deref());
    }
    picked
}

/// The switch of a flag that takes no value.
fn switch(ui: &mut Ui, options: &mut String, flag: &str, label: &str, about: &str) {
    let mut on = has_switch(options, flag);
    if ui.checkbox(&mut on, label).on_hover_text(about).changed() {
        set_switch(options, flag, on);
    }
}

/// The range of a control, stretched to the value it shows: one that came
/// from the file, or is half typed in the options, is not the control's to
/// correct. egui brings a value into the range when it is drawn, and again
/// when its field is left.
fn holding<T: PartialOrd + Copy>(range: RangeInclusive<T>, value: T) -> RangeInclusive<T> {
    let (mut low, mut high) = range.into_inner();
    if value < low {
        low = value;
    }
    if value > high {
        high = value;
    }
    low..=high
}

/// `--dialnorm`, left out until it is switched on.
fn level(ui: &mut Ui, options: &mut String, label: &str, about: &str) {
    const FLAG: &str = "--dialnorm";
    /// Where a dialogue level stated by hand starts from: a film's.
    const USUAL: &str = "-27";
    let stated = option_value(options, FLAG);
    let mut on = stated.is_some();
    if ui.checkbox(&mut on, label).on_hover_text(about).changed() {
        set_option(options, FLAG, on.then_some(USUAL));
    }
    let stated = option_value(options, FLAG).and_then(|v| v.parse::<f64>().ok());
    if let Some(mut value) = stated.filter(|value| value.is_finite()) {
        let range = holding(-31.0..=-1.0, value);
        let drag = ui.add(
            egui::DragValue::new(&mut value)
                .range(range)
                .speed(0.2)
                .max_decimals(0)
                // As it is typed: rounded here, it would be when left.
                .custom_formatter(|value, _| value.to_string())
                .suffix(" dB"),
        );
        if drag.changed() {
            set_option(options, FLAG, Some(&format!("{value:.0}")));
        }
    }
}

/// The options as they are handed over, to read and to complete.
fn free(ui: &mut Ui, options: &mut String, command: &str, more: &str) {
    ui.horizontal(|ui| {
        ui.label("Options");
        ui.add(
            egui::TextEdit::singleline(options)
                .id_salt(command)
                .hint_text("the encoder's defaults")
                .desired_width(360.0),
        )
        .on_hover_text(format!(
            "passed to `{command}` as they are; the controls above write theirs here. Also: \
                 {more}"
        ))
    });
    if let Err(why) = split(options) {
        ui.colored_label(Color32::from_rgb(230, 90, 80), why.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every block drawn at once, several frames: no two controls share an
    /// identity (egui paints a warning over those that do), and drawing
    /// alone changes nothing.
    #[test]
    fn every_block_is_drawn_and_changes_nothing_by_itself() {
        let mut config = Config {
            encoders: "hz,dee,joc,dtsx,iamf,iamf-bed".parse().unwrap(),
            iamf_codecs: "flac,opus".parse().unwrap(),
            joc_opts: "--bitrate 700 --dialnorm -24".into(),
            dts_opts: "--layout 7.1 --bits 16".into(),
            ..Config::default()
        };
        let before = config.clone();
        let ctx = egui::Context::default();
        let mut texts = Vec::new();
        for _ in 0..3 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1000.0, 2000.0),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |root| ui(root, &mut config));
            output.textures_delta.clear();
            texts = output
                .shapes
                .iter()
                .filter_map(|shape| match &shape.shape {
                    egui::Shape::Text(text) => Some(text.galley.text().to_string()),
                    _ => None,
                })
                .collect();
        }
        assert_eq!(config, before);
        let shown = |what: &str| texts.iter().filter(|text| *text == what).count();
        // One block for the two modes of IAMF; a rate typed by hand is shown.
        assert_eq!(shown("IAMF"), 1);
        assert_eq!(shown("700"), 1);
        assert_eq!(shown("a track in each codec"), 1);
        assert!(
            !texts.iter().any(|text| text.contains("ID clash")
                || text.contains("use of widget ID")
                || text.contains("use of ID")),
            "{texts:?}"
        );
    }

    /// The options `before` once `name` is clicked in the menu that shows
    /// `shown`, of the controls `draw` draws.
    fn choose(draw: fn(&mut Ui, &mut String), before: &str, shown: &str, name: &str) -> String {
        use egui::{Event, Modifiers, PointerButton, Pos2};
        let ctx = egui::Context::default();
        let mut options = before.to_string();
        // Where each text was last painted; the menu opens after its button.
        let mut at = |events: Vec<Event>, text: &str| -> Option<Pos2> {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |root| draw(root, &mut options));
            output.textures_delta.clear();
            let painted = output.shapes.iter().rev();
            painted
                .filter(|shape| match &shape.shape {
                    egui::Shape::Text(shown) => shown.galley.text() == text,
                    _ => false,
                })
                .map(|shape| shape.shape.visual_bounding_rect().center())
                .next()
        };
        let press = |pos, pressed| {
            vec![Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]
        };
        at(Vec::new(), shown);
        for text in [shown, name] {
            let pos = at(Vec::new(), text).expect(text);
            at(vec![Event::PointerMoved(pos)], text);
            at(press(pos, true), text);
            at(press(pos, false), text);
            at(Vec::new(), text);
        }
        options
    }

    /// A choice made in a menu holds though it is the one already shown: the
    /// options may say more than the menu can.
    #[test]
    fn the_choice_already_shown_clears_what_goes_against_it() {
        let search = |before, shown, name| choose(truehd, before, shown, name);
        let both = "--fast --curves --thorough";
        assert_eq!(search(both, "normal", "normal"), "--curves");
        assert_eq!(search(both, "normal", "fast"), "--fast --curves");
        assert_eq!(search("--fast --curves", "fast", "fast"), "--fast --curves");
        let speakers = |before, shown, name| choose(dts, before, shown, name);
        let x = "7.1.4, DTS:X";
        assert_eq!(speakers("--bits 16 --adpcm", x, x), "--adpcm");
        assert_eq!(
            speakers("--layout 7.1 --bits 16", "7.1, DTS-HD MA", "5.1, DTS-HD MA"),
            "--layout 5.1 --bits 16"
        );
        assert_eq!(speakers("--layout 5.1 --bits 16", "5.1, DTS-HD MA", x), "");
    }

    /// The default chosen in a menu takes the flag out, one left without its
    /// value too, and nothing after it.
    #[test]
    fn a_default_chosen_takes_out_a_flag_without_its_value() {
        let click = |before: &str, name: &str| {
            let shown = match option_value(before, "--bitrate") {
                Some(rate) => format!("{rate} kbit/s"),
                None => "448 kbit/s (the encoder's own)".to_string(),
            };
            choose(joc, before, &shown, name)
        };
        let default = "448 kbit/s (the encoder's own)";
        assert_eq!(click("--bitrate --curves", default), "--curves");
        assert_eq!(click("--bitrate 640 --curves", default), "--curves");
        assert_eq!(click("--curves --bitrate", default), "--curves");
        assert_eq!(click("--curves", default), "--curves");
        assert_eq!(
            click("--bitrate --curves", "640 kbit/s"),
            "--bitrate 640 --curves"
        );
    }

    /// A value no control would give, from the file or half typed in the
    /// options, is left as it is by a control that shows it, drawn or gone
    /// through with Tab; what is typed in the control is in its range.
    #[test]
    fn a_value_out_of_a_control_s_range_is_left_until_the_control_is_used() {
        use egui::{Event, Key, Modifiers};
        for (options, bitrate, codecs) in [
            ("--dialnorm -0", 320, "flac"),
            ("--dialnorm -40", 320, "flac,opus"),
            ("--dialnorm -27.5", 1, "opus"),
            ("--dialnorm NaN", 64, "flac"),
        ] {
            let mut config = Config {
                encoders: "joc,iamf".parse().unwrap(),
                iamf_codecs: codecs.parse().unwrap(),
                iamf_bitrate: bitrate,
                joc_opts: options.into(),
                ..Config::default()
            };
            let before = config.clone();
            let ctx = egui::Context::default();
            let frame = |config: &mut Config, events| {
                let input = egui::RawInput {
                    events,
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |root| ui(root, config));
                output.textures_delta.clear();
            };
            let press = |key| {
                vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }]
            };
            frame(&mut config, Vec::new());
            assert_eq!(config, before);
            for _ in 0..30 {
                frame(&mut config, press(Key::Tab));
                frame(&mut config, Vec::new());
                assert_eq!(config, before);
            }
            // Typed in each field in turn: the bitrate's is brought in range.
            let mut brought = false;
            for _ in 0..30 {
                frame(&mut config, press(Key::Tab));
                frame(&mut config, Vec::new());
                let field = ctx.memory(|m| m.focused()).unwrap();
                if ctx.text_edit_focused() {
                    frame(&mut config, vec![Event::Text("9".into())]);
                    frame(&mut config, vec![Event::Text("99".into())]);
                    brought |= config.iamf_bitrate == 256;
                    frame(&mut config, press(Key::Enter));
                }
                // Back to it, for the next Tab to go on from there.
                config = before.clone();
                frame(&mut config, Vec::new());
                ctx.memory_mut(|m| m.request_focus(field));
                frame(&mut config, Vec::new());
            }
            assert_eq!(brought, codecs.contains("opus"), "{codecs}");
        }
    }

    /// What is typed in any field of the blocks is written once the field
    /// is left, not at each character, and not if Escape takes it back.
    #[test]
    fn a_setting_typed_is_written_when_its_field_is_left() {
        use egui::{Event, Key, Modifiers};
        let ctx = egui::Context::default();
        let mut config = Config {
            encoders: "hz,joc,dtsx,iamf".parse().unwrap(),
            iamf_codecs: "flac,opus".parse().unwrap(),
            // Still a level with what is typed after it.
            joc_opts: "--dialnorm -2".into(),
            ..Config::default()
        };
        let mut edit = None;
        let mut frame = |config: &mut Config, events| {
            let mut saved = false;
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |root| {
                let drawn = config.clone();
                ui(root, config);
                saved |= crate::edit::settle(root, &mut edit, drawn, config);
            });
            output.textures_delta.clear();
            saved
        };
        let press = |key| {
            vec![Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }]
        };
        let typed = || vec![Event::Text("5".into())];
        frame(&mut config, Vec::new());
        let mut fields = Vec::new();
        loop {
            assert!(!frame(&mut config, press(Key::Tab)));
            // Its text is ready to be typed over a frame later.
            assert!(!frame(&mut config, Vec::new()));
            let field = ctx.memory(|m| m.focused()).unwrap();
            if fields.contains(&field) {
                break;
            }
            if !ctx.text_edit_focused() {
                continue;
            }
            fields.push(field);
            let before = config.clone();
            assert!(!frame(&mut config, typed()));
            assert_ne!(config, before);
            assert!(!frame(&mut config, press(Key::Escape)));
            assert!(!frame(&mut config, Vec::new()));
            assert_eq!(config, before);
            ctx.memory_mut(|m| m.request_focus(field));
            assert!(!frame(&mut config, Vec::new()));
            assert!(!frame(&mut config, Vec::new()));
            assert!(!frame(&mut config, typed()));
            assert_ne!(config, before);
            let entered = config.clone();
            assert!(frame(&mut config, press(Key::Enter)));
            assert!(!frame(&mut config, Vec::new()));
            assert_eq!(config, entered);
            // Back to it, for the next Tab to go on from there.
            config = before;
            frame(&mut config, Vec::new());
            ctx.memory_mut(|m| m.request_focus(field));
            frame(&mut config, Vec::new());
        }
        // Four fields of options, a bitrate and a dialogue level.
        assert_eq!(fields.len(), 6);
    }
}
