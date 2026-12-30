//! The formats a run writes: a row for each, with its switch, what it is
//! set to, and its settings once unfolded.
//!
//! Except for IAMF's codecs and Dee's elements, which the configuration has
//! keys for, a control here *is* an option of the encoder: it reads the flag
//! in the format's free options (`joc_opts`, `dts_opts`, …) and writes it
//! back there. The field folded at the end of each format's settings shows
//! the same options, so what has no control can be typed, and neither ever
//! hides the other: a folded format says how many options it has that no
//! control shows.

use crate::theme::{self, palette};
use egui::{CursorIcon, Id, Label, RichText, Sense, Ui};
use omnifrog_core::config::{
    Coded, Config, DEE_ELEMENTS, Encoder, Encoders, IAMF_BITS, IamfCodec, Track, has_switch,
    is_flag, names_codec, option_value, set_option, set_switch,
};
use omnifrog_core::doctor::Status;
use omnifrog_core::encode::{dts_is_x, split, supplied};
use omnifrog_core::gpu::{self, Gpus};
use omnifrog_core::judge::{self, Verdict};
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

const DTS_LAYOUTS: Choices = &[
    (None, "7.1.4, DTS:X"),
    (Some("7.1"), "7.1, DTS-HD MA"),
    (Some("5.1"), "5.1, DTS-HD MA"),
];

const DTS_BITS: Choices = &[(None, "24 bits"), (Some("16"), "16 bits")];

const DTS_X: &str = "DTS-HD Master Audio with the DTS:X extension, by harlettizer: the scene \
                     rendered to a fixed 7.1.4, lossless, beside a 5.1 core — channels, not \
                     objects, and not yet heard through a receiver's own decoder";

/// A format as the window shows it.
struct Format {
    /// The encoders that write it: the first is the one switched on.
    modes: &'static [Encoder],
    name: &'static str,
    /// What it is, in a few words, while it is off.
    brief: &'static str,
    about: &'static str,
}

const FORMATS: [Format; 5] = [
    Format {
        modes: &[Encoder::Hz],
        name: "TrueHD · harlettizer",
        brief: "Atmos, lossless, on the original's elements",
        about: "TrueHD Atmos that keeps the original's elements and pans the new voices onto them",
    },
    Format {
        modes: &[Encoder::Dee],
        name: "TrueHD · Dee",
        brief: "Atmos, lossless, the scene re-clustered",
        about: "TrueHD Atmos by Dee, an encoder you supply, which re-clusters the whole scene",
    },
    Format {
        modes: &[Encoder::Joc],
        name: "E-AC-3 JOC",
        brief: "the lossy Atmos of streaming services",
        about: "E-AC-3 with joint object coding, the lossy Atmos a streaming service carries, by \
                harlettizer: a 5.1 core and the scene beside it as objects, fifteen at most",
    },
    Format {
        modes: &[Encoder::Dtsx],
        name: "DTS:X",
        brief: "lossless channels, 7.1.4",
        about: DTS_X,
    },
    // One row for IAMF, which starts as the overlay; what becomes of the
    // voices is chosen in its settings.
    Format {
        modes: &[Encoder::Iamf, Encoder::IamfBed],
        name: "IAMF",
        brief: "open, for browsers and televisions",
        about: "the open format browsers and televisions decode, by harlettizer: the master's \
                elements as IAMF objects, no TrueHD anywhere",
    },
];

impl Format {
    fn is_on(&self, encoders: &Encoders) -> bool {
        self.modes.iter().any(|mode| encoders.contains(*mode))
    }

    /// Its name and what it is, as the configuration has it: a layout in
    /// the DTS options may leave the extension out.
    fn said(&self, config: &Config) -> (&'static str, &'static str) {
        match self.modes[0] {
            Encoder::Dtsx => dts_format(&config.dts_opts),
            _ => (self.name, self.about),
        }
    }

    /// What it is while it is off, as it would be if it were on.
    fn brief(&self, config: &Config) -> String {
        match (self.modes[0], option_value(&config.dts_opts, "--layout")) {
            (Encoder::Dtsx, Some(layout)) => format!("lossless channels, {layout}"),
            _ => self.brief.to_string(),
        }
    }

    /// Where its settings' fold is remembered.
    fn fold(&self) -> Id {
        Id::new(("format", self.name))
    }
}

/// The names of the formats that are on, in their tracks' order, which is
/// the configuration's: the first is the film's default track.
pub fn chosen(config: &Config) -> Vec<&'static str> {
    let mut names = Vec::new();
    for encoder in config.encoders.iter() {
        let format = FORMATS.iter().find(|f| f.modes.contains(&encoder));
        let name = format.map(|format| format.said(config).0);
        names.extend(name.filter(|name| !names.contains(name)));
    }
    names
}

/// Every format, a row each. `judged` is what the encoder installed says of
/// the options of each track, once it was asked; `gpus` is what it can
/// compute on, `None` until that is known.
pub fn ui(ui: &mut Ui, config: &mut Config, judged: &[(Track, Verdict)], gpus: Option<&Gpus>) {
    ui.spacing_mut().item_spacing.y = 2.0;
    for (i, format) in FORMATS.iter().enumerate() {
        if i > 0 {
            line(ui);
        }
        // An identity for each format: two of them have a menu of one flag.
        ui.push_id(format.name, |ui| {
            format_row(ui, format, config, judged, gpus)
        });
    }
}

/// A rule between two formats, close to both.
fn line(ui: &mut Ui) {
    ui.add(egui::Separator::default().spacing(3.0));
}

/// A format: its switch, a line of what it is set to, and its settings when
/// that line or the caret was clicked.
fn format_row(
    ui: &mut Ui,
    format: &Format,
    config: &mut Config,
    judged: &[(Track, Verdict)],
    gpus: Option<&Gpus>,
) {
    let p = palette(ui);
    let fold = format.fold();
    let mut toggled = false;
    let was_on = format.is_on(&config.encoders);
    ui.spacing_mut().item_spacing.y = 1.0;
    egui::Sides::new().height(24.0).show(
        ui,
        |ui| {
            let (name, about) = format.said(config);
            format_switch(ui, &mut config.encoders, format.modes, name, about);
        },
        |ui| {
            if was_on {
                let open = theme::is_open(ui.ctx(), fold);
                toggled |= ui
                    .add(egui::Button::new(theme::caret(open)).frame(false))
                    .on_hover_text(if open {
                        "fold the settings"
                    } else {
                        "the settings of this format"
                    })
                    .clicked();
            }
        },
    );
    let on = format.is_on(&config.encoders);
    let encoder = format.modes[0];
    // Said before the encoder's own refusal of the mode: it names those that
    // can be chosen.
    let no_gpu = gpus.and_then(|g| g.refusal(encoder, config.encoder_opts(encoder)));
    let refused = judged.iter().find_map(|(track, verdict)| match verdict {
        Verdict::Refused(why) if no_gpu.is_none() && format.modes.contains(&track.encoder) => {
            Some(why.as_str())
        }
        _ => None,
    });
    // As high as its small text, not as a control, and under the name.
    let height = std::mem::replace(&mut ui.spacing_mut().interact_size.y, 16.0);
    ui.horizontal(|ui| {
        ui.add_space(ui.spacing().icon_width + ui.spacing().icon_spacing);
        if !on {
            let brief = RichText::new(format.brief(config)).small().color(p.muted);
            ui.add(Label::new(brief).truncate().selectable(false));
            return;
        }
        let (text, color) = match summary(encoder, config, gpus) {
            Err(why) => (format!("options: {why}"), p.error),
            // The row says itself that the mode is not available.
            Ok(text) if no_gpu.is_some() => (text, p.error),
            // The whole of its answer is among the settings.
            Ok(_) if refused.is_some() => {
                let why = judge::reason(refused.unwrap_or_default());
                (format!("options: {why}"), p.error)
            }
            Ok(text) => (text, p.text),
        };
        let text = match color == p.error {
            true => theme::with_icon(theme::icon::WARNING, &text),
            false => text,
        };
        let mut line = ui
            .add(
                Label::new(RichText::new(text).small().color(color))
                    .truncate()
                    .selectable(false)
                    .sense(Sense::click()),
            )
            .on_hover_cursor(CursorIcon::PointingHand);
        if let Some(why) = no_gpu {
            line = line.on_hover_text(why);
        }
        toggled |= line.clicked();
    });
    ui.spacing_mut().interact_size.y = height;
    let open = theme::is_open(ui.ctx(), fold) != toggled;
    if toggled {
        theme::set_open(ui.ctx(), fold, open);
    }
    if on && open {
        ui.spacing_mut().item_spacing.y = 5.0;
        ui.add_space(3.0);
        ui.indent("settings", |ui| {
            if let Some(why) = refused {
                let said = format!("harlettizer refuses these options:\n{why}");
                ui.add(Label::new(RichText::new(said).small().color(p.error)).wrap());
            }
            match format.modes[0] {
                Encoder::Hz => truehd(ui, &mut config.hz_opts, gpus),
                Encoder::Dee => dee(ui, &mut config.dee_elements),
                Encoder::Joc => joc(ui, &mut config.joc_opts, gpus),
                Encoder::Dtsx => dts(ui, &mut config.dts_opts, gpus),
                Encoder::Iamf | Encoder::IamfBed => iamf(ui, config),
            };
        });
        ui.add_space(4.0);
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
    // The only one on is what the run writes: it cannot be switched off, but
    // it should not look as if it were.
    let faded = std::mem::replace(&mut ui.visuals_mut().disabled_alpha, 0.8);
    let switch = ui
        .add_enabled_ui(!only, |ui| {
            let name = if on {
                theme::title(label)
            } else {
                RichText::new(label)
            };
            theme::checkbox(ui, &mut on, name)
        })
        .inner
        .on_hover_text(about)
        .on_disabled_hover_text(format!(
            "{about} — the only format chosen, and a run writes at least one track"
        ));
    ui.visuals_mut().disabled_alpha = faded;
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

/// What a format is set to, in the words of its menus, for its folded row:
/// what decides the file first, then what differs from the usual, then how
/// many options it has that no control shows. An error when its options do
/// not read or hold one the run gives itself, which would stop the run.
fn summary(encoder: Encoder, config: &Config, gpus: Option<&Gpus>) -> Result<String, String> {
    let gpu = |options: &str| match option_value(options, gpu::FLAG) {
        Some(name) if gpus.is_some_and(|gpus| gpus.why_not(&name).is_some()) => {
            format!("GPU ({name}) not available")
        }
        Some(name) => format!("GPU ({name})"),
        None => "CPU".to_string(),
    };
    let rate = |options: &str, choices: Choices| {
        let shown = shown(options, "--bitrate", choices);
        if shown.parse::<f64>().is_ok() {
            format!("{shown} kbit/s")
        } else {
            shown
        }
    };
    let dialogue =
        |options: &str| option_value(options, "--dialnorm").map(|l| format!("dialogue {l} dB"));
    let drc = |options: &str, choices: Choices| {
        option_value(options, "--drc")
            .map(|_| format!("range: {}", shown(options, "--drc", choices)))
    };
    let mut parts = Vec::new();
    let mut others = 0;
    match encoder {
        Encoder::Hz => {
            let options = config.hz_opts.as_str();
            parts.push("lossless".to_string());
            match effort(options) {
                "" => {}
                flag => parts.push(format!("{} search", effort_label(flag))),
            }
            if has_switch(options, "--presentations") {
                parts.push("2.0, 5.1 and 7.1 folds".into());
            }
            parts.extend(drc(options, HZ_DRC));
            parts.push(gpu(options));
            let controls = [
                "--drc",
                gpu::FLAG,
                "--presentations",
                "--fast",
                "--thorough",
            ];
            others = unshown(encoder, options, &controls)?;
        }
        Encoder::Dee => {
            let elements = elements_label(config.dee_elements);
            parts.extend(["lossless".to_string(), format!("elements: {elements}")]);
        }
        Encoder::Joc => {
            let options = config.joc_opts.as_str();
            parts.push(rate(options, JOC_RATES));
            parts.extend(dialogue(options));
            parts.push(gpu(options));
            others = unshown(encoder, options, &["--bitrate", "--dialnorm", gpu::FLAG])?;
        }
        Encoder::Dtsx => {
            let options = config.dts_opts.as_str();
            parts.push(shown(options, "--layout", DTS_LAYOUTS));
            parts.push(shown(options, "--bits", DTS_BITS));
            parts.push(gpu(options));
            others = unshown(encoder, options, &["--layout", "--bits", gpu::FLAG])?;
        }
        Encoder::Iamf | Encoder::IamfBed => {
            let options = config.iamf_opts.as_str();
            let controls = ["--headphones", "--codec", "--bitrate", "--bits"];
            others = unshown(encoder, options, &controls)?;
            if names_codec(options) {
                parts.push(free_codec(options));
            } else {
                let codecs = config.iamf_codecs.iter().map(|codec| match codec {
                    IamfCodec::Flac => format!("FLAC, {}", bits_label(config.iamf_bits)),
                    IamfCodec::Opus => format!("Opus, {} kbit/s a channel", config.iamf_bitrate),
                    IamfCodec::Lpcm => codec.label().to_string(),
                });
                parts.push(codecs.collect::<Vec<_>>().join(" + "));
            }
            let on = |mode| config.encoders.contains(mode);
            parts.push(
                match (on(Encoder::Iamf), on(Encoder::IamfBed)) {
                    (true, true) => "voices on the objects, and on the bed",
                    (false, true) => "voices on the bed",
                    _ => "voices on the objects",
                }
                .into(),
            );
            if option_value(options, "--headphones").is_some() {
                parts.push(shown(options, "--headphones", HEADPHONES));
            }
        }
    }
    match others {
        0 => {}
        1 => parts.push("+ 1 option".into()),
        n => parts.push(format!("+ {n} options")),
    }
    Ok(parts.join(" · "))
}

/// How many of these options of `encoder` none of the `controls` shows. An
/// error for options that do not read, and for one the run gives itself; for
/// any other the encoder is asked ([`omnifrog_core::judge`]).
fn unshown(encoder: Encoder, options: &str, controls: &[&str]) -> Result<usize, String> {
    let words = split(options).map_err(|why| why.to_string())?;
    let mut others = 0;
    for word in words.iter().filter(|word| is_flag(word)) {
        let flag = word.split('=').next().unwrap_or(word);
        if supplied(encoder).contains(&flag) {
            return Err(format!("{flag} is given by omnifrog already"));
        }
        others += usize::from(!controls.contains(&flag));
    }
    Ok(others)
}

/// What IAMF is coded with when its options say it, in the words of the
/// controls they stand for: what they leave out is the encoder's own.
fn free_codec(options: &str) -> String {
    let coded = Coded::of(options);
    let given = |flag| option_value(options, flag);
    let name = match coded.codec() {
        Some(codec) => codec.label(),
        None => coded.name.as_str(),
    };
    match coded.bitrate {
        Some(own) => {
            let rate = given("--bitrate").unwrap_or_else(|| own.to_string());
            format!("{name}, {rate} kbit/s a channel")
        }
        None => {
            let bits = given("--bits").unwrap_or_else(|| "24".into());
            format!("{name}, {bits} bits")
        }
    }
}

const HZ_DRC: Choices = &[(None, "measured"), (Some("off"), "not stated")];

const HEADPHONES: Choices = &[
    (None, "stereo fold"),
    (Some("binaural"), "binaural rendering"),
];

/// The flag of the search asked for, empty for the normal one.
fn effort(options: &str) -> &'static str {
    match (
        has_switch(options, "--fast"),
        has_switch(options, "--thorough"),
    ) {
        (true, false) => "--fast",
        (false, true) => "--thorough",
        _ => "",
    }
}

fn effort_label(effort: &str) -> &'static str {
    match effort {
        "--fast" => "fast",
        "--thorough" => "thorough",
        _ => "normal",
    }
}

fn truehd(ui: &mut Ui, options: &mut String, gpus: Option<&Gpus>) {
    theme::row(ui, "Search", |ui| {
        let before = effort(options);
        let mut effort = before;
        let mut picked = false;
        theme::menu(ui, "hz-effort", theme::MENU_WIDTH)
            .selected_text(effort_label(effort))
            .show_ui(ui, |ui| {
                for choice in ["--fast", "", "--thorough"] {
                    picked |= ui
                        .selectable_value(&mut effort, choice, effort_label(choice))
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
    });
    menu(
        ui,
        options,
        "Dynamic range",
        "--drc",
        HZ_DRC,
        "what a decoder set to a night mode goes by; the sound that is coded is the same",
    );
    runs_on(ui, options, gpus);
    theme::row(ui, "Folds", |ui| {
        switch(
            ui,
            options,
            "--presentations",
            "2.0, 5.1 and 7.1",
            "a decoder that stops before the objects plays a real fold of them",
        );
    });
    free(
        ui,
        options,
        "harlettizer encode",
        "the overlay's guards (--overlay-cost 0, …), --curves, --fold-depth",
    )
}

fn elements_label(elements: Option<u32>) -> String {
    match elements {
        None => "12 to 16, as the original".to_string(),
        Some(n) => n.to_string(),
    }
}

fn dee(ui: &mut Ui, elements: &mut Option<u32>) {
    theme::row(ui, "Elements", |ui| {
        theme::menu(ui, "dee-elements", theme::MENU_WIDTH)
            .selected_text(elements_label(*elements))
            .show_ui(ui, |ui| {
                for choice in std::iter::once(None).chain(DEE_ELEMENTS.map(Some)) {
                    ui.selectable_value(elements, choice, elements_label(choice));
                }
            })
            .response
            .on_hover_text(
                "how many the whole scene is re-clustered into; more keep its objects further \
                 apart, in a larger file. As the original: Dee has 12, 14 or 16, and takes the \
                 nearest at or above the original's count, 16 at most. A count chosen here is in \
                 the file's name, …-dee-14.mka",
            );
    });
}

fn joc(ui: &mut Ui, options: &mut String, gpus: Option<&Gpus>) {
    menu(
        ui,
        options,
        "Bitrate",
        "--bitrate",
        JOC_RATES,
        "of the whole track, the 5.1 core and the objects; streaming services use 768 at most. \
         Any other rate up to 1024 goes in the options. Other than 768, the file is named for \
         it, …-joc-640.mka",
    );
    level(
        ui,
        options,
        "by which a decoder sets how loud it plays; not stated, it is −31, which turns nothing \
         down",
    );
    runs_on(ui, options, gpus);
    free(
        ui,
        options,
        "harlettizer ac3 --eac3 --joc",
        "--no-coupling, --curves",
    )
}

fn dts(ui: &mut Ui, options: &mut String, gpus: Option<&Gpus>) {
    let speakers = menu(
        ui,
        options,
        "Speakers",
        "--layout",
        DTS_LAYOUTS,
        "what the scene is rendered to; without the heights it is DTS-HD Master Audio and no \
         DTS:X",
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
            DTS_BITS,
            "of the lossless layer; 7.1.4 is 24 bits",
        );
    });
    runs_on(ui, options, gpus);
    free(ui, options, "harlettizer dts", "--adpcm, --core-residual")
}

fn iamf(ui: &mut Ui, config: &mut Config) {
    // Options that say what to code with say it for the one track there is.
    let named = names_codec(&config.iamf_opts);
    ui.add_enabled_ui(!named, |ui| {
        theme::row_stacked(ui, "Codecs", |ui| {
            ui.horizontal(|ui| {
                codec_switch(
                    ui,
                    config,
                    IamfCodec::Flac,
                    "lossless, about half the size of the samples",
                );
                ui.add_enabled_ui(config.iamf_codecs.contains(IamfCodec::Flac), |ui| {
                    theme::menu(ui, "flac-bits", 150.0)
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
            });
            ui.horizontal_wrapped(|ui| {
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
                        .suffix(" kbit/s"),
                )
                .on_hover_text(
                    "of each channel: a coupled pair is coded at twice it and the LFE at a \
                     quarter; 64 puts a 7.1.4 bed at about 720 kbit/s; YouTube's IAMF runs at \
                     about 46",
                )
                .on_disabled_hover_text("Opus only: FLAC is lossless");
            theme::note(ui, "a channel");
            });
        });
    });
    if named {
        let with = free_codec(&config.iamf_opts);
        theme::note(
            ui,
            format!(
                "the options below say what to code with (--codec, --bitrate or --bits): one \
                 track, whatever is chosen above — {with}"
            ),
        );
    } else if config.iamf_codecs.only().is_none() {
        theme::note(ui, "a track in each codec");
    }
    theme::row_stacked(ui, "Voices", |ui| {
        let before = IamfModes::of(&config.encoders);
        let mut modes = before;
        theme::radio(
            ui,
            &mut modes,
            IamfModes::Objects,
            "panned onto the objects",
        )
        .on_hover_text(
            "the same objects as the TrueHD overlay, the voices projected onto them the same way, \
             under the same guards",
        );
        theme::radio(ui, &mut modes, IamfModes::Bed, "on the bed").on_hover_text(
            "the voices put on the fixed bed, the original's other objects left independent; \
             written beside the other, as …-iamf-bed.mka",
        );
        theme::radio(ui, &mut modes, IamfModes::Both, "both")
            .on_hover_text("a track of each, from the same run");
        if modes != before {
            modes.choose(&mut config.encoders);
        }
    });
    menu(
        ui,
        &mut config.iamf_opts,
        "Headphones",
        "--headphones",
        HEADPHONES,
        "what a decoder playing to headphones does with the bed",
    );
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
        .add_enabled_ui(codecs.only() != Some(codec), |ui| {
            // Both as wide, so what each is set to lines up.
            ui.set_min_width(58.0);
            theme::checkbox(ui, &mut on, codec.label())
        })
        .inner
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

/// What a menu shows for an option: its choice's name, or the value typed
/// by hand that is not among them, as it is.
fn shown(options: &str, flag: &str, choices: Choices) -> String {
    let value = option_value(options, flag);
    choices
        .iter()
        .find(|(choice, _)| *choice == value.as_deref())
        .map(|(_, name)| name.to_string())
        .or(value)
        .unwrap_or_default()
}

/// A row with a menu of an option's values; whether one was chosen, be it the
/// one shown: the default takes out a flag left without its value too.
fn menu(
    ui: &mut Ui,
    options: &mut String,
    label: &str,
    flag: &str,
    choices: Choices,
    about: &str,
) -> bool {
    let mut chosen = option_value(options, flag);
    let mut picked = false;
    theme::row(ui, label, |ui| {
        theme::menu(ui, flag, theme::MENU_WIDTH)
            .selected_text(shown(options, flag, choices))
            .show_ui(ui, |ui| {
                for (value, name) in choices {
                    picked |= ui
                        .selectable_value(&mut chosen, value.map(str::to_string), *name)
                        .clicked();
                }
            })
            .response
            .on_hover_text(about);
    });
    if picked {
        set_option(options, flag, chosen.as_deref());
    }
    picked
}

/// What the encoder computes on: the processor, and the GPU modes that work
/// here. One the options ask for and that does not is kept and said, with
/// why: another is for the person to choose.
fn runs_on(ui: &mut Ui, options: &mut String, gpus: Option<&Gpus>) {
    let set = option_value(options, gpu::FLAG);
    let why = set
        .as_ref()
        .and_then(|name| gpus.and_then(|gpus| gpus.why_not(name)));
    let mut names: Vec<(String, String)> = gpus
        .map(Gpus::usable)
        .unwrap_or_default()
        .into_iter()
        .map(|mode| {
            let label = format!("GPU, {} ({})", mode.maker(), mode.name());
            (mode.name().to_string(), label)
        })
        .collect();
    if let Some(name) = &set
        && !names.iter().any(|(known, _)| known == name)
    {
        names.push((
            name.clone(),
            match why {
                Some(_) => format!("GPU ({name}), not available"),
                None => format!("GPU ({name})"),
            },
        ));
    }
    let mut choices = vec![(None, "CPU")];
    choices.extend(
        names
            .iter()
            .map(|(name, label)| (Some(name.as_str()), label.as_str())),
    );
    let about = match gpus {
        None => "what the encoder computes on; the GPUs it can use here are being looked for",
        Some(gpus) if gpus.usable().is_empty() => {
            "what the encoder computes on; a GPU needs its card in this machine, which does every \
             encode, and a harlettizer built for it"
        }
        Some(_) => "what the encoder computes on, among what works on this machine",
    };
    menu(ui, options, "Runs on", gpu::FLAG, &choices, about);
    if let Some(why) = why {
        theme::row(ui, "", |ui| {
            theme::state(ui, Status::Missing, format!("{why}: choose another"));
        });
    }
}

/// The switch of a flag that takes no value.
fn switch(ui: &mut Ui, options: &mut String, flag: &str, label: &str, about: &str) {
    let mut on = has_switch(options, flag);
    let changed = theme::checkbox(ui, &mut on, label)
        .on_hover_text(about)
        .changed();
    if changed {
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
fn level(ui: &mut Ui, options: &mut String, about: &str) {
    const FLAG: &str = "--dialnorm";
    /// Where a dialogue level stated by hand starts from: a film's.
    const USUAL: &str = "-27";
    let mut on = option_value(options, FLAG).is_some();
    theme::row(ui, "Dialogue level", |ui| {
        if theme::checkbox(ui, &mut on, "stated")
            .on_hover_text(about)
            .changed()
        {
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
    });
}

/// The options as they are handed over, to read and to complete: folded,
/// with what they are beside, unless they do not read.
fn free(ui: &mut Ui, options: &mut String, command: &str, more: &str) {
    let id = free_fold(command);
    let error = split(options).err().map(|why| why.to_string());
    if error.is_some() {
        theme::set_open(ui.ctx(), id, true);
    }
    let preview = options.clone();
    theme::fold(ui, id, "Options", &preview, |ui| {
        let field = egui::TextEdit::singleline(options)
            .id_salt(command)
            .font(egui::TextStyle::Monospace)
            .hint_text("the encoder's defaults")
            .margin(egui::vec2(8.0, 5.0))
            .desired_width(f32::INFINITY);
        ui.add(field);
        theme::note(
            ui,
            format!(
                "Passed to `{command}` as they are; the controls above write theirs here. Also: \
                 {more}."
            ),
        );
    });
    if let Some(why) = error {
        ui.colored_label(palette(ui).error, why);
    }
}

/// Where the fold of a command's options is remembered.
fn free_fold(command: &str) -> Id {
    Id::new(("options", command))
}

/// The label of the DTS switch and what it says of it, for the
/// configuration's `dts_opts`: a layout named
/// there leaves the DTS:X extension out.
fn dts_format(dts_opts: &str) -> (&'static str, &'static str) {
    if dts_is_x(dts_opts) {
        ("DTS:X", DTS_X)
    } else {
        (
            "DTS-HD MA",
            "DTS-HD Master Audio without the DTS:X extension, by harlettizer: the \
             configuration's dts_opts name a layout that has none, and the scene is rendered \
             to its channels, lossless; without --layout there it is DTS:X, 7.1.4",
        )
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

#[cfg(test)]
pub mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput};

    /// Unfold every setting and every field of options.
    pub fn unfold(ctx: &egui::Context) {
        for format in &FORMATS {
            theme::set_open(ctx, format.fold(), true);
        }
        for command in [
            "harlettizer encode",
            "harlettizer ac3 --eac3 --joc",
            "harlettizer dts",
            "harlettizer iamf",
        ] {
            theme::set_open(ctx, free_fold(command), true);
        }
    }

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
        theme::install(&ctx);
        unfold(&ctx);
        let mut texts = Vec::new();
        for _ in 0..3 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(600.0, 3000.0),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |root| ui(root, &mut config, &[], None));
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
        // Every one of them was there to be drawn: a field of options each.
        let fields = texts
            .iter()
            .filter(|text| text.starts_with("Passed to"))
            .count();
        assert_eq!(fields, 4, "{texts:?}");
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
        let search = |before, shown, name| {
            choose(|ui, options| truehd(ui, options, None), before, shown, name)
        };
        let both = "--fast --curves --thorough";
        assert_eq!(search(both, "normal", "normal"), "--curves");
        assert_eq!(search(both, "normal", "fast"), "--fast --curves");
        assert_eq!(search("--fast --curves", "fast", "fast"), "--fast --curves");
        let speakers =
            |before, shown, name| choose(|ui, options| dts(ui, options, None), before, shown, name);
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
            choose(|ui, options| joc(ui, options, None), before, &shown, name)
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
            theme::install(&ctx);
            unfold(&ctx);
            let frame = |config: &mut Config, events| {
                let input = egui::RawInput {
                    events,
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |root| ui(root, config, &[], None));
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
        theme::install(&ctx);
        unfold(&ctx);
        let mut edit = None;
        let mut frame = |config: &mut Config, events| {
            let mut saved = false;
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |root| {
                let drawn = config.clone();
                ui(root, config, &[], None);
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

    /// A folded format says what decides its file, and what no control
    /// shows; options that do not read are said rather than hidden.
    #[test]
    fn a_folded_format_says_what_it_is_set_to() {
        let mut config = Config {
            encoders: "hz,joc,iamf".parse().unwrap(),
            iamf_codecs: "flac,opus".parse().unwrap(),
            iamf_bitrate: 96,
            hz_opts: "--thorough --gpu hip --fold-depth 20 --curves".into(),
            joc_opts: "--bitrate 700 --dialnorm -24".into(),
            dts_opts: "--layout 7.1 --bits 16".into(),
            ..Config::default()
        };
        let said = |config: &Config, encoder| summary(encoder, config, None).unwrap();
        assert_eq!(
            said(&config, Encoder::Hz),
            "lossless · thorough search · GPU (hip) · + 2 options"
        );
        assert_eq!(
            said(&config, Encoder::Joc),
            "700 kbit/s · dialogue -24 dB · CPU"
        );
        assert_eq!(
            said(&config, Encoder::Dtsx),
            "7.1, DTS-HD MA · 16 bits · CPU"
        );
        assert_eq!(
            said(&config, Encoder::Iamf),
            "FLAC, the source's depth + Opus, 96 kbit/s a channel · voices on the objects"
        );
        // What the options name is said as it will be coded.
        for (options, coded) in [
            ("--codec opus --bitrate 48", "Opus, 48 kbit/s a channel"),
            ("--bitrate 64", "Opus, 64 kbit/s a channel"),
            ("--codec opus", "Opus, 96 kbit/s a channel"),
            ("--bits 16", "FLAC, 16 bits"),
            ("--codec flac", "FLAC, 24 bits"),
            ("--codec lpcm --bits 32", "LPCM, 32 bits"),
        ] {
            config.iamf_opts = options.into();
            let expected = format!("{coded} · voices on the objects");
            assert_eq!(said(&config, Encoder::Iamf), expected, "{options}");
        }
    }

    /// Options that do not read and those the run gives itself are said; any
    /// other that no control shows is counted, its value with it, and left
    /// to the encoder.
    #[test]
    fn options_no_control_can_show_are_said() {
        let row = |encoder, options: &str| {
            let config = Config {
                hz_opts: options.into(),
                joc_opts: options.into(),
                dts_opts: options.into(),
                iamf_opts: options.into(),
                ..Config::default()
            };
            summary(encoder, &config, None)
        };
        for (encoder, options, why) in [
            (Encoder::Joc, "--bitrate '700", "unbalanced quote"),
            (Encoder::Hz, "--overlay 2", "given by omnifrog"),
            (Encoder::Hz, "--mono-prefix=x", "given by omnifrog"),
            (Encoder::Joc, "--eac3 --bitrate 640", "given by omnifrog"),
            (Encoder::Dtsx, "--out x.mka", "given by omnifrog"),
            (Encoder::Iamf, "--voices-to-bed 2", "given by omnifrog"),
        ] {
            let said = row(encoder, options).unwrap_err();
            assert!(said.contains(why), "{options}: {said}");
        }
        for (options, more) in [
            ("--bitrate 640", ""),
            ("--bitrate 640 --dialnorm -27", ""),
            ("--bitrate 640 --curves", " · + 1 option"),
            ("--bitrate 640 --new 1 --newer", " · + 2 options"),
            ("--curves --bitrate=640 --frames=3", " · + 2 options"),
        ] {
            let said = row(Encoder::Joc, options).unwrap();
            assert!(said.starts_with("640 kbit/s"), "{options}: {said}");
            assert!(said.ends_with(&format!("CPU{more}")), "{options}: {said}");
        }
        // One this program has no word for is shown as it is written.
        let said = row(Encoder::Iamf, "--codec WAV").unwrap();
        assert!(said.starts_with("wav, 24 bits"), "{said}");
    }

    /// What the encoder says against a format's options is on its row and,
    /// whole, among its settings; of another format's, or without a word
    /// against them, nothing is.
    #[test]
    fn what_the_encoder_refuses_is_on_its_format_s_row() {
        let why = "error: unexpected argument '--fsat' found\n\nUsage: harlettizer encode";
        let shown = |open: bool, verdict: Verdict| {
            let mut config = Config {
                encoders: "hz,joc".parse().unwrap(),
                ..Config::default()
            };
            let judged = [(Encoder::Hz.into(), verdict)];
            crate::view_film::tests::texts(1040.0, |ui| {
                theme::set_open(ui.ctx(), FORMATS[0].fold(), open);
                super::ui(ui, &mut config, &judged, None);
            })
        };
        let refused = Verdict::Refused(why.into());
        let folded = shown(false, refused.clone()).join("|");
        assert!(
            folded.contains("unexpected argument '--fsat' found"),
            "{folded}"
        );
        assert!(!folded.contains("Usage"), "{folded}");
        assert!(folded.contains("768 kbit/s"), "{folded}");
        let open = shown(true, refused).join("|");
        assert!(open.contains(why), "{open}");
        for verdict in [Verdict::Taken, Verdict::Unknown(why.into())] {
            let said = shown(true, verdict).join("|");
            assert!(
                said.contains("lossless") && !said.contains("--fsat"),
                "{said}"
            );
        }
    }

    /// The formats a run writes are told in their tracks' order, IAMF once
    /// where its first track is.
    #[test]
    fn the_formats_chosen_are_told_in_the_order_of_their_tracks() {
        let mut config = Config {
            encoders: "iamf,hz,iamf-bed,joc".parse().unwrap(),
            ..Config::default()
        };
        assert_eq!(
            chosen(&config),
            ["IAMF", "TrueHD · harlettizer", "E-AC-3 JOC"]
        );
        config.encoders = "hz,iamf".parse().unwrap();
        assert_eq!(chosen(&config), ["TrueHD · harlettizer", "IAMF"]);
    }

    /// A format that is off is described as it would be on.
    #[test]
    fn a_format_that_is_off_is_told_with_its_layout() {
        let dts = FORMATS.iter().find(|f| f.modes == [Encoder::Dtsx]).unwrap();
        for (options, brief) in [
            ("", "lossless channels, 7.1.4"),
            ("--adpcm", "lossless channels, 7.1.4"),
            ("--layout 5.1", "lossless channels, 5.1"),
            ("--layout=7.1 --bits 16", "lossless channels, 7.1"),
        ] {
            let config = Config {
                dts_opts: options.into(),
                ..Config::default()
            };
            assert_eq!(dts.brief(&config), brief, "{options}");
        }
    }

    /// What the formats' settings show, and the entries of the menu of what
    /// TrueHD runs on once it is open.
    fn runs_on_shows(options: &str, gpus: Option<&Gpus>) -> (Vec<String>, String) {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut options = options.to_string();
        let mut texts = Vec::new();
        let mut frame = |events: Vec<Event>| {
            let input = RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    Pos2::ZERO,
                    egui::vec2(700.0, 500.0),
                )),
                events,
                ..Default::default()
            };
            let mut found = Vec::new();
            let mut output = ctx.run_ui(input, |ui| {
                runs_on(ui, &mut options, gpus);
            });
            output.textures_delta.clear();
            for shape in &output.shapes {
                if let egui::Shape::Text(text) = &shape.shape {
                    let at = text.pos + text.galley.rect.center().to_vec2();
                    found.push((text.galley.text().to_string(), at));
                }
            }
            texts = found.iter().map(|(text, _)| text.clone()).collect();
            found
        };
        frame(Vec::new());
        // The menu shows what is set: click that.
        let shown = frame(Vec::new());
        let at = shown
            .iter()
            .find(|(text, _)| text == "CPU" || text.starts_with("GPU"))
            .unwrap()
            .1;
        let button = |pressed| Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        frame(vec![Event::PointerMoved(at)]);
        frame(vec![button(true)]);
        frame(vec![button(false)]);
        frame(Vec::new());
        frame(Vec::new());
        (texts, options)
    }

    #[test]
    fn only_the_gpus_that_work_are_offered_and_one_that_does_not_is_said() {
        use omnifrog_core::gpu::Mode::{Cuda, Hip};
        let gpus = |built: &[gpu::Mode], cards: &[gpu::Mode]| Gpus {
            built: Some(built.to_vec()),
            cards: cards.to_vec(),
        };
        const AMD: &str = "GPU, AMD (hip)";
        const NVIDIA: &str = "GPU, NVIDIA (cuda)";
        for (gpus, offered) in [
            (gpus(&[Hip], &[Hip]), &[AMD][..]),
            (gpus(&[Cuda], &[Cuda]), &[NVIDIA]),
            (gpus(&[Hip, Cuda], &[Hip, Cuda]), &[AMD, NVIDIA]),
            (gpus(&[Hip], &[Hip, Cuda]), &[AMD]),
            (gpus(&[Hip, Cuda], &[]), &[]),
            (gpus(&[], &[Hip]), &[]),
        ] {
            let (texts, options) = runs_on_shows("--bitrate 768", Some(&gpus));
            for name in [AMD, NVIDIA] {
                let there = texts.iter().any(|text| text == name);
                assert_eq!(there, offered.contains(&name), "{gpus:?}: {texts:?}");
            }
            // The menu's own text and its first entry.
            assert_eq!(texts.iter().filter(|t| *t == "CPU").count(), 2, "{texts:?}");
            assert_eq!(options, "--bitrate 768");
        }
        // One that was set and does not work here stays, with why.
        let amd = gpus(&[Hip], &[Hip]);
        let (texts, options) = runs_on_shows("--gpu cuda", Some(&amd));
        let has = |what: &str| texts.iter().any(|text| text.contains(what));
        assert!(has("GPU (cuda), not available"), "{texts:?}");
        assert!(has("no NVIDIA card on this machine"), "{texts:?}");
        assert!(has(AMD) && has("CPU"), "{texts:?}");
        assert_eq!(options, "--gpu cuda");
        // Until it is known, what is set is neither offered against nor
        // called wrong.
        let (texts, _) = runs_on_shows("--gpu cuda", None);
        assert!(
            !texts.iter().any(|t| t.contains("not available")),
            "{texts:?}"
        );
        // The folded row says it too.
        let config = Config {
            joc_opts: "--gpu cuda".into(),
            ..Config::default()
        };
        let folded = summary(Encoder::Joc, &config, Some(&amd)).unwrap();
        assert!(folded.contains("GPU (cuda) not available"), "{folded}");
    }

    #[test]
    fn every_encoder_has_its_row() {
        for encoder in "hz,dee,joc,dtsx,iamf,iamf-bed"
            .parse::<Encoders>()
            .unwrap()
            .iter()
        {
            let rows = FORMATS.iter().filter(|f| f.modes.contains(&encoder));
            assert_eq!(rows.count(), 1, "{encoder:?}");
        }
    }

    /// Click the switch of the format `modes` write, drawn alone, and say
    /// whether the click changed the choice.
    fn click(encoders: &mut Encoders, modes: &[Encoder]) -> bool {
        let ctx = egui::Context::default();
        theme::install(&ctx);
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
}
