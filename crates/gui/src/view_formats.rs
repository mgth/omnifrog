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
    Coded, Config, DEE_ELEMENTS, Encoder, Encoders, IAMF_BITS, IamfCodec, has_switch, is_flag,
    names_codec, option_value, set_option, set_switch,
};
use omnifrog_core::encode::{dts_is_x, split, supplied};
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

/// Every format, a row each.
pub fn ui(ui: &mut Ui, config: &mut Config) {
    ui.spacing_mut().item_spacing.y = 2.0;
    for (i, format) in FORMATS.iter().enumerate() {
        if i > 0 {
            line(ui);
        }
        // An identity for each format: two of them have a menu of one flag.
        ui.push_id(format.name, |ui| format_row(ui, format, config));
    }
}

/// A rule between two formats, close to both.
fn line(ui: &mut Ui) {
    ui.add(egui::Separator::default().spacing(3.0));
}

/// A format: its switch, a line of what it is set to, and its settings when
/// that line or the caret was clicked.
fn format_row(ui: &mut Ui, format: &Format, config: &mut Config) {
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
    // As high as its small text, not as a control, and under the name.
    let height = std::mem::replace(&mut ui.spacing_mut().interact_size.y, 16.0);
    ui.horizontal(|ui| {
        ui.add_space(ui.spacing().icon_width + ui.spacing().icon_spacing);
        if !on {
            let brief = RichText::new(format.brief(config)).small().color(p.muted);
            ui.add(Label::new(brief).truncate().selectable(false));
            return;
        }
        let (text, color) = match summary(format.modes[0], config) {
            Ok(text) => (text, p.text),
            Err(why) => (
                theme::with_icon(theme::icon::WARNING, &format!("options: {why}")),
                p.error,
            ),
        };
        toggled |= ui
            .add(
                Label::new(RichText::new(text).small().color(color))
                    .truncate()
                    .selectable(false)
                    .sense(Sense::click()),
            )
            .on_hover_cursor(CursorIcon::PointingHand)
            .clicked();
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
            match format.modes[0] {
                Encoder::Hz => truehd(ui, &mut config.hz_opts),
                Encoder::Dee => dee(ui, &mut config.dee_elements),
                Encoder::Joc => joc(ui, &mut config.joc_opts),
                Encoder::Dtsx => dts(ui, &mut config.dts_opts),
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
/// not read, or go against each other, which would stop the run.
fn summary(encoder: Encoder, config: &Config) -> Result<String, String> {
    let gpu = |options: &str| match option_value(options, "--gpu") {
        Some(gpu) => format!("GPU ({gpu})"),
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
            let controls = ["--drc", "--gpu", "--presentations", "--fast", "--thorough"];
            others = unshown(encoder, options, &controls)?;
            if has_switch(options, "--fast") && has_switch(options, "--thorough") {
                return Err("--fast and --thorough exclude each other".into());
            }
            if option_value(options, "--cluster").is_some() {
                return Err("--cluster does not go with the voices' overlay".into());
            }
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
            others = unshown(encoder, options, &["--bitrate", "--dialnorm", "--gpu"])?;
        }
        Encoder::Dtsx => {
            let options = config.dts_opts.as_str();
            parts.push(shown(options, "--layout", DTS_LAYOUTS));
            parts.push(shown(options, "--bits", DTS_BITS));
            parts.push(gpu(options));
            others = unshown(encoder, options, &["--layout", "--bits", "--gpu"])?;
            if dts_is_x(options) && option_value(options, "--bits").is_some_and(|b| b != "24") {
                return Err("--bits: 7.1.4 is 24 bits".into());
            }
        }
        Encoder::Iamf | Encoder::IamfBed => {
            let options = config.iamf_opts.as_str();
            let controls = ["--headphones", "--codec", "--bitrate", "--bits"];
            others = unshown(encoder, options, &controls)?;
            if names_codec(options) {
                parts.push(free_codec(options)?);
            } else {
                let codecs = config.iamf_codecs.iter().map(|codec| match codec {
                    IamfCodec::Flac => format!("FLAC, {}", bits_label(config.iamf_bits)),
                    IamfCodec::Opus => format!("Opus, {} kbit/s a channel", config.iamf_bitrate),
                    IamfCodec::Lpcm => codec.label().to_string(),
                });
                parts.push(codecs.collect::<Vec<_>>().join(" + "));
            }
            iamf_codecs_take(options, config)?;
            let on = |mode| config.encoders.contains(mode);
            let modes = (on(Encoder::Iamf), on(Encoder::IamfBed));
            // The bed's mode alone has no overlay.
            if modes != (false, true) && option_value(options, "--elements").is_some() {
                return Err("--elements does not go with the voices on the objects".into());
            }
            parts.push(
                match modes {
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

/// What an option of harlettizer's has after it.
#[derive(Debug, Clone, Copy)]
enum Takes {
    Nothing,
    /// A value only harlettizer can judge, or that is judged with the codec.
    Value,
    Number,
    /// A count.
    Whole,
    Within(i32, i32),
    OneOf(&'static [&'static str]),
    /// One of these, or nothing.
    Maybe(&'static [&'static str]),
    /// A dynamic range.
    Range,
}
use Takes::{Maybe, Nothing, Number, OneOf, Range, Value, Whole, Within};

type Known = &'static [(&'static str, Takes)];

const EVERY: Known = &[("--config", Value), ("--frames", Within(1, i32::MAX))];
/// Of the three commands that run on a GPU.
const ON_GPU: Known = &[
    ("--gpu", OneOf(&["hip", "cuda"])),
    ("--gpu-verify", Nothing),
];
/// Of the two that overlay the voices.
const OVERLAID: Known = &[
    ("--curves", Nothing),
    ("--dialnorm", Number),
    ("--headroom", OneOf(&["both", "bound", "limit", "off"])),
    (
        "--loudness",
        OneOf(&["flat", "kweighted", "k", "perceptual"]),
    ),
    ("--overlay-beds", Number),
    ("--overlay-cost", Number),
    ("--overlay-drift", Number),
    ("--overlay-fallback", Maybe(&["true", "false"])),
    ("--overlay-level", Number),
    ("--overlay-masking", Number),
    ("--overlay-passages", Value),
    ("--overlay-report", Value),
    ("--overlay-spare", Nothing),
    ("--overlay-spread", Number),
    ("--overlay-wobble", Number),
];
const TRUEHD: Known = &[
    ("--beds", OneOf(&["auto", "pinned", "free"])),
    ("--cluster", Whole),
    ("--drc", Range),
    ("--fast", Nothing),
    ("--fold-depth", Within(17, 24)),
    ("--fold-hold", Number),
    ("--fold-search", Whole),
    ("--presentations", Nothing),
    ("--smooth-behind", Whole),
    ("--strict-presentations", Nothing),
    ("--thorough", Nothing),
];
const JOC: Known = &[
    ("--bitrate", Within(1, 1024)),
    ("--curves", Nothing),
    ("--dialnorm", Within(-31, -1)),
    // The command has others, which the joint coding does not go with.
    ("--layout", OneOf(&["5.1"])),
    ("--no-coupling", Nothing),
];
const DTS: Known = &[
    ("--adpcm", Nothing),
    ("--bits", OneOf(&["16", "24"])),
    ("--core-residual", OneOf(&["never", "cheapest", "always"])),
    ("--layout", OneOf(&["7.1.4", "7.1", "5.1"])),
];
const IAMF: Known = &[
    ("--bitrate", Whole),
    ("--bits", Whole),
    ("--codec", OneOf(&["flac", "opus", "lpcm"])),
    ("--elements", Within(3, 28)),
    ("--fold-depth", Within(16, 24)),
    ("--frame-size", Whole),
    ("--headphones", OneOf(&["stereo", "binaural"])),
    ("--objects", Nothing),
    ("--opus-batch", Within(1, 16)),
    ("--positions", OneOf(&["cart16", "cart8", "polar"])),
];

/// The dynamic ranges the stream's field holds, in dB: nine signed bits, in
/// sixty-fourths of a power of two.
const DRC: std::ops::Range<f64> = -24.08..24.03;

/// The options that take a value starting with a hyphen in a word of its
/// own; to the others it has to be glued, `--overlay-level=-3`.
const HYPHENATED: &[&str] = &["--dialnorm", "--drc", "--overlay-beds"];

/// The command of harlettizer's that writes `encoder`, and its options but
/// for the ones the run gives it ([`supplied`]).
fn command(encoder: Encoder) -> (&'static str, &'static [Known]) {
    match encoder {
        Encoder::Hz => ("encode", &[EVERY, ON_GPU, OVERLAID, TRUEHD]),
        Encoder::Joc => ("ac3", &[EVERY, ON_GPU, JOC]),
        Encoder::Dtsx => ("dts", &[EVERY, ON_GPU, DTS]),
        Encoder::Iamf | Encoder::IamfBed => ("iamf", &[EVERY, OVERLAID, IAMF]),
        Encoder::Dee => ("", &[]),
    }
}

/// What `flag` takes in the command that writes `encoder`; `None` when it
/// has no such option.
fn taken_by(encoder: Encoder, flag: &str) -> Option<Takes> {
    let mut known = command(encoder).1.iter().copied().flatten();
    known
        .find(|(name, _)| *name == flag)
        .map(|(_, takes)| *takes)
}

/// `16, 24 or 32`.
fn either(choices: &[&str]) -> String {
    match choices {
        [most @ .., last] if !most.is_empty() => format!("{} or {last}", most.join(", ")),
        _ => choices.concat(),
    }
}

/// An error for a `value` of `flag` that is none it takes.
fn judge(flag: &str, takes: Takes, value: Option<&str>) -> Result<(), String> {
    let Some(value) = value else {
        return match takes {
            Nothing | Maybe(_) => Ok(()),
            _ => Err(format!("{flag} has no value")),
        };
    };
    if matches!(takes, Nothing) {
        return Err(format!("{flag} takes no value"));
    }
    if value.is_empty() {
        return Err(format!("{flag} has no value"));
    }
    let wanted = match takes {
        Nothing | Value => return Ok(()),
        Number if value.parse::<f64>().is_ok() => return Ok(()),
        Number => "a number".to_string(),
        Whole if value.parse::<u64>().is_ok() => return Ok(()),
        Whole => "a whole number".to_string(),
        Range if matches!(value, "measured" | "off") => return Ok(()),
        Range if value.parse::<f64>().is_ok_and(|db| DRC.contains(&db)) => return Ok(()),
        Range => "measured, off or a number of dB, -24 to 24".to_string(),
        Within(least, i32::MAX) if value.parse::<u64>().is_ok_and(|n| n >= least as u64) => {
            return Ok(());
        }
        Within(least, i32::MAX) => format!("a whole number, {least} or more"),
        Within(least, most) => match value.parse::<i32>() {
            Ok(n) if (least..=most).contains(&n) => return Ok(()),
            _ => format!("{least} to {most}"),
        },
        OneOf(words) | Maybe(words) if words.contains(&value) => return Ok(()),
        OneOf(words) | Maybe(words) => either(words),
    };
    Err(format!("{flag} {value}: it takes {wanted}"))
}

/// Those that ask for another, which has to be there too.
const NEEDS: &[(&str, &str)] = &[
    ("--gpu-verify", "--gpu"),
    ("--strict-presentations", "--presentations"),
];

/// How many of these options of `encoder` none of the `controls` shows. An
/// error for what the encoder would refuse: an option of another format's,
/// without its value, with one it does not take, given twice, given by the
/// run itself or without the one it needs, and a word that is no option's.
/// One this version does not know is only counted.
fn unshown(encoder: Encoder, options: &str, controls: &[&str]) -> Result<usize, String> {
    let words = split(options).map_err(|why| why.to_string())?;
    let mut words = words.iter().peekable();
    let mut seen = Vec::new();
    let mut others = 0;
    while let Some(word) = words.next() {
        if !is_flag(word) {
            return Err(format!("{word:?} is no option"));
        }
        let (flag, glued) = match word.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (word.as_str(), None),
        };
        // What follows a flag is its value, or a word too many.
        let value = glued.or_else(|| words.next_if(|next| !is_flag(next)).map(String::as_str));
        others += usize::from(!controls.contains(&flag));
        if supplied(encoder).contains(&flag) {
            return Err(format!("{flag} is given by omnifrog already"));
        }
        let Some(takes) = taken_by(encoder, flag) else {
            // One of these lists is known to be another command's.
            let formats = [Encoder::Hz, Encoder::Joc, Encoder::Dtsx, Encoder::Iamf];
            if formats
                .iter()
                .any(|other| taken_by(*other, flag).is_some() || supplied(*other).contains(&flag))
            {
                let name = command(encoder).0;
                return Err(format!("{flag} is no option of `harlettizer {name}`"));
            }
            continue;
        };
        if seen.contains(&flag) {
            return Err(format!("{flag} is given twice"));
        }
        seen.push(flag);
        judge(flag, takes, value)?;
        if let Some(value) = value
            && glued.is_none()
            && value.starts_with('-')
            && !HYPHENATED.contains(&flag)
        {
            return Err(format!("{flag} {value}: write {flag}={value}"));
        }
    }
    for (flag, needed) in NEEDS {
        if seen.contains(flag) && !seen.contains(needed) {
            return Err(format!("{flag} needs {needed}"));
        }
    }
    Ok(others)
}

/// An error for an option one of the IAMF codecs of the run does not go
/// with, of those the run hands to it: with several, each is spared the
/// other's ([`IamfCodec::taken`]).
fn iamf_codecs_take(options: &str, config: &Config) -> Result<(), String> {
    let codecs: Vec<IamfCodec> = if names_codec(options) {
        Coded::of(options).codec().into_iter().collect()
    } else {
        config.iamf_codecs.iter().collect()
    };
    for codec in &codecs {
        let handed = match codecs.len() {
            1 => options.to_string(),
            _ => codec.taken(options),
        };
        let name = codec.label();
        if *codec != IamfCodec::Opus && option_value(&handed, "--opus-batch").is_some() {
            return Err(format!("--opus-batch does not go with {name}"));
        }
        if let Some(size) = option_value(&handed, "--frame-size") {
            let samples = size.parse::<u32>().unwrap_or(0);
            let wanted = match codec {
                IamfCodec::Flac if !(16..=4608).contains(&samples) => "16 to 4608",
                // What an Opus would not be handed beside another codec.
                IamfCodec::Opus if codec.taken(&handed) != handed => "480, 960, 1920 or 2880",
                _ if samples == 0 => "a number of samples",
                _ => continue,
            };
            return Err(format!("--frame-size {size}: {name} takes {wanted}"));
        }
    }
    Ok(())
}

/// What IAMF is coded with when its options say it, in the words of the
/// controls they stand for: what they leave out is the encoder's own.
fn free_codec(options: &str) -> Result<String, String> {
    let coded = Coded::of(options);
    let given = |flag| option_value(options, flag);
    let refused = |flag: &str, name: &str| Err(format!("{flag} does not go with {name}"));
    let Some(codec) = coded.codec() else {
        return Err(format!("--codec {}: flac, opus or lpcm", coded.name));
    };
    let name = codec.label();
    if let Some(own) = coded.bitrate {
        if given("--bits").is_some() {
            return refused("--bits", name);
        }
        let rate = given("--bitrate").unwrap_or_else(|| own.to_string());
        return Ok(format!("{name}, {rate} kbit/s a channel"));
    }
    if given("--bitrate").is_some() {
        return refused("--bitrate", name);
    }
    let bits = given("--bits").unwrap_or_else(|| "24".into());
    let depths: &[&str] = match codec {
        IamfCodec::Lpcm => &["16", "24", "32"],
        _ => &["16", "24"],
    };
    if !depths.contains(&bits.as_str()) {
        return Err(format!("--bits {bits}: {name} takes {}", either(depths)));
    }
    Ok(format!("{name}, {bits} bits"))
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

fn truehd(ui: &mut Ui, options: &mut String) {
    theme::row(ui, "Search", |ui| {
        let before = effort(options);
        let mut effort = before;
        let mut picked = false;
        egui::ComboBox::from_id_salt("hz-effort")
            .width(theme::MENU_WIDTH)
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
    menu(ui, options, "Runs on", "--gpu", GPU, GPU_ABOUT);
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
        egui::ComboBox::from_id_salt("dee-elements")
            .width(theme::MENU_WIDTH)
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

fn joc(ui: &mut Ui, options: &mut String) {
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
    menu(ui, options, "Runs on", "--gpu", GPU, GPU_ABOUT);
    free(
        ui,
        options,
        "harlettizer ac3 --eac3 --joc",
        "--no-coupling, --curves",
    )
}

fn dts(ui: &mut Ui, options: &mut String) {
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
    menu(ui, options, "Runs on", "--gpu", GPU, GPU_ABOUT);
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
                    egui::ComboBox::from_id_salt("flac-bits")
                        .width(150.0)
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
            ui.horizontal(|ui| {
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
    });
    if named {
        let with = free_codec(&config.iamf_opts).unwrap_or_else(|why| why);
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
        egui::ComboBox::from_id_salt(flag)
            .width(theme::MENU_WIDTH)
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
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput};

    /// Unfold every setting and every field of options.
    fn unfold(ctx: &egui::Context) {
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
            theme::install(&ctx);
            unfold(&ctx);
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
        let said = |config: &Config, encoder| summary(encoder, config).unwrap();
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

    /// Options the encoder would refuse are said, not shown as its default;
    /// any other that no control shows is counted, its value with it.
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
            summary(encoder, &config)
        };
        for (encoder, options, why) in [
            (Encoder::Joc, "--bitrate --no-coupling", "--bitrate has no"),
            (Encoder::Joc, "--bitrate=", "--bitrate has no value"),
            (Encoder::Joc, "--bitrate '700", "unbalanced quote"),
            (Encoder::Joc, "--bitrate 640 --bitrate=768", "given twice"),
            (Encoder::Hz, "--gpu", "--gpu has no value"),
            (Encoder::Hz, "--drc --curves", "--drc has no value"),
            (Encoder::Hz, "--fast --thorough", "exclude each other"),
            (Encoder::Hz, "--thorough --thorough", "given twice"),
            (Encoder::Hz, "--fast=1", "--fast takes no value"),
            (Encoder::Dtsx, "--layout --adpcm", "--layout has no value"),
            // Of the options no control shows too.
            (Encoder::Hz, "--fold-depth", "--fold-depth has no value"),
            (
                Encoder::Hz,
                "--fold-depth 17 --fold-depth=24",
                "given twice",
            ),
            (
                Encoder::Iamf,
                "--overlay-cost 0 --overlay-cost 0",
                "given twice",
            ),
            (Encoder::Joc, "--no-coupling --no-coupling", "given twice"),
            (Encoder::Joc, "--curves=x", "--curves takes no value"),
            (
                Encoder::Hz,
                "--overlay-fallback --overlay-fallback false",
                "given twice",
            ),
            (Encoder::Hz, "--overlay-fallback=", "has no value"),
            (Encoder::Hz, "--overlay-fallback ''", "has no value"),
            // A word that is no option's, after a switch or on its own.
            (Encoder::Hz, "--fast true", "--fast takes no value"),
            (Encoder::Dtsx, "--adpcm false", "--adpcm takes no value"),
            (Encoder::Joc, "--bitrate 640 768", "\"768\" is no option"),
            // What the run gives the encoder itself.
            (Encoder::Hz, "--overlay 2", "given by omnifrog"),
            (Encoder::Hz, "--mono-prefix=x", "given by omnifrog"),
            (Encoder::Joc, "--joc", "given by omnifrog"),
            (Encoder::Joc, "--eac3 --bitrate 640", "given by omnifrog"),
            (Encoder::Dtsx, "--progress", "given by omnifrog"),
            (Encoder::Dtsx, "--out x.mka", "given by omnifrog"),
            (Encoder::Iamf, "--overlay 2", "given by omnifrog"),
            (Encoder::Iamf, "--voices-to-bed 2", "given by omnifrog"),
            // What goes against what the run gives it.
            (Encoder::Hz, "--cluster 12", "--cluster does not go with"),
            (
                Encoder::Iamf,
                "--elements 12",
                "--elements does not go with",
            ),
            // Without the option it needs.
            (Encoder::Hz, "--gpu-verify", "--gpu-verify needs --gpu"),
            (Encoder::Joc, "--gpu-verify", "--gpu-verify needs --gpu"),
            (Encoder::Dtsx, "--gpu-verify", "--gpu-verify needs --gpu"),
            (
                Encoder::Hz,
                "--strict-presentations",
                "needs --presentations",
            ),
            (Encoder::Iamf, "--codec flac --opus-batch 4", "with FLAC"),
            (Encoder::Iamf, "--codec lpcm --opus-batch 4", "with LPCM"),
            (
                Encoder::Iamf,
                "--codec opus --frame-size 4096",
                "Opus takes 480, 960",
            ),
            (Encoder::Iamf, "--frame-size 8192", "FLAC takes 16 to 4608"),
            (Encoder::Iamf, "--codec lpcm --frame-size 0", "a number of"),
            (Encoder::Iamf, "--bits 32", "FLAC takes 16 or 24"),
            (Encoder::Iamf, "--codec lpcm --bits 20", "16, 24 or 32"),
            // Another command's.
            (
                Encoder::Iamf,
                "--gpu hip",
                "no option of `harlettizer iamf`",
            ),
            (Encoder::Joc, "--fold-depth 20", "`harlettizer ac3`"),
            (Encoder::Dtsx, "--curves", "`harlettizer dts`"),
            (Encoder::Hz, "--bits 16", "`harlettizer encode`"),
            (Encoder::Joc, "--overlay 3", "`harlettizer ac3`"),
            (Encoder::Hz, "--joc", "`harlettizer encode`"),
            // A value it does not take.
            (Encoder::Joc, "--layout 2.0", "it takes 5.1"),
            (Encoder::Joc, "--layout=stereo", "it takes 5.1"),
            (Encoder::Joc, "--bitrate 1536", "1 to 1024"),
            (Encoder::Hz, "--fold-depth 16", "17 to 24"),
            (Encoder::Hz, "--overlay-cost no", "a number"),
            (Encoder::Hz, "--frames 1.5", "a whole number"),
            (Encoder::Joc, "--dialnorm -40", "-31 to -1"),
            (Encoder::Hz, "--overlay-fallback no", "true or false"),
            (Encoder::Dtsx, "--layout 5.1 --bits 20", "16 or 24"),
            (Encoder::Dtsx, "--layout 2.0", "7.1.4, 7.1 or 5.1"),
            (Encoder::Dtsx, "--bits 16", "7.1.4 is 24 bits"),
            (Encoder::Iamf, "--codec --positions", "--codec has no value"),
            (Encoder::Iamf, "--codec wav", "flac, opus or lpcm"),
            (Encoder::Iamf, "--codec FLAC", "flac, opus or lpcm"),
            (Encoder::Iamf, "--codec Opus", "flac, opus or lpcm"),
            (Encoder::Iamf, "--elements 2", "3 to 28"),
            (Encoder::Hz, "--drc auto", "measured, off or"),
            (Encoder::Hz, "--drc 90", "measured, off or"),
            (Encoder::Hz, "--gpu HIP", "hip or cuda"),
            (Encoder::Hz, "--frames 0", "1 or more"),
            // Which the encoder reads as another option.
            (
                Encoder::Hz,
                "--overlay-level -3",
                "write --overlay-level=-3",
            ),
            (
                Encoder::Iamf,
                "--overlay-cost -1",
                "write --overlay-cost=-1",
            ),
            (Encoder::Hz, "--fold-hold -1", "write --fold-hold=-1"),
            (Encoder::Hz, "--config -x", "write --config=-x"),
            (Encoder::Iamf, "--codec opus --bits 16", "not go with Opus"),
            (Encoder::Iamf, "--codec flac --bitrate 64", "with FLAC"),
        ] {
            let said = row(encoder, options).unwrap_err();
            assert!(said.contains(why), "{options}: {said}");
        }
        for (options, more) in [
            ("--bitrate 640", ""),
            ("--bitrate 640 --dialnorm -27", ""),
            ("--bitrate 640 --curves", " · + 1 option"),
            ("--layout 5.1 --bitrate 640", " · + 1 option"),
            // Ones this version does not know: only the encoder can tell.
            ("--bitrate 640 --new 1 --new", " · + 2 options"),
            ("--curves --bitrate=640 --frames=3", " · + 2 options"),
        ] {
            let said = row(Encoder::Joc, options).unwrap();
            assert!(said.starts_with("640 kbit/s"), "{options}: {said}");
            assert!(said.ends_with(&format!("CPU{more}")), "{options}: {said}");
        }
        // One that may go without its value.
        for options in ["--overlay-fallback", "--overlay-fallback false"] {
            let said = row(Encoder::Hz, options).unwrap();
            assert!(said.ends_with(" · + 1 option"), "{options}: {said}");
        }
    }

    /// With what it needs, or in a run it goes with, an option is one more.
    #[test]
    fn options_that_go_with_the_run_are_counted() {
        for (encoder, options) in [
            (Encoder::Hz, "--gpu-verify --gpu cuda"),
            (Encoder::Hz, "--strict-presentations --presentations"),
            (Encoder::Joc, "--gpu=cuda --gpu-verify"),
            (Encoder::Iamf, "--codec opus --opus-batch 4"),
            (Encoder::Iamf, "--codec opus --frame-size 960"),
            (Encoder::Iamf, "--frame-size 4096"),
            (Encoder::Iamf, "--codec lpcm --frame-size 8192"),
            (Encoder::Iamf, "--codec lpcm --bits 32 --fold-depth 16"),
            (Encoder::Hz, "--drc -3.5 --overlay-beds -1"),
            (Encoder::Hz, "--drc=24 --overlay-level=-3"),
            (Encoder::Hz, "--drc measured --fold-hold 0.5"),
            (Encoder::Iamf, "--dialnorm -27"),
        ] {
            let config = Config {
                hz_opts: options.into(),
                joc_opts: options.into(),
                iamf_opts: options.into(),
                ..Config::default()
            };
            let said = summary(encoder, &config).unwrap();
            assert!(said.ends_with("+ 1 option"), "{options}: {said}");
        }
        let iamf = |encoders: &str, codecs: &str, options: &str| {
            let config = Config {
                encoders: encoders.parse().unwrap(),
                iamf_codecs: codecs.parse().unwrap(),
                iamf_opts: options.into(),
                ..Config::default()
            };
            summary(Encoder::Iamf, &config)
        };
        // The voices on the bed leave the number of elements free.
        assert!(iamf("iamf-bed", "flac", "--elements 12").is_ok());
        for encoders in ["iamf", "iamf,iamf-bed", "hz"] {
            assert!(iamf(encoders, "flac", "--elements 12").is_err());
        }
        // Beside another codec, each is handed what it takes.
        for options in ["--opus-batch 4", "--frame-size 4096"] {
            assert!(iamf("iamf", "flac,opus", options).is_ok(), "{options}");
        }
        // A frame too long for either is spared the Opus alone.
        assert!(iamf("iamf", "flac,opus", "--frame-size 8192").is_err());
        assert!(iamf("iamf", "opus", "--opus-batch 4").is_ok());
        assert!(iamf("iamf", "flac", "--opus-batch 4").is_err());
        assert!(iamf("iamf", "opus", "--frame-size 4096").is_err());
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
