//! The window's look: its colours, its type, and the few pieces every view
//! is made of — a card, a labelled row, a fold, a status mark.
//!
//! The colours come from the program's icon: indigo grounds, its light blue
//! for what can be acted on. Green, amber and red are kept for states. Dark
//! and light both exist, and the system's preference chooses.

use egui::{
    Align, Button, Checkbox, Color32, ComboBox, CornerRadius, CursorIcon, FontData,
    FontDefinitions, FontFamily, FontId, Frame, Id, Label, Layout, Margin, ProgressBar,
    RadioButton, Rect, Response, RichText, Sense, Sides, Stroke, TextStyle, Theme, Ui, UiBuilder,
    pos2, vec2,
};
use omnifrog_core::doctor::Status;
use std::sync::Arc;

/// The icons the window uses, by their name in Phosphor, whose font
/// [`install`] adds.
pub mod icon {
    macro_rules! icons {
        ($($name:ident),* $(,)?) => {
            pub use egui_phosphor::regular::{$($name),*};
            #[cfg(test)]
            pub const ALL: &[(&str, &str)] = &[$((stringify!($name), $name)),*];
        };
    }
    icons![
        ARROWS_CLOCKWISE,
        ARROW_COUNTER_CLOCKWISE,
        BRAIN,
        CARET_DOWN,
        CARET_RIGHT,
        CHECK,
        CHECK_CIRCLE,
        CIRCLE,
        CUBE,
        DESKTOP_TOWER,
        DOWNLOAD_SIMPLE,
        EXPORT,
        FILM_STRIP,
        FOLDERS,
        FOLDER_OPEN,
        GRAPHICS_CARD,
        MAGIC_WAND,
        PACKAGE,
        PLAY,
        SLIDERS_HORIZONTAL,
        SPEAKER_HIGH,
        STACK,
        STOP,
        WARNING,
        WAVEFORM,
        X,
        X_CIRCLE,
    ];
}

/// The widest a view's content gets: lines longer than this are hard to
/// follow from their label to their control.
const CONTENT_WIDTH: f32 = 1280.0;
/// From this width on, a view puts its cards side by side.
const TWO_COLUMNS: f32 = 880.0;
/// Between two cards.
pub const GAP: f32 = 10.0;
/// The label of a [`row`].
const LABEL_WIDTH: f32 = 104.0;
/// A menu in a row, where there is room for it.
pub const MENU_WIDTH: f32 = 210.0;

const SEMIBOLD: &str = "semibold";

#[derive(Debug)]
pub struct Palette {
    page: Color32,
    bar: Color32,
    card: Color32,
    border: Color32,
    control: Color32,
    control_border: Color32,
    hover: Color32,
    pressed: Color32,
    field: Color32,
    pub text: Color32,
    pub strong: Color32,
    pub muted: Color32,
    pub accent: Color32,
    /// Behind what is selected.
    pub tint: Color32,
    /// The main action's button, and the text on it.
    action: Color32,
    action_hover: Color32,
    on_action: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub error: Color32,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

const DARK: Palette = Palette {
    page: rgb(0x12131b),
    bar: rgb(0x181a25),
    card: rgb(0x1c1f2c),
    border: rgb(0x2b2f42),
    control: rgb(0x2a2e41),
    control_border: rgb(0x3f4560),
    hover: rgb(0x363b54),
    pressed: rgb(0x424866),
    field: rgb(0x12131b),
    text: rgb(0xd3d8e6),
    strong: rgb(0xf3f5fc),
    muted: rgb(0x9aa2ba),
    accent: rgb(0x8fb4ff),
    tint: rgb(0x26304d),
    action: rgb(0x8fb4ff),
    action_hover: rgb(0xabc7ff),
    on_action: rgb(0x131a33),
    ok: rgb(0x63cf8f),
    warn: rgb(0xf2c14e),
    error: rgb(0xff8078),
};

const LIGHT: Palette = Palette {
    page: rgb(0xeff1f7),
    bar: rgb(0xfafbfe),
    card: rgb(0xffffff),
    border: rgb(0xd9ddea),
    control: rgb(0xeceff7),
    control_border: rgb(0xb6bdd2),
    hover: rgb(0xdfe4f2),
    pressed: rgb(0xd0d7ea),
    field: rgb(0xf5f6fb),
    text: rgb(0x2b3045),
    strong: rgb(0x12162a),
    muted: rgb(0x5b637c),
    accent: rgb(0x2f5fc4),
    tint: rgb(0xe0e9ff),
    action: rgb(0x2f5fc4),
    action_hover: rgb(0x2450ad),
    on_action: rgb(0xffffff),
    ok: rgb(0x1b7f47),
    warn: rgb(0x8f5f00),
    error: rgb(0xbd2f26),
};

pub fn palette(ui: &Ui) -> &'static Palette {
    if ui.visuals().dark_mode {
        &DARK
    } else {
        &LIGHT
    }
}

/// Give the window its fonts and its two themes.
pub fn install(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    for (theme, palette) in [(Theme::Dark, &DARK), (Theme::Light, &LIGHT)] {
        ctx.style_mut_of(theme, |style| dress(style, palette));
    }
}

/// What the fonts below are, and the notices their licenses ask to go with
/// them.
pub const LICENSES: [(&str, &str); 2] = [
    ("Adwaita Sans", include_str!("../assets/fonts/OFL.txt")),
    ("Phosphor", include_str!("../assets/fonts/PHOSPHOR.txt")),
];

/// Adwaita Sans for the text, Phosphor for the icons, then egui's own fonts
/// for what neither has.
fn fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    let mut add = |name: &str, bytes: &'static [u8]| {
        fonts
            .font_data
            .insert(name.into(), Arc::new(FontData::from_static(bytes)));
    };
    add(
        "sans",
        include_bytes!("../assets/fonts/AdwaitaSans-Regular.ttf"),
    );
    add(
        SEMIBOLD,
        include_bytes!("../assets/fonts/AdwaitaSans-SemiBold.ttf"),
    );
    add("icons", egui_phosphor::Variant::Regular.font_bytes());
    let others = fonts.families[&FontFamily::Proportional].clone();
    // The icons after the text: their font has blank letters of its own.
    let family = |text: &str| {
        let mut names = vec![text.to_string(), "icons".to_string()];
        names.extend(others.iter().cloned());
        names
    };
    let (sans, semibold) = (family("sans"), family(SEMIBOLD));
    fonts.families.insert(FontFamily::Proportional, sans);
    fonts
        .families
        .insert(FontFamily::Name(SEMIBOLD.into()), semibold);
    fonts
}

fn dress(style: &mut egui::Style, p: &Palette) {
    use FontFamily::{Monospace, Proportional};
    style.text_styles = [
        (TextStyle::Small, FontId::new(12.0, Proportional)),
        (TextStyle::Body, FontId::new(13.5, Proportional)),
        (TextStyle::Button, FontId::new(13.5, Proportional)),
        (TextStyle::Heading, FontId::new(15.0, Proportional)),
        (TextStyle::Monospace, FontId::new(12.0, Monospace)),
    ]
    .into();
    // Folds open at once: nothing here is worth waiting for.
    style.animation_time = 0.0;

    let spacing = &mut style.spacing;
    spacing.item_spacing = vec2(8.0, 6.0);
    spacing.button_padding = vec2(10.0, 4.0);
    spacing.interact_size = vec2(36.0, 26.0);
    spacing.icon_width = 17.0;
    spacing.icon_width_inner = 9.0;
    spacing.icon_spacing = 7.0;
    spacing.menu_margin = Margin::same(6);
    spacing.tooltip_width = 420.0;
    spacing.combo_height = 320.0;

    let v = &mut style.visuals;
    if !v.dark_mode {
        v.popup_shadow.color = Color32::from_black_alpha(40);
    }
    v.panel_fill = p.page;
    v.window_fill = p.card;
    v.window_stroke = Stroke::new(1.0, p.control_border);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = p.field;
    v.faint_bg_color = p.control;
    v.code_bg_color = p.field;
    v.weak_text_color = Some(p.muted);
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.error;
    v.selection.bg_fill = p.tint;
    v.selection.stroke = Stroke::new(1.0, p.accent);
    let widgets = &mut v.widgets;
    for (widget, fill, border, text) in [
        (&mut widgets.noninteractive, p.card, p.border, p.text),
        (&mut widgets.inactive, p.control, p.control_border, p.text),
        (&mut widgets.hovered, p.hover, p.accent, p.strong),
        (&mut widgets.active, p.pressed, p.accent, p.strong),
        (&mut widgets.open, p.hover, p.accent, p.strong),
    ] {
        widget.bg_fill = fill;
        widget.weak_bg_fill = fill;
        widget.bg_stroke = Stroke::new(1.0, border);
        widget.fg_stroke = Stroke::new(1.0, text);
        widget.corner_radius = CornerRadius::same(6);
        widget.expansion = 0.0;
    }
}

/// The panels around the content: the tabs above, the run and Start below.
pub fn bar(ui: &Ui) -> Frame {
    let p = palette(ui);
    Frame::new()
        .fill(p.bar)
        .inner_margin(Margin::symmetric(14, 8))
}

/// What the views scroll in.
pub fn page(ui: &Ui) -> Frame {
    Frame::new().fill(palette(ui).page)
}

/// A view's content: a margin around it, and centred once the window is
/// wider than it needs.
pub fn content(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let mut rect = ui.available_rect_before_wrap();
    let side = ((rect.width() - CONTENT_WIDTH) / 2.0).max(14.0);
    rect = rect.shrink2(vec2(side, 0.0));
    rect.min.y += GAP;
    ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
        ui.spacing_mut().item_spacing.y = 6.0;
        add(ui);
        ui.add_space(GAP);
    });
}

/// Cards in two columns where they fit side by side, `left` then `right` in
/// one where they do not. Both draw from `state`.
pub fn columns<S>(
    ui: &mut Ui,
    state: &mut S,
    left: impl FnOnce(&mut S, &mut Ui),
    right: impl FnOnce(&mut S, &mut Ui),
) {
    let mut all = ui.available_rect_before_wrap();
    if all.width() < TWO_COLUMNS {
        left(state, ui);
        right(state, ui);
        return;
    }
    let width = (all.width() - GAP) / 2.0;
    let mut column = |name: &str, x: f32, add: &mut dyn FnMut(&mut Ui)| {
        let rect = Rect::from_min_max(pos2(x, all.top()), pos2(x + width, all.bottom()));
        let layout = Layout::top_down(Align::Min);
        let mut child = ui.new_child(UiBuilder::new().id_salt(name).max_rect(rect).layout(layout));
        add(&mut child);
        child.min_rect().bottom()
    };
    let (mut left, mut right) = (Some(left), Some(right));
    let (start, end) = (all.left(), all.right());
    let a = column("left", start, &mut |ui| {
        left.take().into_iter().for_each(|add| add(state, ui));
    });
    let b = column("right", end - width, &mut |ui| {
        right.take().into_iter().for_each(|add| add(state, ui));
    });
    // The space under each column's last card is the one before what comes
    // next, which brings its own.
    all.max.y = a.max(b) - ui.spacing().item_spacing.y;
    ui.advance_cursor_after_rect(all);
}

/// `text` in the weight of titles.
pub fn title(text: impl Into<String>) -> RichText {
    RichText::new(text).family(FontFamily::Name(SEMIBOLD.into()))
}

/// An icon before a word, as buttons carry it.
pub fn with_icon(icon: &str, text: &str) -> String {
    format!("{icon}  {text}")
}

/// A card: its icon and title, then what it holds, over the whole width.
pub fn card(ui: &mut Ui, icon: &str, name: &str, body: impl FnOnce(&mut Ui)) {
    card_with(ui, icon, name, |_| (), body);
}

/// A [`card`] with something at the right end of its title.
pub fn card_with(
    ui: &mut Ui,
    icon: &str,
    name: &str,
    beside: impl FnOnce(&mut Ui),
    body: impl FnOnce(&mut Ui),
) {
    let p = palette(ui);
    card_frame(ui, |ui| {
        Sides::new().show(
            ui,
            |ui| {
                ui.label(RichText::new(icon).size(17.0).color(p.accent));
                ui.label(title(name).size(15.0).color(p.strong));
            },
            beside,
        );
        ui.add_space(2.0);
        body(ui);
    });
    ui.add_space(GAP - ui.spacing().item_spacing.y);
}

/// The frame of a card, without a title.
pub fn card_frame(ui: &mut Ui, body: impl FnOnce(&mut Ui)) {
    let p = palette(ui);
    Frame::new()
        .fill(p.card)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            body(ui);
        });
}

/// Something to see to, in a frame of its state's colour.
pub fn banner(ui: &mut Ui, status: Status, body: impl FnOnce(&mut Ui)) {
    let p = palette(ui);
    let (_, color) = mark(p, status);
    Frame::new()
        .fill(p.card)
        .stroke(Stroke::new(1.0, color))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            body(ui);
        });
    ui.add_space(GAP - ui.spacing().item_spacing.y);
}

fn mark(p: &Palette, status: Status) -> (&'static str, Color32) {
    match status {
        Status::Ok => (icon::CHECK_CIRCLE, p.ok),
        Status::Warning => (icon::WARNING, p.warn),
        Status::Missing => (icon::X_CIRCLE, p.error),
    }
}

/// The mark of a state, in its colour.
pub fn status(ui: &mut Ui, status: Status) -> Response {
    let (icon, color) = mark(palette(ui), status);
    ui.label(RichText::new(icon).size(16.0).color(color))
}

/// A state said in words, its mark before them.
pub fn state(ui: &mut Ui, status: Status, text: impl Into<String>) -> Response {
    let (icon, color) = mark(palette(ui), status);
    let text = with_icon(icon, &text.into());
    ui.add(Label::new(RichText::new(text).color(color)).wrap())
}

/// An explanation: small and quiet, on as many lines as it takes.
pub fn note(ui: &mut Ui, text: impl Into<String>) -> Response {
    let color = palette(ui).muted;
    ui.add(Label::new(RichText::new(text).small().color(color)).wrap())
}

/// A setting: what it is, in a column of its own so that settings line up,
/// then its controls, which wrap beside it.
pub fn row(ui: &mut Ui, name: &str, controls: impl FnOnce(&mut Ui)) {
    ui.horizontal_top(|ui| {
        label_cell(ui, name);
        ui.vertical(|ui| ui.horizontal_wrapped(controls));
    });
}

/// A [`row`] whose controls are one under the other.
pub fn row_stacked(ui: &mut Ui, name: &str, controls: impl FnOnce(&mut Ui)) {
    ui.horizontal_top(|ui| {
        label_cell(ui, name);
        ui.vertical(controls);
    });
}

/// A menu `width` wide, or as wide as what is left of its row: what it shows
/// is then cut short.
pub fn menu(ui: &Ui, id: impl std::hash::Hash + std::fmt::Debug, width: f32) -> ComboBox {
    ComboBox::from_id_salt(id)
        .width(width.min(ui.available_width()))
        .truncate()
}

fn label_cell(ui: &mut Ui, name: &str) {
    let color = palette(ui).muted;
    let size = vec2(LABEL_WIDTH, ui.spacing().interact_size.y);
    ui.allocate_ui_with_layout(size, Layout::left_to_right(Align::Center), |ui| {
        ui.set_min_size(size);
        ui.add(Label::new(RichText::new(name).color(color)).truncate());
    });
}

/// Draw one control in the main action's colours, and the next ones as
/// before. The style is put back rather than scoped, since a scope does not
/// wrap with the rest of a line.
fn in_action_colors(ui: &mut Ui, mark: f32, add: impl FnOnce(&mut Ui) -> Response) -> Response {
    let before = ui.style().clone();
    let p = palette(ui);
    let widgets = &mut ui.visuals_mut().widgets;
    for (widget, fill) in [
        (&mut widgets.noninteractive, p.action),
        (&mut widgets.inactive, p.action),
        (&mut widgets.hovered, p.action_hover),
        (&mut widgets.active, p.action_hover),
    ] {
        widget.bg_fill = fill;
        widget.weak_bg_fill = fill;
        widget.bg_stroke = Stroke::new(1.0, fill);
        widget.fg_stroke = Stroke::new(mark, p.on_action);
    }
    let response = add(ui);
    ui.set_style(before);
    response
}

/// The one button a view is there for.
pub fn action(ui: &mut Ui, enabled: bool, icon: &str, text: &str) -> Response {
    let text = title(with_icon(icon, text)).size(14.5);
    in_action_colors(ui, 1.0, |ui| {
        ui.add_enabled(
            enabled,
            Button::new(text)
                .min_size(vec2(120.0, 34.0))
                .corner_radius(8),
        )
    })
}

/// A checkbox whose tick is easy to see.
pub fn checkbox(ui: &mut Ui, on: &mut bool, text: impl Into<RichText>) -> Response {
    let text: RichText = text.into();
    let p = palette(ui);
    if *on {
        in_action_colors(ui, 2.0, |ui| {
            ui.add(Checkbox::new(on, text.color(p.strong)))
        })
    } else {
        ui.add(Checkbox::new(on, text))
    }
}

/// `value` among the choices of `current`.
pub fn radio<T: PartialEq>(
    ui: &mut Ui,
    current: &mut T,
    value: T,
    text: impl Into<String>,
) -> Response {
    let on = *current == value;
    let p = palette(ui);
    let text = RichText::new(text);
    let mut response = if on {
        in_action_colors(ui, 2.0, |ui| {
            ui.add(RadioButton::new(true, text.color(p.strong)))
        })
    } else {
        ui.add(RadioButton::new(false, text))
    };
    if response.clicked() && !on {
        *current = value;
        response.mark_changed();
    }
    response
}

/// Whether what `id` names is unfolded.
pub fn is_open(ctx: &egui::Context, id: Id) -> bool {
    ctx.data(|data| data.get_temp(id)).unwrap_or(false)
}

pub fn set_open(ctx: &egui::Context, id: Id, open: bool) {
    ctx.data_mut(|data| data.insert_temp(id, open));
}

pub fn caret(open: bool) -> &'static str {
    if open {
        icon::CARET_DOWN
    } else {
        icon::CARET_RIGHT
    }
}

/// What is seldom needed: a line that says what it is, with `preview` of
/// what it holds while it is folded, and the rest once clicked.
pub fn fold(ui: &mut Ui, id: Id, name: &str, preview: &str, body: impl FnOnce(&mut Ui)) {
    let p = palette(ui);
    let open = is_open(ui.ctx(), id);
    let line = ui.horizontal(|ui| {
        ui.add(Label::new(with_icon(caret(open), name)).selectable(false));
        if !open && !preview.is_empty() {
            let preview = RichText::new(preview).monospace().color(p.muted);
            ui.add(Label::new(preview).truncate().selectable(false));
        }
    });
    let line = ui
        .interact(line.response.rect, id.with("line"), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    line.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::CollapsingHeader, true, open, name)
    });
    if line.clicked() {
        set_open(ui.ctx(), id, !open);
    }
    if open {
        body(ui);
    }
}

/// How far something is: what it is and how far in words, then a thin bar
/// under them — a whole one that pulses when nobody knows how far.
pub fn progress(ui: &mut Ui, what: &str, far: &str, value: Option<f64>) -> Response {
    let p = palette(ui);
    let words = Sides::new().height(18.0).shrink_left().truncate().show(
        ui,
        |ui| ui.label(RichText::new(what).color(p.text)),
        |ui| ui.label(RichText::new(far).color(p.muted)),
    );
    let bar = ui.add(
        ProgressBar::new(value.unwrap_or(0.999) as f32)
            .desired_height(6.0)
            .corner_radius(CornerRadius::same(3))
            .fill(p.accent)
            .animate(value.is_none()),
    );
    words.0.union(words.1).union(bar)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every icon is a glyph with something to draw, found in the icons'
    /// own font: a name egui's fonts do not know would show as a box.
    #[test]
    fn every_icon_has_a_glyph() {
        let ctx = egui::Context::default();
        install(&ctx);
        let mut output = ctx.run_ui(Default::default(), |ui| {
            for family in [FontFamily::Proportional, FontFamily::Name(SEMIBOLD.into())] {
                let font = FontId::new(16.0, family);
                for (name, icon) in icon::ALL {
                    assert!(
                        ui.fonts_mut(|fonts| fonts.has_glyphs(&font, icon)),
                        "{name} has no glyph"
                    );
                    let galley = ui.fonts_mut(|fonts| {
                        fonts.layout_no_wrap(icon.to_string(), font.clone(), Color32::WHITE)
                    });
                    let glyph = &galley.rows[0].glyphs[0];
                    assert!(
                        glyph.uv_rect.size.x > 1.0 && glyph.uv_rect.size.y > 1.0,
                        "{name} draws nothing"
                    );
                }
            }
        });
        output.textures_delta.clear();
    }

    /// The text of both themes can be read on what it is drawn on.
    #[test]
    fn the_text_stands_out_in_both_themes() {
        fn luminance(color: Color32) -> f32 {
            let c = egui::Rgba::from(color);
            0.2126 * c.r() + 0.7152 * c.g() + 0.0722 * c.b()
        }
        for p in [&DARK, &LIGHT] {
            for (text, ground) in [
                (p.text, p.card),
                (p.muted, p.card),
                (p.muted, p.page),
                (p.muted, p.bar),
                (p.accent, p.card),
                (p.strong, p.tint),
                (p.text, p.control),
                (p.on_action, p.action),
                (p.on_action, p.action_hover),
                (p.ok, p.card),
                (p.warn, p.card),
                (p.error, p.card),
            ] {
                let (a, b) = (luminance(text), luminance(ground));
                let ratio = (a.max(b) + 0.05) / (a.min(b) + 0.05);
                assert!(ratio >= 4.5, "{text:?} on {ground:?}: {ratio:.1}");
            }
        }
    }
}
