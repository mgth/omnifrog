//! The desktop's light or dark setting, on Linux.
//!
//! winit answers no theme there, so egui would stay on its fallback. The
//! desktop portal knows it: it is read once, then again at every change.

use egui::{Context, Theme};
use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::Value;

const NAMESPACE: &str = "org.freedesktop.appearance";
const KEY: &str = "color-scheme";

/// Follow the desktop's setting for as long as the window lives. Without a
/// portal the window keeps the theme it has.
pub fn follow(ctx: &Context) {
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = listen(|theme| set(&ctx, theme));
    });
}

fn listen(mut changed: impl FnMut(Theme)) -> zbus::Result<()> {
    let portal = Proxy::new(
        &Connection::session()?,
        "org.freedesktop.portal.Desktop",
        "/org/freedesktop/portal/desktop",
        "org.freedesktop.portal.Settings",
    )?;
    // Listened to before it is read, so no change falls in between.
    let changes = portal.receive_signal("SettingChanged")?;
    // `Read` rather than `ReadOne`: the older portals only have the former.
    if let Ok(reply) = portal.call_method("Read", &(NAMESPACE, KEY))
        && let Ok(value) = reply.body().deserialize::<Value>()
        && let Some(theme) = theme_of(&value)
    {
        changed(theme);
    }
    for change in changes {
        let body = change.body();
        if let Ok((NAMESPACE, KEY, value)) = body.deserialize::<(&str, &str, Value)>()
            && let Some(theme) = theme_of(&value)
        {
            changed(theme);
        }
    }
    Ok(())
}

/// 1 is dark; 2 is light, and so is 0, « no preference », which is what a
/// desktop left on its light default says. `Read` wraps the number twice.
fn theme_of(value: &Value) -> Option<Theme> {
    match value {
        Value::Value(inner) => theme_of(inner),
        Value::U32(1) => Some(Theme::Dark),
        Value::U32(_) => Some(Theme::Light),
        _ => None,
    }
}

/// egui's theme where the system gives it none.
fn set(ctx: &Context, theme: Theme) {
    ctx.options_mut(|options| options.fallback_theme = theme);
    ctx.request_repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_desktop_says_dark_light_or_nothing() {
        let wrapped = |n: u32| Value::Value(Box::new(Value::U32(n)));
        assert_eq!(theme_of(&Value::U32(1)), Some(Theme::Dark));
        assert_eq!(theme_of(&wrapped(1)), Some(Theme::Dark));
        assert_eq!(theme_of(&wrapped(2)), Some(Theme::Light));
        assert_eq!(theme_of(&Value::U32(0)), Some(Theme::Light));
        assert_eq!(theme_of(&Value::from("dark")), None);
    }

    #[test]
    fn the_window_takes_the_theme_of_the_desktop() {
        let ctx = Context::default();
        crate::theme::install(&ctx);
        for theme in [Theme::Light, Theme::Dark] {
            set(&ctx, theme);
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                assert_eq!(ui.visuals().dark_mode, theme == Theme::Dark);
            });
            // Nothing draws it: egui asks that this be said.
            output.textures_delta.clear();
        }
    }
}
