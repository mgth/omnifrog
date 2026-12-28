//! Settings typed or dragged in place. The configuration follows them, so
//! that whatever is clicked next has them; the file gets only what is
//! entered.

use egui::{Context, Id, Key, Ui};
use omnifrog_core::config::Config;

/// The field being typed in or dragged, and the configuration as it was
/// before.
pub struct Edit {
    field: Id,
    before: Config,
    /// The pass its settings were last drawn in.
    drawn: u64,
}

impl Edit {
    /// Whether it leaves the configuration changed.
    pub fn changed(&self, config: &Config) -> bool {
        self.before != *config
    }

    /// Whether its settings are still on the screen: opening another film
    /// takes them away without a word to the field.
    pub fn is_drawn(&self, ctx: &Context) -> bool {
        self.drawn == ctx.cumulative_pass_nr()
    }
}

/// To be called once settings are drawn, `drawn` being the configuration
/// from before that. `true` once one is changed for good: not at each digit
/// or step, nor for a field Escape took back.
pub fn settle(ui: &Ui, edit: &mut Option<Edit>, drawn: Config, config: &mut Config) -> bool {
    let ctx = ui.ctx();
    let pass = ctx.cumulative_pass_nr();
    let typed = || {
        ctx.memory(|m| m.focused())
            .filter(|_| ctx.text_edit_focused())
    };
    let field = ctx.dragged_id().or_else(typed);
    let Some(last) = edit.take() else {
        let changed = drawn != *config;
        *edit = field.map(|field| Edit {
            field,
            before: drawn,
            drawn: pass,
        });
        return changed && edit.is_none();
    };
    if field == Some(last.field) {
        *edit = Some(Edit {
            drawn: pass,
            ..last
        });
        return false;
    }
    if field.is_none() && ui.input(|i| i.key_pressed(Key::Escape)) {
        *config = last.before.clone();
    }
    *edit = field.map(|field| Edit {
        field,
        before: config.clone(),
        drawn: pass,
    });
    last.changed(config)
}
