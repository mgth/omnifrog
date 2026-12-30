//! What harlettizer can compute on beside the processor: its `--gpu`.
//!
//! A mode works when the harlettizer that encodes was built with it *and*
//! this machine has a card for it. Every encode runs here, whatever other
//! machines do of the separation ([`crate::remote`]): their cards count for
//! nothing.
//!
//! The build is asked with `encode --gpu MODE --help`, by its exit status:
//! harlettizer refuses a mode it was not built with before it prints
//! anything. Its documentation promises that, and the versions from before
//! it did behave the same, so an older one is asked the same way; one with
//! no `--gpu` at all has no mode. No message is read.
//!
//! The cards are looked for without starting a GPU runtime. What that cannot
//! tell is whether an AMD card is of the generation the build was made for:
//! harlettizer says so itself, when it encodes.

use crate::config::{Config, Encoder, has_switch, option_value};
use crate::{encode, run, tools};
#[cfg(not(test))]
use crate::{rocm, setup};
use std::path::Path;

/// The option of harlettizer's that chooses a mode.
pub const FLAG: &str = "--gpu";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Hip,
    Cuda,
}

impl Mode {
    pub const ALL: [Self; 2] = [Self::Hip, Self::Cuda];

    /// The value `--gpu` takes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Hip => "hip",
            Self::Cuda => "cuda",
        }
    }

    /// Whose cards it runs on.
    pub fn maker(self) -> &'static str {
        match self {
            Self::Hip => "AMD",
            Self::Cuda => "NVIDIA",
        }
    }

    fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.name() == name)
    }

    /// Every card there is, to the tests: what a run does must not depend
    /// on the machine they run on.
    #[cfg(test)]
    fn has_card(self) -> bool {
        true
    }

    #[cfg(not(test))]
    fn has_card(self) -> bool {
        match self {
            Self::Hip => rocm::has_card(),
            Self::Cuda => setup::has_nvidia(),
        }
    }
}

/// The modes of a harlettizer and of the machine it runs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpus {
    /// What harlettizer was built with; `None` when there is none that
    /// answers.
    pub built: Option<Vec<Mode>>,
    /// What there is a card for.
    pub cards: Vec<Mode>,
}

impl Gpus {
    /// Ask `harlettizer` and this machine: two starts of the program, and
    /// one of `nvidia-smi` where there is one. Not while drawing.
    pub fn of(harlettizer: Option<&Path>) -> Self {
        let all = || Mode::ALL.into_iter();
        Self {
            built: harlettizer.and_then(|program| {
                let mut built = Vec::new();
                for mode in all() {
                    if built_with(program, mode)? {
                        built.push(mode);
                    }
                }
                Some(built)
            }),
            cards: all().filter(|mode| mode.has_card()).collect(),
        }
    }

    /// The same for the harlettizer of a configuration.
    pub fn here(config: &Config) -> Self {
        Self::of(tools::find(config, tools::Tool::Harlettizer).as_deref())
    }

    /// The modes that work.
    pub fn usable(&self) -> Vec<Mode> {
        let mut modes = self.cards.clone();
        modes.retain(|mode| {
            self.built
                .as_ref()
                .is_some_and(|built| built.contains(mode))
        });
        modes
    }

    /// Why `--gpu name` cannot work; `None` when it can.
    pub fn why_not(&self, name: &str) -> Option<String> {
        let Some(mode) = Mode::named(name) else {
            return Some(format!("harlettizer has no GPU mode called `{name}`"));
        };
        if !self.cards.contains(&mode) {
            return Some(format!("no {} card on this machine", mode.maker()));
        }
        match &self.built {
            None => Some("harlettizer was not found, or does not start".into()),
            Some(built) if !built.contains(&mode) => {
                Some(format!("this harlettizer was built without {name}"))
            }
            Some(_) => None,
        }
    }

    /// Why the free options of `encoder` ask for a mode that cannot work,
    /// and what can; `None` when they ask for none, or for one that does.
    pub fn refusal(&self, encoder: Encoder, options: &str) -> Option<String> {
        let name = asked(encoder, options)?;
        let why = self.why_not(&name)?;
        let refused = format!(
            "{}: {FLAG} {name} cannot be used, {why}",
            encode::described(encoder, options)
        );
        // Without a harlettizer the processor is no way out either.
        if self.built.is_none() {
            return Some(refused);
        }
        let usable: Vec<_> = self.usable().iter().map(|mode| mode.name()).collect();
        let instead = match usable.as_slice() {
            [] => String::new(),
            names => format!("choose {}, or ", names.join(" or ")),
        };
        // It is refused without the other.
        let out = match has_switch(options, "--gpu-verify") {
            true => format!("{FLAG} and --gpu-verify"),
            false => FLAG.to_string(),
        };
        Some(format!(
            "{refused}; {instead}leave {out} out for the processor"
        ))
    }
}

/// The mode the free options of `encoder` ask for: of the three that take
/// one.
pub fn asked(encoder: Encoder, options: &str) -> Option<String> {
    matches!(encoder, Encoder::Hz | Encoder::Joc | Encoder::Dtsx)
        .then(|| option_value(options, FLAG))
        .flatten()
}

/// Whether it was; `None` when it says neither. It leaves with 2 on options
/// it does not take, and with anything else when it could not start: a
/// library of the GPU's that is gone, say.
fn built_with(harlettizer: &Path, mode: Mode) -> Option<bool> {
    let mut asked = run::command(harlettizer);
    asked.args(["encode", FLAG, mode.name(), "--help"]);
    match run::answer(asked, encode::HELP).ok()?.status.code() {
        Some(0) => Some(true),
        Some(2) => Some(false),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use Mode::{Cuda, Hip};

    fn gpus(built: &[Mode], cards: &[Mode]) -> Gpus {
        Gpus {
            built: Some(built.to_vec()),
            cards: cards.to_vec(),
        }
    }

    #[test]
    fn a_mode_takes_the_build_and_the_card() {
        for (built, cards, usable) in [
            // AMD alone, NVIDIA alone, both cards, none.
            (&[Hip][..], &[Hip][..], &[Hip][..]),
            (&[Cuda], &[Cuda], &[Cuda]),
            (&[Hip], &[Hip, Cuda], &[Hip]),
            (&[Cuda], &[Hip, Cuda], &[Cuda]),
            (&[Hip, Cuda], &[Hip, Cuda], &[Hip, Cuda]),
            (&[Hip, Cuda], &[], &[]),
            // The card, and a harlettizer without its mode.
            (&[Cuda], &[Hip], &[]),
            (&[], &[Hip], &[]),
        ] {
            let gpus = gpus(built, cards);
            assert_eq!(gpus.usable(), usable, "{gpus:?}");
            for mode in Mode::ALL {
                let works = gpus.why_not(mode.name()).is_none();
                assert_eq!(works, usable.contains(&mode), "{gpus:?} {mode:?}");
            }
        }
    }

    #[test]
    fn a_refusal_says_which_format_why_and_what_works() {
        let said = |gpus: &Gpus, options: &str| gpus.refusal(Encoder::Joc, options);
        let amd = gpus(&[Hip], &[Hip]);
        let why = said(&amd, "--bitrate 768 --gpu cuda").unwrap();
        assert!(why.starts_with("E-AC-3"), "{why}");
        assert!(why.contains("no NVIDIA card on this machine"), "{why}");
        assert!(why.contains("choose hip, or leave --gpu out"), "{why}");
        assert_eq!(said(&amd, "--gpu hip"), None);
        assert_eq!(said(&amd, "--gpu=hip"), None);
        assert_eq!(said(&amd, "--bitrate 768"), None);
        let why = said(&gpus(&[], &[Hip]), "--gpu=hip").unwrap();
        assert!(why.contains("built without hip; leave --gpu out"), "{why}");
        let why = said(&amd, "--gpu cuda --gpu-verify").unwrap();
        assert!(
            why.ends_with("leave --gpu and --gpu-verify out for the processor"),
            "{why}"
        );
        let why = amd
            .refusal(Encoder::Dtsx, "--layout 5.1 --gpu cuda")
            .unwrap();
        assert!(why.starts_with("DTS-HD Master Audio 5.1"), "{why}");
        let why = said(&amd, "--gpu vulkan").unwrap();
        assert!(why.contains("no GPU mode called `vulkan`"), "{why}");
        let absent = Gpus {
            built: None,
            cards: vec![Hip],
        };
        assert!(absent.usable().is_empty());
        let why = said(&absent, "--gpu hip").unwrap();
        assert!(why.ends_with("not found, or does not start"), "{why}");
        // Dee takes no options of harlettizer's.
        assert_eq!(amd.refusal(Encoder::Dee, "--gpu cuda"), None);
    }

    /// A harlettizer built with `modes`, or from before `--gpu` with none.
    #[cfg(unix)]
    pub(crate) fn harlettizer(modes: &str) -> String {
        format!(
            "[ \"$2\" = --gpu ] || exit 0\nfor m in {modes}; do [ \"$3\" = \"$m\" ] && exit 0; \
             done\necho \"error: whatever it says\" >&2\nexit 2"
        )
    }

    #[cfg(unix)]
    #[test]
    fn the_build_is_known_by_the_exit_status() {
        let tools = crate::fake::Tools::new("gpu-modes");
        for (n, (modes, built)) in [
            ("hip", &[Hip][..]),
            ("cuda", &[Cuda]),
            ("hip cuda", &[Hip, Cuda]),
            ("", &[]),
        ]
        .into_iter()
        .enumerate()
        {
            let program = tools.script(&format!("harlettizer-{n}"), &harlettizer(modes));
            assert_eq!(Gpus::of(Some(&program)).built.as_deref(), Some(built));
        }
        assert_eq!(Gpus::of(None).built, None);
        let gone = tools.dir().join("gone");
        assert_eq!(Gpus::of(Some(&gone)).built, None);
        // What the loader leaves with when a library is missing.
        let broken = tools.script("harlettizer-broken", "exit 127");
        assert_eq!(Gpus::of(Some(&broken)).built, None);
    }
}
