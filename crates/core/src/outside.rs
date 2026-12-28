//! What an encoder found wrong with a stream it wrote, and where.
//!
//! harlettizer judges an overlay as it writes it: how far each voice ends up
//! from its place, how much of it one element holds, at what level it comes
//! out. Past a bound it says so with `error: overlay: …` and a failure, the
//! stream written and whole. A film separated for an hour is not thrown away
//! for that: the track is kept, and what is wrong with it is told as a
//! warning — the bounds it is past, and the passages to listen to, each with
//! how far past its bound it goes.
//!
//! The passages come from `--overlay-passages`, which lists every one, a
//! frame long or a minute. A harlettizer that has not got it says only how
//! much of the film is past a bound.

use crate::progress::Event;
use serde::{Deserialize, Serialize};

/// The least a passage has to spend past its bound to be worth a line, in
/// seconds: under it nobody can tell where a voice is, and a film has
/// thousands of them. They are counted.
pub const SHORTEST: f64 = 1.0;

/// A bound harlettizer judges block by block, by its name in the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Bound {
    /// Degrees between where a voice asked to be and where it is.
    Drift,
    /// No element to carry it at all.
    Stranded,
    /// The least the strongest element carrying a voice may hold of it.
    Spread,
    /// Decibels between the level it asked for and the one it comes out at.
    Level,
    /// How wrong its place is on the speakers, as a fraction of itself.
    Cost,
}

impl Bound {
    fn named(name: &str) -> Option<Self> {
        Some(match name {
            "drift" => Self::Drift,
            "stranded" => Self::Stranded,
            "spread" => Self::Spread,
            "level" => Self::Level,
            "cost" => Self::Cost,
            _ => return None,
        })
    }

    /// The bound a refusal is about; `None` for one with no passages: the
    /// movement nobody asked for, or samples clipped.
    fn refused(refusal: &str) -> Option<Self> {
        Some(if refusal.contains("cost the worst source") {
            Self::Cost
        } else if refusal.contains("from where it asked to be") {
            Self::Drift
        } else if refusal.contains("left no element holding") {
            Self::Spread
        } else if refusal.contains("level it asked for") {
            Self::Level
        } else if refusal.contains("no element to carry them") {
            Self::Stranded
        } else {
            return None;
        })
    }

    /// Where its passages come in the list: a voice that is elsewhere or
    /// nowhere first, then at the wrong level, then blurred.
    fn order(self) -> u8 {
        match self {
            Self::Drift | Self::Stranded => 0,
            Self::Level => 1,
            Self::Spread => 2,
            Self::Cost => 3,
        }
    }

    /// The further past the bound of two values.
    fn worse(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Spread => a.min(b),
            _ => a.max(b),
        }
    }
}

/// A stretch of the film in which voices are past a bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Passage {
    pub bound: Bound,
    /// By their index among the voices; none where the bound is judged on
    /// all of them at once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub voices: Vec<usize>,
    /// Seconds from the start of the master.
    pub from: f64,
    pub to: f64,
    /// The furthest past the bound it went, and the bound.
    pub worst: f64,
    pub limit: f64,
}

/// What is wrong with a stream that was kept.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Outside {
    /// The encoder's own words, one bound each.
    pub refusals: Vec<String>,
    /// Of the bounds refused only: the voices heard from elsewhere first
    /// ([`Bound::order`]), each bound's in the film's order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passages: Vec<Passage>,
    /// How many more were too short to be listed ([`SHORTEST`]).
    #[serde(default)]
    pub shorter: usize,
}

impl Outside {
    /// From harlettizer's refusals, and the list it wrote when it has one.
    pub fn new(refusals: &[&String], list: Option<&str>) -> Self {
        let refused: Vec<Bound> = refusals.iter().filter_map(|r| Bound::refused(r)).collect();
        let mut passages: Vec<Passage> = Vec::new();
        let mut shorter = 0;
        for (past, passage) in list.into_iter().flat_map(str::lines).filter_map(read) {
            if !refused.contains(&passage.bound) {
                continue;
            }
            if past < SHORTEST {
                shorter += 1;
                continue;
            }
            // Two voices wrong at the same time are one place to listen to.
            match passages.iter_mut().rev().find(|before| {
                before.bound == passage.bound
                    && before.to > passage.from
                    && !before.voices.iter().any(|v| passage.voices.contains(v))
            }) {
                Some(before) => {
                    before.voices.extend(passage.voices);
                    before.to = before.to.max(passage.to);
                    before.worst = passage.bound.worse(before.worst, passage.worst);
                }
                None => passages.push(passage),
            }
        }
        // A voice heard from elsewhere is the one thing nobody misses, and a
        // few lines among hundreds of a voice spread too wide.
        passages.sort_by_key(|passage| passage.bound.order());
        Self {
            refusals: refusals
                .iter()
                .map(|r| r.trim_start_matches("error: overlay: ").to_string())
                .collect(),
            passages,
            shorter,
        }
    }

    /// The warning a run gives for `track`: `voices` are their names in
    /// order, and `begin` is where the master starts on the film's clock.
    pub fn warning(&self, track: &str, voices: &[String], begin: f64) -> Event {
        let mut why: Vec<String> = self.refusals.iter().map(|r| reason(r, voices)).collect();
        if self.shorter > 0 {
            why.push(format!(
                "{} more passages last less than {SHORTEST:.0} s and are not listed",
                self.shorter
            ));
        }
        Event::Warning {
            text: format!("{track}: written, with voices outside harlettizer's bounds"),
            why,
            passages: self
                .passages
                .iter()
                .map(|passage| passage.told(voices, begin))
                .collect(),
        }
    }
}

/// A line of the list and how long it was past the bound; `None` for its
/// heading, or a bound this version does not know.
fn read(line: &str) -> Option<(f64, Passage)> {
    let fields: Vec<&str> = line.split('\t').collect();
    let [bound, source, from, to, past, worst, _at, limit] = fields[..] else {
        return None;
    };
    Some((
        past.parse().ok()?,
        Passage {
            bound: Bound::named(bound)?,
            voices: match source {
                "-" => Vec::new(),
                n => vec![n.parse::<usize>().ok()?.checked_sub(1)?],
            },
            from: from.parse().ok()?,
            to: to.parse().ok()?,
            worst: worst.parse().ok()?,
            limit: limit.parse().ok()?,
        },
    ))
}

impl Passage {
    /// « 1:24:44.6 – 1:24:48.9  Rss, Lss: 62° off its place, 32° past the
    /// limit of 30° ».
    fn told(&self, voices: &[String], begin: f64) -> String {
        let who = if self.voices.is_empty() {
            "the voices".to_string()
        } else {
            let names: Vec<String> = self.voices.iter().map(|v| name(voices, *v)).collect();
            names.join(", ")
        };
        let whole = |value: f64| told(value, self.limit, 0);
        let percent = |value: f64| told(100.0 * value, 100.0 * self.limit, 0);
        let what = match self.bound {
            Bound::Drift => {
                let [worst, past, limit] = whole(self.worst);
                format!("{worst}° off its place, {past}° past the limit of {limit}°")
            }
            Bound::Cost => {
                let [worst, past, limit] = percent(self.worst);
                format!("placement error {worst} %, {past} points past the limit of {limit} %")
            }
            Bound::Spread => {
                let [worst, short, limit] = percent(self.worst);
                format!(
                    "no element holds more than {worst} % of it, {short} points short of the \
                     {limit} % asked"
                )
            }
            Bound::Level => {
                let [worst, past, limit] = told(self.worst, self.limit, 1);
                format!(
                    "{worst} dB off the level asked for, {past} dB past the limit of {limit} dB"
                )
            }
            Bound::Stranded => "no element to carry it".to_string(),
        };
        format!(
            "{} – {}  {who}: {what}",
            clock(begin + self.from),
            clock(begin + self.to)
        )
    }
}

/// A value past a limit, how far, and the limit, to `decimals` places, or
/// to as many as it takes for how far not to read as nothing, nor the value
/// as the limit.
fn told(worst: f64, limit: f64, decimals: usize) -> [String; 3] {
    let to = |places: usize| {
        [worst, (worst - limit).abs(), limit].map(|value| format!("{value:.places$}"))
    };
    // Asked of what is written: a half can round to nothing.
    let apart = |[worst, past, limit]: &[String; 3]| {
        worst != limit && past.contains(|c: char| c.is_ascii_digit() && c != '0')
    };
    (decimals..=12)
        .map(to)
        .find(apart)
        .unwrap_or_else(|| to(decimals))
}

fn name(voices: &[String], index: usize) -> String {
    voices
        .get(index)
        .cloned()
        .unwrap_or_else(|| format!("voice {}", index + 1))
}

/// A refusal without what the passages say better and what is written for
/// whoever sets the bounds, its source called by the voice's name. The whole
/// of it is in the encoder's log.
fn reason(refusal: &str, voices: &[String]) -> String {
    let mut text = refusal;
    for (cut, keep) in [
        (" — ", 0),
        (", which is past", 0),
        (". A source", 0),
        (" without a break", " without a break".len()),
        (" at its worst (", " at its worst".len()),
    ] {
        if let Some(at) = text.find(cut) {
            text = &text[..at + keep];
        }
    }
    let mut words = text.splitn(5, ' ');
    if let (Some("source"), Some(n), Some("of"), Some(_), Some(rest)) = (
        words.next(),
        words.next(),
        words.next(),
        words.next(),
        words.next(),
    ) && let Some(index) = n.parse::<usize>().ok().and_then(|n| n.checked_sub(1))
    {
        return format!("{} {rest}", name(voices, index));
    }
    text.to_string()
}

/// « 1:24:44.6 », the way a player shows where it is.
fn clock(seconds: f64) -> String {
    let tenths = (seconds.max(0.0) * 10.0).round() as u64;
    format!(
        "{}:{:02}:{:02}.{}",
        tenths / 36_000,
        tenths / 600 % 60,
        tenths / 10 % 60,
        tenths % 10
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const DRIFT: &str = "error: overlay: source 4 of 5 stayed more than 30° from where it asked to be for 3.4 s without a break, from 1:24:44.6 to 1:24:48.9, not counting the 0.9 s it was masked in, which is past the 2 s this refuses at — a share says how much of a programme is wrong and not whether it is wrong all at once";
    pub(crate) const COST: &str = "error: overlay: 18.2 % of the voiced blocks cost the worst source more than 0.50 of its own gain vector, 1.561 at its worst (2.0 0.55 of 0.49, 5.1 1.56 of 0.95). A source at a speaker's place costs nothing; this much means the elements the master brought cannot reach where the source asked to be";
    pub(crate) const LIST: &str = "\
bound\tsource\tfrom\tto\tpast\tworst\tat\tlimit
level\t-\t74.880\t79.920\t2.293\t2.980\t75.000\t2
cost\t4\t1757.947\t1771.120\t10.453\t1.122\t1760.000\t0.5
drift\t2\t4657.733\t4657.787\t0.053\t125.362\t4657.733\t30
drift\t4\t5084.587\t5088.933\t3.440\t62.027\t5085.000\t30
drift\t5\t5084.640\t5088.907\t3.387\t54.162\t5085.000\t30
";

    fn outside(refusals: &[&str], list: Option<&str>) -> Outside {
        let refusals: Vec<String> = refusals.iter().map(|r| r.to_string()).collect();
        Outside::new(&refusals.iter().collect::<Vec<_>>(), list)
    }

    fn voices() -> Vec<String> {
        ["L", "C", "R", "Rss", "Lss"].map(String::from).to_vec()
    }

    #[test]
    fn a_warning_lists_where_to_listen_and_how_far_past_the_bound_it_is() {
        let found = outside(&[DRIFT, COST], Some(LIST));
        // The level was not refused: its passages are not listed.
        assert_eq!(found.shorter, 1);
        let Event::Warning {
            text,
            why,
            passages,
        } = found.warning("TrueHD", &voices(), 0.0)
        else {
            panic!("a warning")
        };
        assert!(text.starts_with("TrueHD: written"), "{text}");
        assert_eq!(
            why,
            [
                "Rss stayed more than 30° from where it asked to be for 3.4 s without a break",
                "18.2 % of the voiced blocks cost the worst source more than 0.50 of its own gain \
                 vector, 1.561 at its worst",
                "1 more passages last less than 1 s and are not listed",
            ]
        );
        assert_eq!(
            passages,
            [
                "1:24:44.6 – 1:24:48.9  Rss, Lss: 62° off its place, 32° past the limit of 30°",
                "0:29:17.9 – 0:29:31.1  Rss: placement error 112 %, 62 points past the limit of 50 %",
            ]
        );
    }

    #[test]
    fn a_run_from_a_start_point_tells_the_film_s_time() {
        let found = outside(&[DRIFT], Some(LIST));
        let Event::Warning { passages, .. } = found.warning("TrueHD", &[], 600.0) else {
            panic!("a warning")
        };
        assert_eq!(
            passages,
            [
                "1:34:44.6 – 1:34:48.9  voice 4, voice 5: 62° off its place, 32° past the limit of 30°"
            ]
        );
    }

    #[test]
    fn a_value_past_its_limit_never_reads_as_at_it() {
        for (worst, limit, decimals, expected) in [
            (62.027, 30.0, 0, ["62", "32", "30"]),
            // A half goes to the even side, which can be nothing.
            (30.5, 30.0, 0, ["30.5", "0.5", "30.0"]),
            (31.5, 31.0, 0, ["31.5", "0.5", "31.0"]),
            (0.25, 0.2, 1, ["0.25", "0.05", "0.20"]),
            // Apart by a whole one, and both rounded to the same.
            (30.4, 29.6, 0, ["30.4", "0.8", "29.6"]),
            (49.96, 50.0, 0, ["49.96", "0.04", "50.00"]),
            (2.0, 2.0, 1, ["2.0", "0.0", "2.0"]),
        ] {
            assert_eq!(told(worst, limit, decimals), expected);
        }
    }

    #[test]
    fn a_harlettizer_without_the_list_still_says_what_is_wrong() {
        let clipped = "error: overlay: 12 samples went outside the codec's domain and were clamped; an overlay that clips";
        let found = outside(&[COST, clipped], None);
        assert_eq!(found.refusals.len(), 2);
        assert!(found.passages.is_empty() && found.shorter == 0);
        // Nor does a line it cannot read cost the run its warning.
        assert!(
            outside(&[COST], Some("cost\tx\n\ncost\t0\t1\t2\t3\t4\t5\t6\n"))
                .passages
                .is_empty()
        );
    }

    #[test]
    fn every_bound_is_found_in_harlettizer_s_words_and_told_in_its_unit() {
        let told = |refusal: &str, row: &str| {
            let found = outside(&[refusal], Some(row));
            assert_eq!(found.passages.len(), 1, "{refusal}");
            found.passages[0].told(&voices(), 0.0)
        };
        let spread = "error: overlay: 6.0 % of the blocks a source was judged in left no element holding 0.50 of it, so it is rendered from everywhere";
        assert_eq!(
            told(spread, "spread\t1\t0\t2\t2\t0.300\t1\t0.5"),
            "0:00:00.0 – 0:00:02.0  L: no element holds more than 30 % of it, 20 points short of \
             the 50 % asked"
        );
        let level = "error: overlay: 6.0 % of the voiced blocks render a source more than 2.0 dB from the level it asked for on some presentation";
        assert_eq!(
            told(level, "level\t-\t0\t2\t2\t3.080\t1\t2"),
            "0:00:00.0 – 0:00:02.0  the voices: 3.1 dB off the level asked for, 1.1 dB past the \
             limit of 2.0 dB"
        );
        // A hair past its bound is not at it.
        for (refusal, row, expected) in [
            (
                level,
                "level\t-\t0\t2\t2\t0.9605798\t1\t0.96",
                "the voices: 0.961 dB off the level asked for, 0.001 dB past the limit of \
                 0.960 dB",
            ),
            (
                DRIFT,
                "drift\t1\t0\t2\t2\t30.2\t1\t30",
                "L: 30.2° off its place, 0.2° past the limit of 30.0°",
            ),
            (
                COST,
                "cost\t1\t0\t2\t2\t0.502\t1\t0.5",
                "L: placement error 50.2 %, 0.2 points past the limit of 50.0 %",
            ),
            (
                spread,
                "spread\t1\t0\t2\t2\t0.4996\t1\t0.5",
                "L: no element holds more than 49.96 % of it, 0.04 points short of the 50.00 % \
                 asked",
            ),
        ] {
            let said = told(refusal, row);
            assert!(said.ends_with(expected), "{said}");
        }
        let stranded = "error: overlay: 40 source-blocks (6.0 %) were judged with no element to carry them at all";
        assert_eq!(
            told(stranded, "stranded\t5\t0\t2\t2\t0\t1\t0"),
            "0:00:00.0 – 0:00:02.0  Lss: no element to carry it"
        );
    }
}
