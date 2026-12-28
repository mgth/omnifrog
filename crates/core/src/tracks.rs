//! Which track is the original and which one is the dub.
//!
//! The original is the first track carrying a scene — that is what there is
//! to re-voice. The dub is chosen by ranking, not by container order:
//! a MKV that lists a VFQ AC-3 5.1 before a VFF DD+ 7.1 would otherwise
//! hand us the Québec dub, and one that opens with an audio description
//! would hand us that. `--vo N` and `--vf N` override both.

use crate::probe::{AudioTrack, Codec, Media};
use crate::text;
use crate::{Error, Result};

/// The track to re-voice: the first one carrying a scene.
pub fn original(media: &Media) -> Result<&AudioTrack> {
    media.audio.iter().find(|t| t.is_spatial()).ok_or_else(|| {
        Error::msg(format!(
            "{}: no spatial track (TrueHD Atmos, E-AC-3 JOC, DTS:X or Auro-3D) among {} audio tracks",
            media.path.display(),
            media.audio.len()
        ))
    })
}

/// The track whose dialogue is taken: the best French one, or the best of
/// the rest when the file has no French at all.
pub fn dub(media: &Media) -> Result<&AudioTrack> {
    let plain: Vec<&AudioTrack> = media.audio.iter().filter(|t| !t.is_spatial()).collect();
    let french: Vec<&AudioTrack> = plain.iter().copied().filter(|t| is_french(t)).collect();
    let candidates = if french.is_empty() { &plain } else { &french };
    candidates
        .iter()
        .copied()
        .min_by_key(|t| key(t))
        .ok_or_else(|| {
            Error::msg(format!(
                "{}: every audio track carries a scene; none is left to take the dialogue from",
                media.path.display()
            ))
        })
}

/// What a dub that is not the usual one ([`dub`]) is called in the track's
/// name, so that it lands beside the usual one's; `None` for that one. Its
/// language, unless another track the voices could be taken from is in it
/// too, as the home dub is for a Québec one: then its title, and its number
/// when that says no more.
///
/// `dub-eng`, `dub-vfq_quebecois`, `dub-track-3`: in a name whose parts are
/// told apart by hyphens, what a track calls itself is one part, after a word
/// no encoder's settings hold. A title is thus never read as a bitrate, a
/// trial's passage or another track's number, whatever it says.
pub fn dub_part(media: &Media, chosen: &AudioTrack) -> Option<String> {
    if dub(media).is_ok_and(|usual| usual.index == chosen.index) {
        return None;
    }
    let others = || {
        let plain = media.audio.iter().filter(|t| !t.is_spatial());
        plain.filter(|t| t.index != chosen.index)
    };
    let language = language_part(chosen);
    if !language.is_empty() && others().all(|t| language_part(t) != language) {
        return Some(format!("dub-{language}"));
    }
    let title = title_part(chosen);
    if !title.is_empty() && others().all(|t| title_part(t) != title && language_part(t) != title) {
        return Some(format!("dub-{title}"));
    }
    Some(format!("dub-track-{}", chosen.index))
}

/// `eng`, `fre_ca`; empty when the track does not say. A language is one
/// whichever of its codes the track carries: `fra` is `fre` here.
fn language_part(track: &AudioTrack) -> String {
    let language = track.language.as_deref();
    let code = primary(language);
    let code = languages()
        .find(|codes| codes.contains(&code.as_str()))
        .map_or(code.as_str(), |codes| codes[0]);
    match code {
        "" | "und" => String::new(),
        _ => name_part(&format!("{code} {}", region(language).unwrap_or_default())),
    }
}

/// Each language of [`LANGUAGES`], its codes apart.
fn languages() -> impl Iterator<Item = Vec<&'static str>> {
    LANGUAGES
        .split(',')
        .map(|codes| codes.split_whitespace().collect())
}

fn title_part(track: &AudioTrack) -> String {
    name_part(track.title.as_deref().unwrap_or(""))
}

/// The first words of `text` as one part of a file's name: letters without
/// their accents, digits, and underscores between.
fn name_part(text: &str) -> String {
    let words = text::words(text).replace(|c: char| !c.is_ascii_alphanumeric(), " ");
    let mut part = String::new();
    for word in words.split_whitespace() {
        if part.len() + word.len() >= 32 {
            break;
        }
        if !part.is_empty() {
            part.push('_');
        }
        part += word;
    }
    part
}

/// What the ranking compares, smallest first: not a side track, then the
/// home dub before the Québec one, then more channels, a better codec, a
/// higher bit rate, and — everything equal — the container's own order.
fn key(track: &AudioTrack) -> (u8, u8, i64, i64, i64, u32) {
    (
        track.side as u8,
        is_quebec(track) as u8,
        -(track.channels as i64),
        -(codec_rank(track) as i64),
        -(track.bit_rate as i64),
        track.index,
    )
}

/// Quality of a codec, 5 for lossless down to 0 for one we cannot name.
/// A DTS track is only as good as its profile: DTS-HD MA is lossless, HRA
/// is not, and the core alone is a lossy 1.5 Mb/s stream.
fn codec_rank(track: &AudioTrack) -> u8 {
    let profile = track.profile.as_deref().unwrap_or("");
    match &track.codec {
        Codec::TrueHd | Codec::Lossless(_) => 5,
        Codec::Dts if profile.contains("MA") => 5,
        Codec::Dts if profile.contains("HRA") || profile.contains("HR") => 4,
        Codec::Dts | Codec::Eac3 => 3,
        Codec::Ac3 => 2,
        Codec::Other(name) if name.is_empty() => 0,
        Codec::Other(_) => 1,
    }
}

/// Whether the track is in French, however the container spells it.
pub fn is_french(track: &AudioTrack) -> bool {
    matches!(iso3(track.language.as_deref()), "fre" | "fra")
}

/// A Québec dub, which the home dub is preferred to: `fr-CA`, or a title
/// that says so.
pub fn is_quebec(track: &AudioTrack) -> bool {
    if region(track.language.as_deref()).as_deref() == Some("CA") {
        return true;
    }
    let Some(title) = &track.title else {
        return false;
    };
    let words = text::words(title);
    ["vfq", "quebecois", "quebec", "canadian", "canadien"]
        .iter()
        .any(|w| text::has_word(&words, w))
}

/// The primary subtag of a language code, lower-cased: `fr-CA` is `fr`.
fn primary(language: Option<&str>) -> String {
    language
        .unwrap_or("")
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// The region of a language code, upper-cased: `fr-CA` is `CA`.
pub fn region(language: Option<&str>) -> Option<String> {
    let code = language?;
    let region = code.split(['-', '_']).nth(1)?.trim();
    (region.len() == 2).then(|| region.to_ascii_uppercase())
}

/// The ISO 639-2 code Matroska wants on a track (`fre`, `eng`), from
/// whatever the source carried (`fr`, `fr-CA`, `fre`). `und` when unknown.
pub fn iso3(language: Option<&str>) -> &'static str {
    let primary = primary(language);
    if let Some((_, iso3)) = TABLE.iter().find(|(two, _)| *two == primary) {
        return iso3;
    }
    // A three-letter code is already one; the table only knows the ones a
    // dub is likely to be in, and an unknown one is passed through.
    match LEAVE_AS_IS.iter().find(|code| **code == primary) {
        Some(code) => code,
        None => "und",
    }
}

/// ISO 639-1 to the ISO 639-2/B code Matroska carries.
const TABLE: [(&str, &str); 27] = [
    ("fr", "fre"),
    ("en", "eng"),
    ("es", "spa"),
    ("de", "ger"),
    ("it", "ita"),
    ("pt", "por"),
    ("nl", "dut"),
    ("ru", "rus"),
    ("ja", "jpn"),
    ("ko", "kor"),
    ("zh", "chi"),
    ("pl", "pol"),
    ("sv", "swe"),
    ("da", "dan"),
    ("no", "nor"),
    ("nb", "nob"),
    ("fi", "fin"),
    ("cs", "cze"),
    ("hu", "hun"),
    ("el", "gre"),
    ("tr", "tur"),
    ("ar", "ara"),
    ("he", "heb"),
    ("hi", "hin"),
    ("th", "tha"),
    ("uk", "ukr"),
    ("ro", "rum"),
];

/// Three-letter codes passed through as they are, both the bibliographic
/// and the terminological form of the ones that have two.
const LEAVE_AS_IS: [&str; 34] = [
    "fre", "fra", "eng", "spa", "ger", "deu", "ita", "por", "dut", "nld", "rus", "jpn", "kor",
    "chi", "zho", "pol", "swe", "dan", "nor", "nob", "fin", "cze", "ces", "hun", "gre", "ell",
    "tur", "ara", "heb", "hin", "tha", "ukr", "rum", "ron",
];

/// The codes of each language that has several: the ISO 639-2 one Matroska
/// carries, the other where there are two, the ISO 639-1 one, and those since
/// withdrawn.
const LANGUAGES: &str = "\
    aar aa, abk ab, afr af, aka ak, alb sqi sq, amh am, ara ar, arg an, arm hye hy, asm as, \
    ava av, ave ae, aym ay, aze az, bak ba, bam bm, baq eus eu, bel be, ben bn, bis bi, \
    bos bs, bre br, bul bg, bur mya my, cat ca, cha ch, che ce, chi zho zh, chu cu, chv cv, \
    cor kw, cos co, cre cr, cze ces cs, dan da, div dv, dut nld nl, dzo dz, eng en, epo eo, \
    est et, ewe ee, fao fo, fij fj, fin fi, fre fra fr, fry fy, ful ff, geo kat ka, \
    ger deu de, gla gd, gle ga, glg gl, glv gv, gre ell el, grn gn, guj gu, hat ht, hau ha, \
    heb he iw, her hz, hin hi, hmo ho, hrv hr scr, hun hu, ibo ig, ice isl is, ido io, iii ii, \
    iku iu, ile ie, ina ia, ind id in, ipk ik, ita it, jav jv jw, jpn ja, kal kl, kan kn, \
    kas ks, kau kr, kaz kk, khm km, kik ki, kin rw, kir ky, kom kv, kon kg, kor ko, kua kj, \
    kur ku, lao lo, lat la, lav lv, lim li, lin ln, lit lt, ltz lb, lub lu, lug lg, \
    mac mkd mk, mah mh, mal ml, mao mri mi, mar mr, may msa ms, mlg mg, mlt mt, mon mn, \
    nau na, nav nv, nbl nr, nde nd, ndo ng, nep ne, nno nn, nob nb, nor no, nya ny, oci oc, \
    oji oj, ori or, orm om, oss os, pan pa, per fas fa, pli pi, pol pl, por pt, pus ps, \
    que qu, roh rm, rum ron ro mol mo, run rn, rus ru, sag sg, san sa, sin si, slo slk sk, \
    slv sl, sme se, smo sm, sna sn, snd sd, som so, sot st, spa es, srd sc, srp sr scc, \
    ssw ss, sun su, swa sw, swe sv, tah ty, tam ta, tat tt, tel te, tgk tg, tgl tl, tha th, \
    tib bod bo, tir ti, ton to, tsn tn, tso ts, tuk tk, tur tr, twi tw, uig ug, ukr uk, \
    urd ur, uzb uz, ven ve, vie vi, vol vo, wel cym cy, wln wa, wol wo, xho xh, yid yi ji, \
    yor yo, zha za, zul zu";

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::probe::Spatial;

    pub(crate) fn track(
        index: u32,
        codec: Codec,
        channels: u32,
        language: &str,
        title: &str,
    ) -> AudioTrack {
        AudioTrack {
            index,
            stream: index,
            codec,
            profile: None,
            channels,
            sample_rate: 48000,
            bit_rate: 640_000,
            language: Some(language.to_string()),
            title: (!title.is_empty()).then(|| title.to_string()),
            default: false,
            start: 0.0,
            side: false,
            spatial: None,
            probe_error: None,
        }
    }

    pub(crate) fn media(audio: Vec<AudioTrack>) -> Media {
        Media {
            path: "/films/Film.mkv".into(),
            duration: 6000.0,
            title: None,
            audio,
            subtitles: 0,
            video: 1,
        }
    }

    fn spatial(mut track: AudioTrack) -> AudioTrack {
        track.spatial = Some(Spatial {
            label: "TrueHD".into(),
            kind: "atmos".into(),
            objects: None,
            fixed: None,
            presentation: None,
            experimental: false,
        });
        track
    }

    #[test]
    fn the_original_is_the_first_track_carrying_a_scene() {
        let media = media(vec![
            track(1, Codec::Ac3, 6, "eng", ""),
            spatial(track(2, Codec::TrueHd, 8, "eng", "")),
            spatial(track(3, Codec::Eac3, 6, "eng", "")),
        ]);
        assert_eq!(original(&media).unwrap().index, 2);
    }

    #[test]
    fn the_home_dub_beats_the_quebec_one_whatever_the_container_order() {
        let media = media(vec![
            spatial(track(1, Codec::TrueHd, 8, "eng", "English Atmos")),
            track(2, Codec::Ac3, 6, "fre", "VFQ AC-3 5.1"),
            track(3, Codec::Eac3, 8, "fre", "VFF DD+ 7.1"),
        ]);
        assert_eq!(dub(&media).unwrap().index, 3);
    }

    #[test]
    fn an_audio_description_is_never_the_dub() {
        let mut ad = track(2, Codec::Eac3, 8, "fre", "Audiodescription");
        ad.side = true;
        let media = media(vec![
            spatial(track(1, Codec::TrueHd, 8, "eng", "")),
            ad,
            track(3, Codec::Ac3, 6, "fre", "VFF"),
        ]);
        assert_eq!(dub(&media).unwrap().index, 3);
    }

    #[test]
    fn french_is_preferred_to_a_better_track_in_another_language() {
        let media = media(vec![
            spatial(track(1, Codec::TrueHd, 8, "eng", "")),
            track(2, Codec::Eac3, 8, "ger", "German 7.1"),
            track(3, Codec::Ac3, 6, "fre", "French 5.1"),
        ]);
        assert_eq!(dub(&media).unwrap().index, 3);
    }

    #[test]
    fn without_french_the_best_of_the_rest_is_taken() {
        let media = media(vec![
            spatial(track(1, Codec::TrueHd, 8, "eng", "")),
            track(2, Codec::Ac3, 6, "ger", ""),
            track(3, Codec::Eac3, 6, "spa", ""),
        ]);
        assert_eq!(dub(&media).unwrap().index, 3);
    }

    /// The usual dub is not named; another is by the first of its language,
    /// its title and its number that no other track has.
    #[test]
    fn a_dub_that_is_not_the_usual_one_is_named() {
        let film = media(vec![
            spatial(track(1, Codec::TrueHd, 8, "eng", "")),
            track(2, Codec::Eac3, 8, "fre", "VFF DD+ 7.1"),
            track(
                3,
                Codec::Ac3,
                6,
                "fre",
                "VFQ (Québécois), AC-3 5.1 @ 448 kb/s, stéréo",
            ),
            track(4, Codec::Ac3, 6, "fr-CA", ""),
            track(5, Codec::Ac3, 6, "en", "Commentary"),
            track(6, Codec::Ac3, 2, "ger", "Kino"),
            track(7, Codec::Ac3, 2, "ger", "KINO"),
            track(8, Codec::Ac3, 2, "ger", "eng"),
            track(9, Codec::Ac3, 2, "und", "日本語"),
            track(10, Codec::Ac3, 2, "vie", ""),
            track(11, Codec::Ac3, 2, "", ""),
        ]);
        let named: Vec<_> = film.audio[1..]
            .iter()
            .map(|t| dub_part(&film, t).unwrap_or_default())
            .collect();
        assert_eq!(
            named,
            [
                "",
                "dub-vfq_quebecois_ac_3_5_1_448_kb_s",
                "dub-fre_ca",
                "dub-eng",
                "dub-track-6",
                "dub-track-7",
                "dub-track-8",
                "dub-track-9",
                "dub-vie",
                "dub-track-11"
            ]
        );
    }

    /// Two codes of one language are one language: the title tells the dubs
    /// apart, and the region still does.
    #[test]
    fn a_language_is_the_same_under_each_of_its_codes() {
        let named = |language: &str, title: &str, other: &str| {
            let film = media(vec![
                track(1, Codec::Eac3, 8, "fre", "VFF"),
                track(2, Codec::Ac3, 6, other, ""),
                track(3, Codec::Ac3, 6, language, title),
            ]);
            dub_part(&film, &film.audio[2]).unwrap()
        };
        assert_eq!(named("fra", "VFQ", "eng"), "dub-vfq");
        assert_eq!(named("fra-CA", "VFQ", "eng"), "dub-fre_ca");
        assert_eq!(named("fra-CA", "VFQ", "fr-CA"), "dub-vfq");
        assert_eq!(named("vi", "Kino", "vie"), "dub-kino");
        assert_eq!(named("vi", "Kino", "eng"), "dub-vie");
        for codes in languages() {
            assert!(codes.len() > 1 && codes[0].len() == 3, "{codes:?}");
            for a in &codes {
                for b in &codes {
                    assert_eq!(named(a, "Kino", b), "dub-kino", "{a} {b}");
                }
                if codes[0] != "fre" {
                    assert_eq!(named(a, "Kino", "fre"), format!("dub-{}", codes[0]));
                }
            }
        }
        // No code under two languages, and Matroska's is the one `iso3` gives.
        let all: Vec<_> = languages().flatten().collect();
        let once: std::collections::BTreeSet<_> = all.iter().collect();
        assert_eq!(once.len(), all.len());
        for (two, three) in TABLE {
            let mut known = languages();
            assert!(known.any(|l| l[0] == three && l.contains(&two)), "{two}");
        }
    }

    #[test]
    fn a_lossless_dts_outranks_a_lossy_one_at_equal_channels() {
        let mut ma = track(2, Codec::Dts, 6, "fre", "VFF DTS-HD MA");
        ma.profile = Some("DTS-HD MA".into());
        let mut core = track(3, Codec::Dts, 6, "fre", "VFF DTS");
        core.profile = Some("DTS".into());
        core.bit_rate = 1_509_000;
        let media = media(vec![
            spatial(track(1, Codec::TrueHd, 8, "eng", "")),
            core,
            ma,
        ]);
        assert_eq!(dub(&media).unwrap().index, 2);
    }

    #[test]
    fn matroska_codes_come_out_of_whatever_the_source_carried() {
        assert_eq!(iso3(Some("fr")), "fre");
        assert_eq!(iso3(Some("fr-CA")), "fre");
        assert_eq!(iso3(Some("fra")), "fra");
        assert_eq!(iso3(Some("chi")), "chi");
        assert_eq!(iso3(Some("klingon")), "und");
        assert_eq!(iso3(None), "und");
    }

    #[test]
    fn a_quebec_dub_is_known_by_its_region_or_its_title() {
        assert!(is_quebec(&track(1, Codec::Ac3, 6, "fr-CA", "")));
        assert!(is_quebec(&track(1, Codec::Ac3, 6, "fre", "VFQ")));
        assert!(is_quebec(&track(1, Codec::Ac3, 6, "fre", "Québécois")));
        assert!(!is_quebec(&track(1, Codec::Ac3, 6, "fre", "VFF")));
    }
}
