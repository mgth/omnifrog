# omnifrog

omnifrog re-voices a spatial-audio film with the dialogue of its dubbed track. Open its window,
choose a film, press *Start* (see [Getting started](#getting-started)); or, from a command line,
one command, a film in, a track out:

```
omnifrog dub film.mkv                 # picks the original and the dubbed track, writes film.Omnifrog-<vo>-<vf>-hz.mka
omnifrog dub film.mkv --vo 2 --vf 1 --mkv
```

What it does, in order: `ffmpeg | harletty` decodes the original (TrueHD Atmos, E-AC-3 JOC, DTS:X,
Auro-3D) into one mono WAV per element and splits the dubbed track into channels; a separation model
removes the dialogue from every element of the original — beginning while the extraction is still
writing them — and another extracts it from every channel of the dub (by default Gabox's Mel-Band Fullness V3 for the original, Kim's Mel-Band FT2 Bleedless
for the dub); the music and effects the dubbed voices still carry — the original's, a few tens of
milliseconds late, heard as an echo — are cancelled and the voices put on the original's clock; they
are levelled to the original's dialogue (BS.1770), placed as static objects, and the scene is encoded as TrueHD Atmos by harlettizer (the original's elements kept as
they are, the voices panned onto them) or by Dee — or as IAMF by harlettizer, the voices panned
onto the objects the same way or put on the bed, or as its E-AC-3 with joint object coding or its
DTS:X — or as several of them in the same run, a track each; mkvmerge writes the `.mka` or the full `.mkv`,
with the models and every parameter of the job as Matroska tags of the track.

## Processing several files

Choose several files together or drop them on the window. The displayed
track choices apply to the first file. Each later file uses automatic
track selection. In the CLI, explicit track numbers apply to every file.

```sh
omnifrog dub first.mkv second.mkv --encoder hz --hz-opts "--presentations --gpu hip"
```

Jobs run in order with separate outputs, logs and resume points. The CLI
prints the output paths of each success, one a line. Use distinct names for the work
directories. An error stops the series, as does a file whose encoder is
missing, before any work on that file. Earlier outputs remain available.

For GPU encoding with the hz encoder, encodes that follow one another,
as when a series resumes files that were already separated, share one
process of a compatible harlettizer, which can reuse its device buffers.
It is closed before a file is separated, so that the two never hold the
GPU together. Older versions still run once per file. A single input uses
the usual command. The other encoders keep their existing execution paths,
in a run that names several too: only its hz stream comes from the shared
process.

## Getting started

1. **Install it**: on Arch the AUR's `omnifrog`, on another Linux the AppImage of a release, on
   Windows the installer of a release (see [Linux](#linux) and [Windows](#windows)). None of them ships
   Python or the tools a run drives: ffmpeg, mkvmerge, harletty and an encoder (see
   [Requirements](#requirements)).
2. **Open Omnifrog**: its menu entry or Start-menu shortcut, the AppImage run as it is, or
   `omnifrog-gui`.
3. **Setup.** On a machine that is not ready the window opens on this tab. It names the graphics
   card, lists what is installed and what is missing, with where to get a missing tool and a
   *Choose…* for one that is not on `PATH`. *Set up automatically* builds the Python
   environment for the card and downloads the two separation models.
4. **Film.** *Choose films…*, or drop one on the window: the original and the dubbed track are
   preselected. Choose the formats and the output, then *Start*, always in view at the bottom. The
   run shows its six steps and the time left; *Stop* ends it, and the next run of the same film
   picks up at the step it was in. Once it is done, *Show in folder* opens where the track went.

The same from a command line is `omnifrog doctor`, `omnifrog setup` and `omnifrog dub film.mkv`,
see [Commands](#commands).

## The window

`omnifrog-gui` (crate `crates/gui`, egui) does what the command line does, for someone who
would rather not type it:

- **Setup.** It names the graphics card torch will use and its memory (`nvidia-smi`, the AMD
  driver's sysfs on Linux, the machine's memory on Apple silicon), and the inference settings that
  suit it: the largest pymss block the memory holds (600 s is about 15 GB), one window per batch,
  MSST below 4 GB. *Set up automatically* writes those settings (unless the configuration
  already has its own), builds the Python environment for that device (the same as `setup`) and
  downloads the two models. It lists what `doctor` lists — what is missing first, what was found
  folded on one line — with a *Choose…* for every tool and where to get a missing one, the two
  models, and the work and model folders. A first launch on a machine that is not ready opens on
  this tab. A missing encoder does not hold *Start* back: only a run that has a stream to make
  with it is refused, before anything of it starts.
- **Film.** Choose or drop a file: its audio tracks, the original and the dub preselected as
  `dub` would take them (a scene only as the original, a channel track only as the dub); `.mka`
  or `.mkv`, a trial of a passage, the formats (TrueHD by harlettizer or by Dee, E-AC-3
  with joint object coding, DTS:X, IAMF — the voices panned onto the objects or on the bed, or a
  track of each): a switch each, and the run writes a track for every one that is on; kept in the
  configuration, as `encoder`. Each format that is on says under its name what it is set to (its
  bitrate, its codecs, what it runs on), and unfolds its settings with a click. A control there
  writes its option into the format's own `…_opts`; *Options*, folded at the end of the settings,
  shows them and takes any other. An option no control shows is counted under the format's name,
  and one given by omnifrog already (`--joc`, `--overlay`, `--out`) is said there. So is what
  harlettizer has against them, in its own words, whole among the settings: the one installed is
  [asked](#options-harlettizer-refuses).
  Then the voices' offset, the duplicates, where the track goes, start over.
  `omnifrog-gui FILM.mkv` opens with it.
- **Progress.** The six steps, each with the time it took once it is done (those an earlier run did
  are marked as such, with the time that run recorded), the current step's bar with an estimate of
  the time left, a bar of its own for a step already under way beside it (the separation of the
  original during the extraction, also marked as under way in the steps), the whole run's bar
  weighted by what each step costs, the elapsed time and the log. The times are the worker's: a
  window that was not on screen when the run ended still shows how long the run took, not how long
  it was left unwatched. *Stop* ends the run with everything it started; the next run of the same
  film picks up at the step it was in.

The window follows the system's light or dark theme; on Linux it asks the desktop portal, and is
dark where there is none. Its text is Adwaita Sans, cut down to the Latin, Greek and Cyrillic
letters (SIL Open Font License, in `crates/gui/assets/fonts`), and its icons are Phosphor's (MIT),
from the `egui-phosphor` crate; both notices are in the window, under *Licenses* at the bottom of
the Setup tab.

The long work — the setup, the downloads, a run — is done by a second copy of the program
(`omnifrog-gui --worker`, one JSON request on its standard input, one reply per line on its
standard output: the core's progress events, then how it ended). The window reads the
configuration, the checks, the device and a film's tracks from `omnifrog-core` directly. The
worker leads a process group on Unix and sits in a job object on Windows, so *Stop*, closing the
window or the window crashing ends pip, ffmpeg, harletty, the inference worker and the encoder
with it. On Linux the worker is started through `/proc/self/exe`, so a window outlives a
rebuild of its binary: the worker is the window's own build, never a newer one. It needs Rust
1.95 (egui 0.36); `rust-toolchain.toml` pins 1.100.1.

## Status

`dub` runs the whole pipeline — reading a file's tracks, choosing the two,
decoding the original into a master set while the dub is split into channels, lifting the dialogue
out of both, levelling one against the other, writing the re-voiced master set, encoding it with
harlettizer or Dee, and writing the `.mka` (or the full `.mkv`) with the job in its tags. The window
does the same, see [The window](#the-window). What is left is Windows: built and tested under
Wine, not yet on a real Windows machine.

Checked on two films, one DTS:X 7.1.4+5 (8 bed and 9 objects) and one TrueHD Atmos (11 objects),
elements and dub channels alike. In the loudness, a bed's surround channels are weighted as
BS.1770 says rather than as front (see `crates/core/src/separate.rs`).

With harlettizer the voices are *overlaid*: the original's elements are kept as they are and the
voices panned onto them, which needs the original to fit a TrueHD stream's sixteen elements. A
DTS:X 7.1.4 with five objects is seventeen; for it the run stops right after the extraction and
says to use Dee, which re-clusters the whole scene. A harlettizer that has `--mono-prefix` reads
the master's waveforms where they are; one that has not is handed an interleaved CAF, some twenty
gigabytes a film, deleted once the stream is written.

harlettizer computes on the processor unless `--gpu hip` (AMD) or `--gpu cuda` (NVIDIA) is among the
options of its TrueHD, E-AC-3 or DTS:X. A mode takes a harlettizer built with it and a card of that
make in the machine that runs omnifrog, which does every encode: other machines only separate. The
window offers the modes that work; one set in the configuration that does not is shown as not
available, with why, and is left for you to change. `omnifrog doctor` says so too, and a run is
refused before it starts rather than after the separation, unless it keeps every stream such a mode
is for. What is looked for is a card, not that it computes: whether an AMD card is of the generation
harlettizer was built for, say, is only known once it encodes.

harlettizer judges the overlay as it writes it: how far each voice ends up from its place, how much
of it one element holds, at what level it comes out. A voice the original has nothing near — a
surround of the dub, on an original whose objects are all elsewhere — goes past those bounds, and
harlettizer refuses the stream it has just written. omnifrog keeps it: **the track is always
written**, with a warning, in red, of which bounds it is past and of each passage to listen to, with
how far past its limit it goes:

```
warning: TrueHD Atmos by harlettizer: written, with voices outside harlettizer's bounds
  Rss stayed more than 30° from where it asked to be for 3.4 s without a break
  1:24:44.6 – 1:24:48.9  Rss, Lss: 62° off its place, 32° past the limit of 30°
```

The voices heard from elsewhere come first, then the other bounds, each in the film's order.
Passages under a second are counted and not listed. The warning is in the run's log too, beside the
track, and a later run that keeps the stream gives it again. Only a refusal is kept this way: an
encoder that fails for anything else as well, `--strict-presentations` included, fails the run. The
list takes a harlettizer that has `--overlay-passages`; one that has not says only how
much of the film is past a bound. A bound declined in the options (`--overlay-cost 0`) is not judged
and warns of nothing. Dee, which re-clusters the whole scene, has no such bounds.

`--encoder iamf` and `--encoder iamf-bed` write [IAMF](https://aomediacodec.github.io/iamf/) instead
of TrueHD — the open format browsers and televisions decode — with `harlettizer iamf`, straight into
an `.mka` of one `A_IAMF` track that the remux takes as it takes a TrueHD stream. Nothing in either
goes through TrueHD: harlettizer reads the re-voiced master set and codes it as IAMF v2.0 objects,
with no bound of sixteen elements. The two differ in what becomes of the voices, K of them being the
voices the master step appended:

- **`iamf`** — strictly the TrueHD overlay's scene: the same objects, the voices projected onto them
  the same way, under the same guards (`--overlay-cost`, `--overlay-drift`, …, with the same
  defaults), the elements a voice is mixed into rounded to the original's depth as `hz` rounds them
  (`--fold-depth`, unless `iamf_opts` gives it). Past one of them the track is kept with a warning,
  as `hz`'s is. Written as `3.master/vf.mka`, the track named `IAMF Français`, the output
  `<film>.Omnifrog-<model codes>-iamf.mka`.

  ```
  harlettizer iamf <job>/3.master/vf.atmos --objects --overlay K --out <job>/3.master/vf.mka --progress [--mono-prefix <job>/3.master/wave] [--fold-depth BITS] <iamf_opts>
  ```

- **`iamf-bed`** — the voices on the fixed bed, the original's other objects independent. Written
  as `3.master/vf-bed.mka`, the track named `IAMF Français (voices on the bed)`, the output
  `<film>.Omnifrog-<model codes>-iamf-bed.mka` — beside the other, not over it.
  The old spelling `iamf-lit` still works in commands and configuration files.
  Resuming a completed job with the old name remuxes the saved stream under
  the new name and leaves the old file in place.

  ```
  harlettizer iamf <job>/3.master/vf.atmos --objects --voices-to-bed K --out <job>/3.master/vf-bed.mka --progress [--mono-prefix <job>/3.master/wave] <iamf_opts>
  ```

`iamf_codec` (or `--iamf-codec`) says what either is coded with: `flac`, lossless, at `iamf_bits` or
the original's depth; `opus`, lossy, at `iamf_bitrate` kbit/s a channel; or both, `[flac, opus]`
(`--iamf-codec flac,opus`), a track of each from the one run. The Opus stream is
`3.master/vf-opus.mka` (`vf-bed-opus.mka`), its output `…-iamf-opus64.mka`, and with both in one film
the tracks are named `IAMF Français (FLAC)` and `IAMF Français (Opus)`.

Both take `iamf_opts` (or `--iamf-opts "…"` on `dub`) as it is, after their own flags: `--codec
flac|lpcm|opus` (FLAC by default, lossless), `--bitrate <kbit/s a channel>` for Opus, `--bits 16|24`,
and for `iamf` the overlay's guards. A codec, a bitrate or a depth given there takes the place of the
settings above, and there is then one track, whose files and tags say what it is
really coded with; a bitrate alone is Opus's. With both codecs, each is handed what it takes: `--opus-batch`
goes to the Opus alone, and a `--frame-size` Opus has not (it has 480, 960, 1920 and 2880) to the
FLAC alone. Few decoders read IAMF v2.0 objects yet. Each needs a harlettizer
whose `iamf` writes Matroska and has its flag (`--overlay`, `--voices-to-bed`); one that has not is
refused before the run starts, and `doctor` says which modes the configured one has. The track's
`OMNIFROG_MANIFEST` records the mode as its `encoder`. Changing the encoder — from one IAMF mode to
the other too — or its options redoes the encode and the remux only; the options of an encoder not
in use change nothing.

### E-AC-3 with joint object coding, and DTS:X

Two more encoders of harlettizer's write the formats a player meets most often after TrueHD. Neither
is an overlay: each reads the re-voiced master set — the original's elements and the voices, objects
among the others — and makes of the whole scene what its format carries. So neither asks the
original to fit sixteen elements, and neither keeps the original's stream untouched.

- **`joc`** (also spelled `eac3-joc`, `ac3-joc`) — E-AC-3 with joint object coding, the lossy Atmos
  of streaming services: a 5.1 core any decoder plays, and beside it the scene's elements as
  objects, fifteen at most — a master with more has them folded into fifteen by harlettizer's
  clustering. Its options are `joc_opts` (or `--joc-opts "…"` on `dub`), `--bitrate 768` in a fresh
  configuration: `--bitrate` up to 1024, `--dialnorm`. Written as `3.master/vf.ec3`, the track
  named `Atmos Français (E-AC-3)`, the output `<film>.Omnifrog-<model codes>-joc.mka`. As every
  AC-3 stream does, it plays 256 samples behind its source, 5 ms, and its objects 577 more.

  ```
  harlettizer ac3 <job>/3.master/vf.atmos --eac3 --joc --out <job>/3.master/vf.ec3 --progress [--mono-prefix <job>/3.master/wave] <joc_opts>
  ```

- **`dtsx`** (also `dts-x`, `dts`) — DTS-HD Master Audio with the DTS:X extension's standard
  profile: the scene rendered to a fixed 7.1.4 and coded losslessly beside a 5.1 core. Channels,
  not objects: the voices are where the master puts them, mixed into the speakers. harlettizer's
  stream is checked through two decoders and not yet through a receiver's own. Its options are
  `dts_opts` (or `--dts-opts "…"`), empty by default; `--layout 7.1` or `5.1` there writes DTS-HD
  Master Audio without the extension, and the track is then named `DTS-HD MA Français` and its
  output `…-dts-71.mka` or `…-dts-51.mka`. Written as `3.master/vf-dts.mka`, the track named `DTS:X Français`, the output
  `<film>.Omnifrog-<model codes>-dtsx.mka`.

  ```
  harlettizer dts <job>/3.master/vf.atmos --out <job>/3.master/vf-dts.mka --progress [--mono-prefix <job>/3.master/wave] <dts_opts>
  ```

These settings are in the output's name when they are not the usual ones, so a second try is written
beside the first, not over it: `joc` at a rate other than 768, `…-joc-640.mka` (without a `--bitrate`
harlettizer codes 448, and the output is `…-joc-448.mka`); `dtsx` in another layout or at 16 bits,
`…-dts-51-16bit.mka`; Dee with `dee_elements` chosen, `…-dee-14.mka`. A track an earlier version
wrote as `…-dts.mka`, or as `…-dee.mka` with its elements chosen, stays as it is, and the next run
writes its own under the new name — but for one: a `…-dee.mka` made with its elements chosen has the
name of the automatic count. No other option of an encoder's is in the name: what becomes of a
track made with another is [below](#a-track-already-there).

Each needs a harlettizer that has the command (`ac3` with `--joc`, `dts`); one that has not is
refused before the run starts, and `doctor` says which it found. Auro-3D is not among them:
harlettizer has no encoder for it.

### Several formats from one run

`--encoder` takes a list, and so does `encoder` in the configuration: `--encoder hz,iamf`,
`encoder: [hz, iamf]`. The film is extracted, separated and re-voiced once, and the encode step
then makes a stream with each encoder, one after the other, from the same master set — a TrueHD
Atmos track and an IAMF one of the same scene, without the hours of separation a second run would
spend again once the job's directory is gone. Any encoders go together, each named once:
`hz,dee`, `hz,joc,dtsx`, `iamf,iamf-bed`, all six.

- **`.mka`** — one file for each track, under the name a run with that encoder alone gives it:
  `<film>.Omnifrog-<model codes>-hz.mka` and `<film>.Omnifrog-<model codes>-iamf.mka`, each with
  the run's log beside it.
- **`--mkv`** — the whole film written once, with every new track in it, in the encoders' order
  after the picture and the first of them the default track:
  `<film>.Omnifrog-<model codes>-hz+iamf.mkv`. When both TrueHD encoders are named their tracks
  say which is which (`Atmos Français (harlettizer)`, `Atmos Français (Dee)`).

Each track carries the tags of its own encoder: its `OMNIFROG_MANIFEST` names that one as
`encoder`, with its options and what it reported, exactly as a run with it alone would. The streams
sit side by side in `3.master/` (`vf.thd`, `vf-dee.thd`, `vf.ec3`, `vf-dts.mka`, `vf.mka`,
`vf-bed.mka`), and each is
recorded as soon as it is written: a run that fails at the second encoder, or is stopped during it,
keeps the first, and the next run encodes only what is missing. The encoders after one that fails
are not tried: the run stops there, as a run with that one alone does. In
the same way, asking a kept job (`keep_work: true`) for one more format encodes that one alone, and
changing the options of one encoder leaves the other's stream as it is.

## Commands

```
omnifrog doctor                       what is installed and what is missing
omnifrog setup [--gpu auto|cuda|rocm|mps|cpu] [--python PATH] [--force]
                                         builds the Python environment (torch + MSST) this program runs its inference in
omnifrog models list                  the catalogue, with what is on disk
omnifrog models use --vo KEY --vf KEY the two models a run uses
omnifrog models fetch [KEY…]          download (default: the two selected)
omnifrog models add FILE.yaml         add or override catalogue entries
omnifrog config                       the effective configuration and where it is
omnifrog probe FILE                   the audio tracks, and which two a run would take
omnifrog bench-vram ELEMENT.wav       device memory and time of the separation under several settings
omnifrog remotes                      whether each machine of `remotes` can take separation passes
omnifrog dub FILE [--vo N] [--vf N] [--mkv] [--encoder hz|dee|joc|dtsx|iamf|iamf-bed[,…]] [--seconds N]
                     [--start TIME] [--gain-db X] [--hz-opts "…"] [--joc-opts "…"] [--dts-opts "…"] [--iamf-opts "…"]
                     [--iamf-codec flac|opus|flac,opus] [--iamf-bitrate N] [--iamf-bits source|16|24] [--dee-elements 12|14|16]
                     [--pairs LIST] [--no-cancel-duplicates]
                     [--out DIR] [--work DIR] [--restart] [--replace] [--json]
                                         re-voice a film
```

`--vo` and `--vf` count the audio tracks from 1, as `probe` prints them. Left out, the original is
the first track carrying a scene and the dub is the best French one: never a side track (audio
description, commentary, hearing-impaired), the home dub before the Québec one, then more channels,
a better codec, a higher bit rate, and the container's order to break a tie.

A dub that is not that one is in the track's name after `dub-`, so that the two stand side by side:
its language, `…-hz-dub-eng.mka`; its title when another track has the language too,
`…-hz-dub-vfq.mka`, `_` between its words; its number when the title says no more,
`…-hz-dub-track-3.mka`. A track made before from such a dub keeps the name it has, which is the
usual dub's.

The track is written beside the film unless `--out DIR` says otherwise, as
`<film>.Omnifrog-<model codes>-<hz|dee|joc|dtsx|iamf|iamf-bed>.mka`, some with a
setting after it ([above](#e-ac-3-with-joint-object-coding-and-dtsx)): one dotted segment after the film's name, so
everything before the last dot is still the film. It carries, as tags of the track,
`OMNIFROG_DATE`, `OMNIFROG_MODELS`, `OMNIFROG_MANIFEST` (the job's parameters and measurements,
without a path or a host name from the machines that made it: a path given in an encoder's options
is there as its file name alone; `made_with` gives the elements each set of model settings, batch
size included, was used on, by whichever run made them) and `OMNIFROG_TOOL`. `--mkv` writes the whole film instead: the source's picture, subtitles, chapters and
attachments, the new track (default), the original, and the dub as it was. With several encoders
there is an `.mka` for each, or all their tracks in the one `.mkv` ([above](#several-formats-from-one-run)). A source whose audio
starts after its picture — a disc remux can start it two seconds in — has the new track shifted by
the same amount, so it plays where the original does.

`--seconds N` reads N seconds of the film, from `--start TIME` if it is given (seconds or
`h:mm:ss`): a trial, to listen to before the whole film. `--start TIME` alone is a trial too, to the
end of the film; `--start 0` alone is the whole film, and writes its track. The passage is at the end of its name,
`…-hz-trial-300s.mka`, `…-hz-trial-300s-from-1h02m03.mka` (a fraction of a second after a `_`:
`…-from-1h02m03_5.mka`), so it is written beside the film's track and the trials of other passages,
never over them. Where that makes the name too long for a file, the film's part of it is cut and
ends with `~` and a hash. Earlier versions gave a trial the film's own name: such a file is not
renamed nor deleted, and a run of the whole film finds it [already there](#a-track-already-there).

A run is a job: one directory per film under the working directory, `<film>.omnifrog`, and a second
one for its trials, `<film>.omnifrog-trial`. A trial neither reads nor changes what the film's run
left, nor the other way round, and each resumes where it stopped. The trials of a film share theirs:
another passage starts it over. Each directory takes its own room, and is removed at the end of its
own run, or kept with `keep_work: true`; one whose run was stopped stays until that run is finished
or it is deleted by hand. A directory holds

- `1.extract/` — the master set `vo.atmos` and its metadata, one `vo_<id>.wav` per waveform of the
  original, one `vf_<channel>.wav` per channel of the dub;
- `2.separate/` — `sons_<id>.wav` (an element of the original without its dialogue, rounded to the
  depth the original was mastered at: the separation fills all 24 bits, and a lossless coder would
  carry every one),
  `voixvo_<id>.wav` (the dialogue taken out of it, kept to be measured), `voix_<channel>.wav` (the
  dialogue of one of the dub's channels), `_made_element.json` and `_made_channel.json`, what each
  was separated with, and `voices.txt`, the report the placement was decided on;
- `3.master/` — the re-voiced master set `vf.atmos` and its metadata (the original's, with one
  static object per voice), `voice_<id>.wav` (each voice at its level, its duplicates cancelled), the stream `vf.thd`
  (`vf-dee.thd` from Dee, `vf.ec3` for E-AC-3, `vf-dts.mka` for DTS:X, `vf.mka` for IAMF, `vf-bed.mka` with the voices on the bed), and the encoder's log with the exact command at its head;
- `manifest.json`, and `omnifrog.log`: every line the runs reported, each timed from the run's
  start, with a line for each step's time once it ends (`2/6 dialogue out of the original took
  12:53`); a resumed run is added to the same file, and starts with what the steps before it took.

Once the track is written its log is copied beside it, under the same name with `.log` (who made
each pass, how long each step took, what the decoder read), and the job's directory is removed — it
is tens of gigabytes a film — unless `keep_work: true`, which keeps it for another encoder or
another container without separating again. A run that stops leaves its log in the job's directory.

Running the same film again picks up where the last one stopped, and a parameter that changed sends
it back to the earliest step that parameter decides — another model does not re-extract the film,
another track does. Inside a step the resume is per element: an interruption costs the one element
that was in flight, never the ones already done. `--restart` starts over, but for
the stems it finds of the same model and track.

### Options harlettizer refuses

No list of harlettizer's options is kept in omnifrog. Before anything of a run starts, from the
window or from the command line, the harlettizer that is installed is handed the options of each
track to encode, with the command of the run and a master that does not exist: it refuses them or
stops at the master, in a fraction of a second, and what it could write goes to a temporary
directory. A refusal stops the run there, with harlettizer's own message. An encoder that does not
answer within five seconds, or whose answer is neither, is said in a warning, and the run goes on.

What harlettizer checks once it has read the master is only found out at the encode: a `--drc` out of
the stream's range, a `--bitrate` too low for an E-AC-3. The run then fails, and says where what it
separated is kept: run the film again with other options, and without starting over (`--restart`),
and it starts at the encode.

The models are stereo and the elements mono: by default each element is separated alone, written on
both sides. `--pairs` (or `pairs:` in the configuration) hands the model two at once, which halves
the passes and, where both carry the same voice, leaves less of it in the music and effects:

- `original` — the original's elements two by two, spatial neighbours round the room, starting at
  the most central one and its nearer neighbour (the dialogue is usually there; nothing is
  detected, the order alone decides); an odd one out is alone;
- `dub` — the dub's channels left with right (L+R, Lss+Rss, Lrs+Rrs), the centre alone;
- `centre` — `dub`, and the centre separated twice, beside L and beside R, the two averaged; L and R
  come out of those same passes, so it costs no pass;
- `all`, `none`.

Changing it sends the run back to the separation it changes. Measured: a whole film went from
4 h 38 to 1 h 38 with every switch on and the overlap below.

A model's `overlap` in the catalogue replaces its published config's `inference.num_overlap`: the
model sees the audio through overlapping windows and computes every sample that many times, so the
time is proportional to it. Both HyperACE v2 are published at 4 and run at 2, which halves them for
an output 26 to 42 dB below the signal of the one at 4. Kim FT2 Bleedless, the default dub model, is published
at 8 and runs at 2. Under pymss the windows overlap by its own share instead, and the catalogue's
`overlap` only counts at `overlap: 0` (MSST's step) or when the worker falls back to MSST.

**Duplicates.** A voice model leaves part of the dub's own music and effects in the voices it
extracts, and the dub's music and effects are the original's, played again a few tens of
milliseconds later: under the new mix a sharp noise sounds twice. One 2 h 43 film had 165 of them,
heard as an echo or a double attack. By default (`cancel_duplicates: true`,
`--no-cancel-duplicates` for one run, `--cancel-duplicates` to force it) the master step:

- puts the dub's voices on the original's clock — the two tracks are decoded from their own first
  sample, and in the container they need not start together (78 ms apart on that film);
- maps the dubbing's own offset along the film (the dub's mix against the original's, 20 s windows
  every 5 s, ±150 ms; it moves by plateaus, 42 to 90 ms on that film), with the leaks of the
  voices and the attacks that have a twin in the music and effects at their own offset;
- takes out of each voice what is coherent with the original's music and effects at that offset
  (STFT, a local complex gain per 3 frames × 5 bins, weighted by the coherence, never more than the
  voice itself); speech, which does not look like the music and effects, stays.

Neither half goes without the other: moved alone, the voices leave the dubbing's 6 to 36 ms, a comb
filter, which sounds metallic. The report — offset, plateaus, attacks, dB taken out per channel —
is in the progress and in the manifest. Switching it redoes the master step, the encode and the
remux, never a separation. See `crates/core/src/duplicates.rs`.

The separation takes the GPU, and only one run may have it: a lock is taken in the working
directory while a model is loaded, and a second run is told to wait rather than allowed to try. A
take waits a quarter of a second before it refuses: a lock let go can look held for an instant, while
a child the run is starting still has a copy of its file.
During the extraction a run has two workers on a machine, one per model, which share the lock and
never separate at the same time (below). Other machines' GPUs can take passes beside it: see
[Other machines](#other-machines).

**Early inference and digital silence.** With pymss 2.4.2 (or 2.1.6) on CUDA or ROCm, the default
Gabox Fullness V3 and Kim FT2 Bleedless checkpoints support a faster path at 25% overlap,
batch size one, without TTA or normalization. During extraction each machine can start up to
six original elements at about half a block (at most 300 model seconds each, about 1.2 GiB
of host memory in total). The worker keeps only the interior samples whose model windows
are complete. It restarts on the same window grid and discards the reflected edge. The first
block still has the same length and the fades stay in place. The log shows these requests as
`primed`. For short blocks the worker waits for the full input as before.

For a single input, long runs of all-zero float bits can share the model's output for
repeated interior hops. Two guard hops at each end preserve the context of neighboring
windows. A single nonzero bit excludes its hop. Pairs keep both channels throughout.
To check the worker in its Python environment, run `python py/test_windows.py`.

**During the extraction.** The extraction reads the whole container and is bound by the disk — a
quarter of an hour for a film — and the GPUs would wait through it. Under pymss every machine that
is ready, this one and each of the [other machines](#other-machines), separates the original's
elements as the decoder writes them, a block (`inference.block_seconds`) at a time. They take the
elements from one line, in order, one each at first, then another after each prefix or
block, during about the first two blocks of film — so each ends up with about as many as it keeps
up with, a faster one more. Each serves its own, the first with a block ready first. The disk
reads the container at its own pace, so the film comes faster where the picture is light, and the
element served last falls behind first: a machine with one two blocks behind is watched over
rounds of as many blocks as it follows elements, and lets the last of its own go only after two
rounds in a row that did not shrink what it has left to separate (one round for the next, once it
let one go) — a burst it catches up on loses nothing, and it never lets one go a block — and only
one less than half made, which costs less made again whole than finished after the extraction;
unless it already has more left than a whole element and another machine could take it. What is let go is separated whole after the
extraction, like the elements nobody followed. Every block a machine asks for, what it took (a
remote's transfers, the worker, folding the stems in), every stretch with nothing to do and what it
waited for, and every round watched go to the run's log, as `follow, …` lines. A remote is sent
what each of its elements gained before every block. The preceding return and its local
write can run while the GPU computes the next block. For a single input the worker folds
the two sides after the fade. A 600 s model block takes about 80 MB out and 212 MB back for
an original element, or 106 MB back for a dub channel (voice only). How many each keeps depends on its GPU against the disk; by the times of a
card that separates an element of a whole film in 107 s, a remote that does it in 128 s and an
extraction of 15 minutes, this machine keeps about seven of thirteen and the remote about six (an
estimate), and steps 1 to 3 go from about 35 minutes to about 24. When the decode ends, a followed
element needs its last block or two: each machine finishes its own first, with the same worker —
the model is loaded once for both steps — then takes what is left in line. A remote still on a
block a minute after the decode ended is let go, and what it followed is made whole; after handoff
a remote that stops making progress can be backed up locally. An element is cut into blocks by its length alone, so the fades fall in the same places.
Different batch sizes on the two machines may slightly change sample values.
A remote alternates two block directories. An element without its dialogue waits in float until
the depth the original was mastered at is known. A decode that fails or is stopped drops what was
followed (the extraction starts again anyway). The steps stay six: while the extraction runs, the
separation says how far it is under its own step's name, as a second bar in the window and at the
end of the decoding's line in a terminal, and its own step carries on from there; the
extraction's time takes in at most the end of the block in flight.

**The dub, in the time the original leaves.** Following the original rarely keeps a GPU busy all
through the extraction (about 80 % of it, measured with a 9070 XT and a 7900 XTX on a 1 h 46
film), and the dub's channels grow in step with it. So each machine also loads the dub's model, in
a second worker, and follows the dub's channels block by block, from a line of their own — open
to a machine once the original's line has closed there, through the first half of the film, and
while its channels are not behind. The machine drives its two workers one request at a time, and
the original comes first: its block whenever one is ready, its line whenever there is time for one
more, and a block of the dub whenever the original has none ready. A dub taken from the start and
served that way cost the original one element after another on the film above, as the original
was still taking them: the extraction reads the file at one rate, so where the video is lighter
the film comes several times faster for a while. Once the original takes no more, a block of the
dub holds its next one back by at most its own length, and a machine behind always has a block of
the original ready, so the dub never takes the time it needs to catch up. On that film, the dub
then filled every gap the original left (25 of its blocks made during the extraction, against 6
when it waited for a gap a quarter longer than a block), and the original lost nothing. The dub is
never let go for falling behind; whatever was made of a channel when the decode ends is finished
by the machine that followed it, in the dub's step, before it takes from the line. Its comparison of the voices and
its measure of the dialogue run on the finished channels, as before, and a channel comes out the
same followed or made whole. On the same 9070 XT, with a desktop holding 7.3 GiB of it, the two
workers took it to 14.8 GiB of 16.3. On a remote, each worker says which run it is for
(`remote-worker … --run <id>`), and the remote gives it whichever of its two seats is free, each with
a lock of its own: the second only beside the same run's first, and neither to another run while
this one has a worker there — even once its first is gone and its second still separates. A seat is
chosen from a look at both and the other looked at again once it is taken, so two runs choosing at
once never end up side by side. A remote of an earlier version speaks another protocol, and is left
out of every step until it is updated.

Not followed: anything under MSST or on a CPU, the original in pairs when it has objects — those
are paired by where each one is over the whole film — and the dub in pairs.

Progress goes to standard error, a line per percent; `--json` makes it one JSON object per line,
which is what a front end reads.

### A track already there

A name does not say every setting. So before anything is separated, a run reads in the tags of a
track of the same name what it was made with:

- the same settings: the track is the run's own. There is nothing to do while the job's directory is
  there; once it is gone, the track is made again and replaced;
- other settings, or none that can be read (a file without these tags, or one that holds another of
  this program's tracks besides): the track is kept, and the new one is written beside it as
  `…-hz-v2.mka`, then `-v3`. The run says which file it keeps and what differs. The next run with
  the same settings finds that one again, whatever its number. `--replace` writes over the track of
  the usual name instead. The window asks, once for all the films and before the first starts: keep
  both, or replace those it lists; one that changed since is kept.

What is compared: the film and its two tracks, the passage, the models, the pairs, the engine and the
overlap of the separation, the gain, the duplicates, and the options of the track's encoder. What is
not: the size of the batches and of the blocks, which are about memory, and the versions of the
programs, so a track made by an older harlettizer with the same settings counts as the same. The
engine and the overlap never make a kept job separate again, not even with `--restart`, which keeps
the stems of the same model: remove the job's directory for that. A model is its key and its
checkpoint, and the engine is the one asked for: to compare one checkpoint run in two ways, give
each its entry in the catalogue, as `bd2` and `bd2q` have, rather than change one in place.

A file named in an option counts by its name alone, which is all the tags say of it. harlettizer
takes the settings its frames are signed with and the reports it writes that way, and the sound
depends on none of them.

The file is looked at once more when the track is finished: one that came or changed during the run
is never written over, even with `--replace`, and the new track takes the next free number. Without
`--replace` it also does when the track turned out to be made otherwise than the one there, from
stems kept from a run with another overlap for one.

## The test bench

`omnifrog-bench` (crate `crates/bench`, egui) is a development tool, not part of a release:
where the separation models are compared. A *zone* is a few seconds of a film — one element of its
original, one channel of its dub — with what every model of the catalogue made of them; the
outputs rated best by ear are the reference, and every other output is measured against it. It
extracts a film whole and cuts zones out of it, runs the models, their cascades and the
duplicates-cancelled variants of their outputs through the core's own worker and cancellation,
plays any two outputs at the very same sample, and ranks the models. It also imports a legacy
test set, and measures it again to the last bit.

See [`crates/bench/README.md`](crates/bench/README.md).

## Configuration

`~/.config/omnifrog/config.yaml` on Linux, `%APPDATA%\omnifrog\config.yaml` on Windows
(`OMNIFROG_CONFIG` overrides; `OMNIFROG_DATA` moves the venv, MSST, models and work directories). Every key is optional:

```yaml
work_dir: /mnt/fast/work         # temporaries, 30-45 GB per film, its trials in a directory apart, the worker's own in .separating.tmp; ASCII only if Dee encodes
models_dir: ~/models             # checkpoints, configs, replacement modules
python: ~/venv/bin/python        # set by `setup`
msst_dir: ~/msst                 # set by `setup`
tools: { harletty: /opt/harletty, harlettizer: /opt/harlettizer, dee: C:\Dee\dee.exe, wine: /usr/bin/wine }
models: { vo: gfu3, vf: kf2b }
encoder: hz                      # hz | dee | joc (E-AC-3 with joint object coding) | dtsx (DTS:X 7.1.4) | iamf (voices panned onto the objects) | iamf-bed (voices on the bed); or several, a track each: [hz, iamf]
hz_opts: "--presentations"
joc_opts: "--bitrate 768"        # `harlettizer ac3 --eac3 --joc`'s options
dts_opts: ""                     # `harlettizer dts`'s options; empty = the DTS:X standard profile
iamf_opts: ""                    # `harlettizer iamf`'s options, either mode
iamf_codec: flac                 # flac (lossless) | opus (lossy); or both, a track each: [flac, opus]
iamf_bitrate: 64                 # Opus only: kbit/s a channel
iamf_bits: 24                    # FLAC only: 16 | 24; left out, by the original's depth
dee_elements: 16                 # Dee only: 12 | 14 | 16; left out, the nearest at or above the original's count, 16 at most
pairs: { original: false, dub: false, centre_twice: false }
cancel_duplicates: true          # the dub's voices on the original's clock, the original's M&E taken out of them
inference: { engine: pymss, overlap: 25, block_seconds: 300, batch_size: 1 }   # see below
remotes: [user@gpu-box]          # other machines' GPUs, over SSH: see "Other machines"
keep_work: false
```

Models are listed in `models.yaml` (compiled in); a `models.yaml` beside the configuration adds
to it or overrides entries, key by key. Every model is an MSST checkpoint and config.

By default (`inference: { engine: pymss }`) those same files run through [pymss](https://github.com/pymss-project/pymss)
(MIT, installed by `setup`) instead of MSST's own inference: on five minutes of a film
(7900 XTX) HyperACE v2 Voc takes 10.7 s instead of 25.9 s at the default 25 % overlap, Big Beta 7
8.4 s instead of 22.0 s, and against a ground truth both score the same as under MSST within
0.04 dB. A model pymss cannot load (unwa's Large Inst), Bandit v2 (one input channel; its voice
comes out cleaner under MSST), one with shifted passes, or a venv where pymss is missing or does not
import goes to MSST, and the progress says so. An element that runs
out of device memory under pymss goes through MSST alone, the log says which, and the next
elements are tried under pymss again. Changing the engine does not redo stems a job already has.

pymss installs into the venv without touching torch, provided the venv's torch is recent enough:
torch >= 2.4 is required, otherwise pip would replace it with the PyPI build (no ROCm; CPU only on
Windows). `setup` installs torch 2.10 first, so a venv it built is fine; in a venv of your own (the
configuration's `python`), check `python -c "import torch; print(torch.__version__)"` before
`pip install pymss==2.4.2`. A venv `setup` built before is moved to 2.4.2 by running `setup` again.

**A smaller card.** pymss keeps a whole block of an element on the device: `inference.block_seconds`
(300 by default) is what its memory grows with, and outside the fades between blocks the output does
not depend on it, to rounding. An element is cut into blocks of that plus one window (the fade),
each starting where the one before ends but for the fade, and a last one of what is left — no
longer than the others at the 25 % overlap, at most one window longer above 50 %. The cut depends
on the element's length alone, which is what lets a block be made while the extraction is still
writing it; until November 2026 the blocks were equal, which moves only the fades.

**Batch size per GPU.** In Setup, set the number of model windows processed together
on this machine and on each remote. Each device defaults to 1. In the configuration file,
`inference.batch_size` applies locally and each `remotes` entry has its own `batch_size`.
A remote without this field uses 1 even when the local batch is larger. An explicit 0
keeps the catalogue or model setting, including in an older configuration.

For one run, `omnifrog dub movie.mkv --batch-size 1 --remote-batch-size 4` uses one window
locally and four on each remote, without changing the saved values. Larger batches can
change rounding and use substantially more device memory. During extraction both models
may retain memory on the same GPU. Leave room for both workers and the desktop.
The early start and exact silence optimizations described above require a batch of 1.
Each separation reports the peak reserved by PyTorch for each worker.

Measured on a 7900 XTX (ROCm), 25 minutes of an element of a 2 h 43 film, pymss at 25 %, with
equal blocks (8 October 2026); the difference is the stems' against the first line's, in dB under
them:

| model | setting | peak | time | difference (voice / M&E) |
|---|---|---|---|---|
| Fullness V3, Kim FT2 | blocks of 300 s (default) | 2.7 GiB | 26 s | — |
| | blocks of 600 s | 2.9 GiB | 25 s | −61 / −60 dB |
| | blocks of 120 s | 2.6 GiB | 27 s | −52 / −51 dB |
| | batches of 2 | 3.8 GiB | 25 s | −79 / −78 dB |
| | batches of 4 | 6.0 GiB | 25 s | −79 / −78 dB |
| | 5 % overlap | 2.6 GiB | 21 s | −32 / −31 dB |
| | `engine: msst` | 2.6 GiB | 64 s | −32 / −31 dB |
| HyperACE v2 Voc | batches of 1 (the catalogue's) | 2.3 GiB | 63 s | — |
| | batches of 2 (its author's) | 3.8 GiB | 85 s | −75 / −74 dB |
| | blocks of 120 s | 2.2 GiB | 68 s | −53 / −52 dB |
| | batches of 4 | 6.4 GiB | 121 s | −74 / −73 dB |
| | `engine: msst` | 2.2 GiB | 121 s | −30 / −29 dB |

Since no block is longer than the others, the block hardly matters on this card: from 600 s to 300 s it takes 0.2 GiB
off, to 120 s another 0.1, and below that nothing more comes off (the model and one window's work
stay). The earlier measurement, when the last block took the remainder, put blocks of 600 s at
5.0 GiB: on these 25 minutes that last block was about 1030 s long. The batch is what costs: 1.1 GiB
more at 2, 3.3 more at 4, for no time on this card, and HyperACE is faster at 1 than at its
published 2. A lower overlap moves the output far more for no memory. Hence the defaults: blocks of
300 s, and `batch: 1` for HyperACE v2 Voc in the catalogue. To choose on another card:

```
omnifrog bench-vram <job>/1.extract/vo_12.wav [--models gfu3,kf2b] [--blocks 600,120,60] [--batches 1,2,4]
```

separates 25 minutes of that element under each setting and prints the peak, the time and how far
the stems moved from the default's.

## Other machines

A separation step can share its passes with the GPUs of other machines on the network: each pass
goes to whichever device is free, this machine's included, so a second card of similar speed
takes about half of them (a little less: its files travel). A remote needs omnifrog there, of the same version, set up with
`omnifrog setup` (its own venv, MSST and models directory; it fetches the models it is asked for),
and an `ssh` key that lets this machine in without a question — a key with a passphrase through
the agent (`ssh-add`). The window, started from a menu, finds the agent at its usual socket even
when only a shell's startup file sets `SSH_AUTH_SOCK`. Then, in this machine's configuration:

```yaml
remotes:
  - user@gpu-box                 # `omnifrog` on that machine's PATH
  - host: other-box              # a Host of ~/.ssh/config works too
    command: OMNIFROG_DATA=/srv/omnifrog /opt/omnifrog/omnifrog
    idle_below_gib: 1.0          # the default
    batch_size: 4                # this GPU only, defaults to 1
```

`omnifrog remotes` says, for each one, whether it answers, its version, its GPU and how much of
its memory is in use.

**A remote loads the model once a step**, as this machine does, and keeps its GPU until the step
ends: a machine whose card also serves other work is best given to omnifrog alone while it runs.
Its worker starts only if the other programs there hold less than `idle_below_gib` of the memory
of the GPU its torch computes on — the first one `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES`
leaves it, read from that card's own counters (`0`: whatever is on it). Nothing there is ever
stopped or unloaded. A busy remote is asked again every minute; one that fails twice in a row is
left out for the rest of the step, and what it did not make is made here. A machine whose torch
sees no GPU, whose omnifrog is another version, or whose card is under a ROCm override it cannot
run (see [Linux](#linux)), is left out from the start, and the progress says why.

**While the last passes of the original finish.** A machine that runs out of original elements,
this one or a remote, does not wait for the others: it uses its own dub worker loaded during
extraction to separate a channel one block at a time. No two machines take the same channel, and
the dub step continues with that worker, including its partial channel and the fade between
blocks. The original takes priority again at the next block if a machine returns a pass. Once the
original is over, this machine goes on with the dub for as long as a remote is on its block, so
the original's step can end after a block of the dub. A remote that fails on a channel puts it
back in line for this machine, and one whose block has not moved for a minute by then is let go.
This overlap requires pymss and a dub processed one channel at a time.

**Recovery.** This machine starts a second copy of a remote pass after a minute in which nothing
moved there, neither the worker nor a transfer (two minutes for a pass begun during extraction). The
first copy to finish keeps its outputs. A remote that does not answer what it is within two minutes
is left out, a transfer that moves no byte for a minute fails, and when the step ends or fails
everything still running over SSH is stopped. Over there, a worker whose connection went is stopped
within ten seconds, so the card and the lock are free again.

The inputs go there and the stems come back over SSH, through the connection the first command
opens and keeps (on Unix). Use the same build on all machines, as the worker protocol changed. Under
pymss a remote is fed each element a block at a time: while it makes one block, the stems of the
block before come back — straight into the element's stems here, so that this machine's disk
writes each block once — and the input of the next one goes, and once all of an element's input is
there the first block of the next in line goes too. As soon as it made an element's last block it
takes the next pass and begins it, and that last block's stems come back, and the outputs are
written here, meanwhile: its GPU waits on no transfer. A remote takes a pass from the line only
when its GPU is free for it (what it was sent ahead is a guess, dropped there if another machine
takes that pass first), so the line stays here, and any pass not begun is anyone's. The
stems are the same as from the element whole (the same blocks, the
same fades); a block the worker refuses — out of device memory, say — has it make the element
whole instead, as before, which is where pymss falls back to MSST. This machine sends the
engine, overlap, block length and the batch size chosen here for that remote. The remote's
own configuration says where its Python, MSST, models and work directory are. A remote also
takes the lock of its own working directory, so its passes and a run on that machine never share
its GPU. During the extraction, a remote follows elements of the original too, as this machine does
(see *During the extraction* above), and its worker, loaded then, serves the separation after it.

## Requirements

ffmpeg, ffprobe, mkvmerge, [harletty](https://github.com/harletty/harletty-bridge), and
harlettizer (one whose `iamf` writes `.mka` and has `--overlay` / `--voices-to-bed` for `encoder:
iamf` / `iamf-bed`, whose `ac3` has `--joc` for `joc`, and which has `dts` for `dtsx`) or Dee; Python 3.11/3.12 for `setup`. A GPU (CUDA or ROCm) for the separation, which is
hours on a CPU.

## Linux

**Arch.** The AUR has `omnifrog` (the command line, the window and its menu entry), `harlettizer`
(the encoder) and `harletty-bridge` (whose `harletty` is the decoder):

```
paru -S omnifrog harlettizer harletty-bridge
```

**Any other distribution.** `omnifrog-<version>-x86_64.AppImage`, from a release, is the command
line and the window in one file, for x86-64 with glibc 2.35 or newer. Run as it is, it opens the
window; `--cli` as its first argument gives the command line:

```
chmod +x omnifrog-0.1.0-x86_64.AppImage
./omnifrog-0.1.0-x86_64.AppImage                 the window
./omnifrog-0.1.0-x86_64.AppImage --cli doctor    what is installed and what is missing
```

Neither ships the tools a run drives, nor Python: see [Requirements](#requirements).

**From a checkout.** `scripts/install-local.sh` builds `main` in release and installs
`omnifrog`, `omnifrog-gui`, the menu entry and its icon under `~/.local` (`PREFIX=…` for
elsewhere), and reads Cargo's build messages with `python3`. It refuses another branch, or
uncommitted changes, unless given `--any-branch`. Each program is copied beside the one it
replaces and renamed over it, so an open window keeps running and its worker is still its own
build. Run it again after a merge you want to use day to day.

```
scripts/install-local.sh                  main, built and installed
scripts/install-local.sh --any-branch     the current branch, as it is
```

`target/` is a build cache, and cleaning it takes away what was built there: what starts Omnifrog
every day — the menu entry, a setting of another program — names the installed copy,
`~/.local/bin/omnifrog-gui`, and a build under `target/` stays a dev copy. The menu entry the script
writes names it by its full path, since `~/.local/bin` can come after `/usr/bin` on `PATH`, where
the AUR's `omnifrog` goes; the script says when `PATH` finds another one first.

**AMD cards and `HSA_OVERRIDE_GFX_VERSION`.** The variable makes ROCm run every card as the
architecture it names. Within a generation that is how a card ROCm has no kernels for gets to run
(a gfx1031 as `10.3.0`); across generations the card gets code it cannot run, and the first copy to
it makes the driver reset the GPU, which closes the desktop's applications. omnifrog compares the
variable — or a card's own `HSA_OVERRIDE_GFX_VERSION_<node>`, which ROCm reads first — with what
the kernel says the cards are (`/sys/class/kfd/kfd/topology`, minding `ROCR_VISIBLE_DEVICES` and
`HIP_VISIBLE_DEVICES` as ROCm reads them): `doctor` reports an override of another
generation than the card the separation runs on as broken (`rocm arch`), and no inference starts
under it, for a run on this machine or for another machine's pass over SSH; a remote under one is
left out without its torch being asked about the card. Most often it is a line
left in `~/.profile`, `~/.bashrc` or `~/.zshrc` from an earlier card; remove it. A
`PYTORCH_ROCM_ARCH` naming none of the cards gets a warning.

## Windows

`omnifrog.exe` is one file: it needs nothing beside it but the system's own libraries.

**The installer.** `omnifrog-<version>-windows-x86_64-setup.exe` puts `omnifrog.exe` and
`omnifrog-gui.exe` under `%LOCALAPPDATA%\Programs\Omnifrog`, with an empty `tools\` folder beside
them and a Start-menu shortcut to the window. It is per user and asks for no administrator; `/S`
runs it without a wizard and `/D=<dir>` (last on the line, no quotes) chooses the folder. It
installs none of what the steps below ask for, and its uninstaller leaves the configuration, what
`setup` installed and whatever was put in `tools\`. It is not signed: Windows asks before running
it. `.github/workflows/packages.yml` builds and tests it with the Linux AppImage (see
[Linux](#linux)) — on a pull request that touches `packaging/`, on a run started by hand, and on a
`v*` tag, which also attaches both to a draft release.

1. **Python 3.12** from python.org, with the `py` launcher it installs — the Microsoft Store's
   `python` does not do.
2. **An NVIDIA driver recent enough for CUDA 12.8** (the 570 series or later). `setup` finds the card
   through `nvidia-smi`; `--gpu cuda` says so explicitly.
3. **The tools**, as Windows executables: ffmpeg and ffprobe (any recent build), mkvmerge (MKVToolNix),
   `harletty.exe` (the `harletty-cli-…-windows-x86_64.zip` of a harletty-bridge release) and
   `harlettizer.exe` (a harlettizer release), or `dee.exe` for `encoder: dee`, which runs directly —
   there is no Wine on Windows. Each is looked for in the configuration, then in a `tools\` folder
   beside `omnifrog.exe`, then on `PATH`.
4. **Omnifrog**, from the Start menu: its *Setup* tab says what steps 1 to 3 left missing, and
   *Set up automatically* builds the venv (torch 2.10 for CUDA 12.8 and MSST, a few gigabytes)
   and downloads the models. Then a film, as in [Getting started](#getting-started). From a
   command line, the same is:

   ```
   omnifrog setup --gpu cuda     a venv with torch 2.10 for CUDA 12.8 and MSST; a few gigabytes
   omnifrog doctor               everything green, and the device torch sees
   omnifrog dub film.mkv
   ```

The configuration is `%APPDATA%\omnifrog\config.yaml`; the venv, MSST, the models and the jobs are
under `%LOCALAPPDATA%\omnifrog\` unless it says otherwise. Keep `work_dir` on a fast disk with
40 GB free per film, and on a path without accents if Dee encodes.

Python on Windows cannot open a path longer than 260 characters unless long paths were enabled in the
registry, and the separation works about sixty characters below a job's directory. So on Windows the
film's name in that directory is cut to 48 characters, with a hash of the rest; the track itself
keeps the film's full name.

## Licence

GPL-3.0-or-later, see [LICENSE](LICENSE).
