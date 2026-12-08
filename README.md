# Audio_analysis_sa

Standalone (Voilà) version of the WAV analysis workflow from
[marspa1/Audio_analysis](https://github.com/marspa1/Audio_analysis): display
audio files as spectrograms, calculate A-weighted SPL (dBA) data, play back
the shown zoom span and export PNGs + `summary.csv`.

Streamed, memory-light analysis of large WAV collections on a laptop: audio
is read in fixed-size blocks, so multi-GB files never load fully into RAM.

## Contents

```
Audio_analysis_sa/
├── audio_app.ipynb             Voilà app (folder picker, analysis, playback, batch)
├── wav_analysis_workflow.ipynb original Jupyter workflow, refactored
├── audio_analysis.py           analysis functions (vendored)
├── audio_playback.py           playback layer shared by notebook and app
├── smoke_test.py               end-to-end check on a synthetic WAV
├── tests/                      pytest suite
├── requirements.txt            runtime dependencies
└── requirements-dev.txt        + pytest
```

- **`audio_app.ipynb`** — the Voilà app: pick a folder, list its WAVs,
  analyze one file interactively (spectrogram + dBA graph + synced playback
  of the shown zoom span) or run a batch over the whole folder. Swedish UI.
- **`wav_analysis_workflow.ipynb`** — the original Jupyter workflow,
  refactored to import `audio_analysis` instead of keeping an embedded copy
  of the module in cell 2 (which had to be kept in sync by hand).
- **`audio_analysis.py`** — the analysis functions (streamed overview
  spectrogram, A-weighted SPL series, batch export), vendored from
  `marspa1/Audio_analysis`.
- **`audio_playback.py`** — the playback layer shared by the notebook and
  the app: `PlayerPanel` (gain slider + play button + `SyncedPlayer`
  anywidget). The synced player renders transport controls and a mini SPL
  overview (red span band + live position dot) in the browser, driven by the
  audio element's own clock. Without `anywidget` it falls back to a plain
  audio widget.

## Install

```bash
pip install -r requirements.txt
```

`soundfile` needs libsndfile (bundled in the pip wheel on Windows/macOS;
on Linux install it via the package manager if the wheel does not include
it). Browser playback needs `anywidget` (in requirements.txt).

## Quick start

**Standalone app:**

```bash
voila audio_app.ipynb
```

Voilà serves the app on localhost only (default `http://localhost:8866`) —
open that URL in a browser. Then:

1. Pick a folder with the folder picker and press *Lista WAV-filer*.
2. Select a file and press *Analysera vald fil* — interactive spectrogram
   plus dBA curve (zoom and pan with the mouse).
3. Zoom the spectrogram and press *Spela upp valt intervall* to hear exactly
   what is shown: the time/frequency span is read from the figure's current
   zoom, bandpass filtered (6th-order Butterworth) and level-adjusted with
   the *Förstärkning* slider. Spans longer than 60 s are truncated.
4. *Kör batchanalys* saves one PNG per file (`<name>_result.png` beside the
   WAVs) and `summary.csv` in the folder.

**Notebook:** open `wav_analysis_workflow.ipynb`, set `AUDIO_DIR` to your
WAV folder and run the cells.

Plots use real clock time parsed from the file name's trailing
`_YYYYMMDD_HHMMSS` stamp (e.g. `2MA14300_1_20261204_231453.wav` starts
2026-12-04 23:14:53); files without a stamp fall back to playback seconds.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                # unit/integration tests in tests/
python smoke_test.py  # end-to-end pipeline check on a synthetic 60 s WAV
```

The pytest suite covers WAV listing, A-weighting, LF-compensation table,
file-name timestamp parsing, the overview spectrogram, dBA series/Leq,
PNG export, folder batch, and the playback panel (zoom reading, excerpt
extraction, bandpass filtering, gain limiting, player encoding).

CI (`.github/workflows/ci.yml`) runs `pytest` and `smoke_test.py` on Python
3.11 and 3.12 for every push to `main` and every pull request.

## Calibration (true dB SPL)

WAV files store digital counts, not pascals. `sensitivity` (Pa per
full-scale unit) converts them; a wrong sensitivity `s` shifts all levels by
`20*log10(s)` dB. The default `0.562 = 10**(-5/20)` is an *estimate* that
lowers raw dBFS readings by ~5 dB, matching observations. For absolute dB
SPL, calibrate against a reference tone of known level `L` dB SPL whose
recorded full-scale RMS is `r`:

```python
sensitivity = 20e-6 * 10**(L/20) / r
```

(20e-6 Pa is the reference sound pressure in air.)

## Low-frequency compensation

The measurement chain under-reads low frequencies. A correction table
(`LF_COMP_FREQS` / `LF_COMP_DB` in `audio_analysis.py`, 25-500 Hz) is
applied to the SPL calculations when LF compensation is enabled in the
app/notebook: each Welch frequency bin is weighted by `10^(corr(f)/10)` in
addition to A-weighting. Corrections are interpolated linearly in
log-frequency and held constant below 25 Hz (+36.32 dB) and above 500 Hz
(+2.07 dB). The spectrogram display and the audio playback are not
compensated — only the SPL series, Leq and Lmax are.

## Keeping the two repos in sync

`audio_analysis.py` is a copy of the module in `marspa1/Audio_analysis`. If
the analysis code changes there, re-copy the file here.

## License

[CC0 1.0](LICENSE) (public domain).
