"""Smoke test: run the analysis + playback pipeline on a synthetic WAV.

Usage: python smoke_test.py

Creates test_data/smoke_20261204_231453.wav if missing, then checks
overview_spectrogram, dba_series, analyze_file (PNG export), the interactive
figure path and the PlayerPanel playback path (excerpt read, bandpass
filter, gain, WAV encoding for the synced player).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import soundfile as sf

import audio_analysis as aa
from audio_playback import PlayerPanel, HAVE_ANYWIDGET

TEST_DIR = Path(__file__).resolve().parent / "test_data"
WAV_PATH = TEST_DIR / "smoke_20261204_231453.wav"

DUR_S = 60.0
FS = 48000


def make_wav():
    TEST_DIR.mkdir(exist_ok=True)
    if WAV_PATH.exists():
        return
    rng = np.random.default_rng(0)
    t = np.arange(int(DUR_S * FS)) / FS
    # pink-ish noise plus 1 kHz tone bursts every 10 s
    x = 0.05 * rng.standard_normal(len(t)).astype(np.float32)
    for burst in np.arange(5.0, DUR_S, 10.0):
        on = (t >= burst) & (t < burst + 2.0)
        x[on] += 0.2 * np.sin(2 * np.pi * 1000.0 * t[on])
    sf.write(WAV_PATH, x, FS, subtype="PCM_16")


def main():
    make_wav()

    files = aa.list_wav_files(TEST_DIR)
    assert files == [WAV_PATH], files
    start = aa.file_start_time(WAV_PATH)
    assert start is not None and (start.year, start.month) == (2026, 12), start

    t_spec, f_spec, sxx_db = aa.overview_spectrogram(WAV_PATH, block_s=10.0)
    assert sxx_db.shape == (len(f_spec), len(t_spec))

    t_lvl, lvl = aa.dba_series(WAV_PATH, window_s=0.125, sensitivity=0.562,
                               lf_comp=True)
    assert lvl.size > 0 and np.all(np.isfinite(lvl))
    leq = aa.leq_dba(WAV_PATH, sensitivity=0.562, lf_comp=True)
    assert np.isfinite(leq)

    result = aa.analyze_file(WAV_PATH, window_s=0.125, sensitivity=0.562,
                             lf_comp=True)
    png = Path(result["plot"])
    assert png.exists() and png.stat().st_size > 0

    fig = aa.analyze_file(WAV_PATH, show=True)["figure"]
    assert fig is not None and len(fig.axes) >= 2

    panel = PlayerPanel(WAV_PATH, fig=fig, sensitivity=0.562, lf_comp=True,
                        window_s=0.125)
    (t0, t1), (f0, f1) = panel.current_zoom()
    assert t1 > t0 and f1 > f0, (t0, t1, f0, f1)
    panel.play()
    if HAVE_ANYWIDGET:
        assert panel.player.audio_b64, "no audio was prepared for playback"
    print(f"smoke test OK: {len(t_spec)} spec cols, Leq,A = {leq:.1f} dBA, "
          f"playback {'anywidget' if HAVE_ANYWIDGET else 'fallback'} path")


if __name__ == "__main__":
    main()
