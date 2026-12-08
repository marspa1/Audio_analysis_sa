import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import soundfile as sf

FS = 48000


def make_wav(path, dur_s=10.0, fs=FS, seed=0):
    """Write a synthetic WAV: noise floor plus 1 kHz tone bursts."""
    path = path if isinstance(path, str) else str(path)
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur_s * fs)) / fs
    x = 0.05 * rng.standard_normal(len(t)).astype(np.float32)
    for burst in np.arange(1.0, dur_s, 3.0):
        on = (t >= burst) & (t < burst + 0.5)
        x[on] += 0.2 * np.sin(2 * np.pi * 1000.0 * t[on])
    sf.write(path, x, fs, subtype="PCM_16")
    return path


@pytest.fixture
def wav_file(tmp_path):
    """Single WAV whose name carries a _YYYYMMDD_HHMMSS start stamp."""
    return make_wav(tmp_path / "rec_20261204_231453.wav")


@pytest.fixture
def wav_folder(tmp_path):
    """Folder with two stamped WAVs, a subfolder and a stray text file."""
    folder = tmp_path / "wavs"
    folder.mkdir()
    make_wav(folder / "rec_20261204_231453.wav", seed=1)
    make_wav(folder / "other_20261205_101112.wav", dur_s=5.0, seed=2)
    sub = folder / "sub"
    sub.mkdir()
    make_wav(sub / "nested_20261206_000000.wav", dur_s=2.0, seed=3)
    (folder / "notes.txt").write_text("not audio")
    return folder
