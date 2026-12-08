from datetime import date, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import soundfile as sf

import audio_analysis as aa


def test_list_wav_files_non_recursive(wav_folder):
    files = aa.list_wav_files(wav_folder)
    assert [p.name for p in files] == ["other_20261205_101112.wav",
                                       "rec_20261204_231453.wav"]


def test_list_wav_files_recursive(wav_folder):
    files = aa.list_wav_files(wav_folder, recursive=True)
    assert len(files) == 3
    assert all(p.suffix == ".wav" for p in files)


def test_list_wav_files_excludes_result_pngs(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "a_result.png").write_bytes(b"")
    assert [p.name for p in aa.list_wav_files(tmp_path)] == ["a.wav"]


def test_a_weighting_db():
    a = aa.a_weighting_db(np.array([20.0, 1000.0, 10000.0]))
    assert abs(a[1]) < 0.1          # ~0 dB at 1 kHz by definition
    assert a[0] < -40.0             # strongly attenuated at 20 Hz
    assert -5.0 < a[2] < 2.0


def test_lf_comp_gain_db_table_and_clamps():
    gains = aa.lf_comp_gain_db(aa.LF_COMP_FREQS)
    assert np.allclose(gains, aa.LF_COMP_DB)
    assert aa.lf_comp_gain_db(10.0)[0] == pytest.approx(aa.LF_COMP_DB[0])
    assert aa.lf_comp_gain_db(5000.0)[0] == pytest.approx(aa.LF_COMP_DB[-1])


def test_lf_comp_gain_db_custom_table():
    f = np.array([100.0, 200.0])
    corr = np.array([6.0, 3.0])
    out = aa.lf_comp_gain_db(f, freqs=f, corr_db=corr)
    assert np.allclose(out, corr)


def test_file_start_time_full_stamp():
    start = aa.file_start_time("2MA14300_1_20261204_231453.wav")
    assert start == datetime(2026, 12, 4, 23, 14, 53)


def test_file_start_time_time_only_assumes_today():
    start = aa.file_start_time("recording_231453.wav")
    assert start is not None
    assert start.date() == date.today()
    assert (start.hour, start.minute, start.second) == (23, 14, 53)


def test_file_start_time_no_or_invalid_stamp():
    assert aa.file_start_time("birdsong.wav") is None
    assert aa.file_start_time("rec_20261340_998877.wav") is None


def test_seconds_to_datetimes():
    start = datetime(2026, 12, 4, 23, 14, 53)
    out = aa.seconds_to_datetimes(start, np.array([0.0, 7.0]))
    assert out[0] == np.datetime64("2026-12-04T23:14:53")
    assert out[1] == np.datetime64("2026-12-04T23:15:00")


def test_overview_spectrogram(wav_file):
    t, f, sxx_db = aa.overview_spectrogram(wav_file, block_s=10.0)
    assert len(f) == 256
    assert sxx_db.shape == (len(f), len(t))
    assert np.all(np.isfinite(sxx_db))
    assert np.all(np.diff(t) > 0)
    assert f[-1] <= sf.info(wav_file).samplerate / 2


def test_dba_series_and_leq(wav_file):
    info = sf.info(wav_file)
    t, lvl = aa.dba_series(wav_file, window_s=0.125, sensitivity=0.562,
                           lf_comp=True)
    assert np.all(np.isfinite(lvl))
    assert abs(t[-1] - info.duration) < 0.25
    assert lvl.size == pytest.approx(info.duration / 0.125, rel=0.05)

    leq = aa.leq_dba(wav_file, sensitivity=0.562, lf_comp=True)
    # leq_dba recomputes the series with window_s=1.0 internally
    _, lvl_1s = aa.dba_series(wav_file, window_s=1.0, sensitivity=0.562,
                              lf_comp=True)
    expected = 10.0 * np.log10(np.mean(10.0 ** (lvl_1s / 10.0)))
    assert leq == pytest.approx(expected, abs=0.01)


def test_dba_series_uncompensated_is_lower(wav_file):
    _, raw = aa.dba_series(wav_file, window_s=1.0, sensitivity=0.562,
                           lf_comp=False)
    _, comp = aa.dba_series(wav_file, window_s=1.0, sensitivity=0.562,
                            lf_comp=True)
    assert np.mean(comp) > np.mean(raw)   # LF table only adds correction


def test_analyze_file_saves_png(wav_file, tmp_path):
    out_dir = tmp_path / "out"
    result = aa.analyze_file(wav_file, out_dir=out_dir, window_s=0.125,
                             sensitivity=0.562, lf_comp=True)
    png = Path(result["plot"])
    assert png.exists() and png.stat().st_size > 0
    assert result["duration_s"] == pytest.approx(10.0, abs=0.5)
    assert np.isfinite(result["leq_dba"])
    assert result["figure"] is None
    plt.close("all")


def test_analyze_file_interactive(wav_file):
    result = aa.analyze_file(wav_file, show=True, window_s=0.5,
                             sensitivity=0.562, lf_comp=True)
    fig = result["figure"]
    assert fig is not None and len(fig.axes) >= 2
    assert result["plot"] is None
    plt.close(fig)


def test_analyze_folder(wav_folder, tmp_path):
    out_dir = tmp_path / "batch"
    results = aa.analyze_folder(wav_folder, out_dir=out_dir, window_s=0.5,
                                sensitivity=0.562, lf_comp=True)
    assert len(results) == 2          # non-recursive: subfolder excluded
    for r in results:
        assert Path(r["plot"]).exists()
    assert all(np.isfinite(r["leq_dba"]) for r in results)
