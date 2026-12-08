import base64
import io

import matplotlib.pyplot as plt
import numpy as np
import pytest
import soundfile as sf

import audio_analysis as aa
from audio_playback import MAX_PLAY_S, PlayerPanel, SyncedPlayer, HAVE_ANYWIDGET

from conftest import make_wav


@pytest.fixture
def panel(wav_file):
    p = PlayerPanel(wav_file, sensitivity=0.562, lf_comp=True, window_s=1.0)
    yield p
    plt.close("all")


def decode_excerpt(player):
    raw = base64.b64decode(player.audio_b64)
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def test_panel_widgets(panel):
    assert panel.gain_slider is not None
    assert panel.play_button is not None
    children = panel.widget.children
    assert panel.gain_slider in children and panel.play_button in children
    assert (panel.player in children) == HAVE_ANYWIDGET
    if HAVE_ANYWIDGET:
        assert panel.player.file_dur == pytest.approx(10.0)
        assert panel.player.start_sod == pytest.approx(
            23 * 3600 + 14 * 60 + 53)


def test_current_zoom_without_figure(panel):
    (t0, t1), (f0, f1) = panel.current_zoom()
    assert (t0, t1) == (0.0, pytest.approx(10.0))
    assert (f0, f1) == (0.0, pytest.approx(24000.0))


def test_current_zoom_with_dated_figure(wav_file):
    result = aa.analyze_file(wav_file, show=True)
    fig = result["figure"]
    panel = PlayerPanel(wav_file, fig=fig, window_s=1.0)
    (t0, t1), (f0, f1) = panel.current_zoom()
    assert -1.0 <= t0 < t1 <= 12.0    # axes margins may pad beyond the data
    assert f0 < 1000.0 and f1 > 20000.0
    plt.close(fig)


def test_play_full_file(wav_file, tmp_path):
    fig = aa.analyze_file(make_wav(tmp_path / "plain.wav"), show=True)["figure"]
    panel = PlayerPanel(tmp_path / "plain.wav", fig=fig, window_s=1.0)
    # the spectrogram's x-limits are the pcolormesh data range (window-centre
    # times), slightly inside [0, dur] - playback covers exactly that span
    (t0, t1), _ = panel.current_zoom()
    t0 = max(0.0, min(t0, t1))
    t1 = min(10.0, max(t0, t1))
    panel.play()
    if HAVE_ANYWIDGET:
        x, sr = decode_excerpt(panel.player)
        assert sr == 48000
        assert len(x) / sr == pytest.approx(t1 - t0, abs=0.05)
    plt.close(fig)


def test_play_zoomed_and_filtered(tmp_path):
    path = make_wav(tmp_path / "plain.wav")
    fig = aa.analyze_file(path, show=True)["figure"]
    fig.axes[0].set_xlim(2.0, 5.0)      # seconds axis (no stamp in name)
    fig.axes[0].set_ylim(0.5, 2.0)      # kHz -> 500-2000 Hz bandpass
    panel = PlayerPanel(path, fig=fig, window_s=1.0)
    panel.play()
    assert HAVE_ANYWIDGET
    x, sr = decode_excerpt(panel.player)
    assert len(x) / sr == pytest.approx(3.0, abs=0.05)
    assert np.max(np.abs(x)) <= 1.0
    plt.close(fig)


def test_play_with_gain(tmp_path):
    path = make_wav(tmp_path / "plain.wav")
    fig = aa.analyze_file(path, show=True)["figure"]
    panel = PlayerPanel(path, fig=fig, window_s=1.0)
    panel.gain_slider.value = 50.0
    panel.play()
    x, sr = decode_excerpt(panel.player)
    assert len(x) > 0 and np.max(np.abs(x)) <= 1.0
    plt.close(fig)


def test_play_span_capped_at_max(tmp_path):
    path = make_wav(tmp_path / "plain.wav", dur_s=65.0)
    fig = aa.analyze_file(path, show=True)["figure"]
    panel = PlayerPanel(path, fig=fig, window_s=2.0)
    panel.play()
    x, sr = decode_excerpt(panel.player)
    assert len(x) / sr <= MAX_PLAY_S + 0.1
    plt.close(fig)


def test_synced_player_traits_defaults():
    if not HAVE_ANYWIDGET:
        pytest.skip("anywidget not installed")
    player = SyncedPlayer()
    assert player.audio_b64 == ""
    assert player.start_sod == -1.0
    assert player.x_margin == pytest.approx(0.2)
