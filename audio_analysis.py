"""
Memory-efficient WAV analysis: overview spectrograms and A-weighted SPL (dBA).

Design goals for a regular laptop:
- Never loads a whole file into RAM: streams fixed-size blocks with soundfile.
- Keeps only small aggregated arrays (a coarse spectrogram grid + one dBA value
  per time window), so multi-GB files are fine.
- All math in float32 where possible; matplotlib figures are closed after saving.

Calibration:
- WAV files store digital counts, not pascals. To get true dB SPL you must
  provide `sensitivity` = pascals per full-scale unit (Pa/FS).
  If you recorded with a known microphone + audio interface, calibrate with a
  94 dB / 114 dB sound calibrator: play/reference tone at known SPL L, measure
  its full-scale RMS `r`, then sensitivity = 20e-6 * 10**(L/20) / r.
- With the default sensitivity=1.0 the levels are dBFS (re: full scale), which
  is still useful for relative comparisons and A-weighted spectra shape.
"""

import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import spectrogram, welch

P_REF = 20e-6  # reference sound pressure in air: 20 micropascals


def list_wav_files(folder, recursive=False):
    """Return a sorted list of WAV paths in `folder`."""
    folder = Path(folder)
    pattern = "**/*.wav" if recursive else "*.wav"
    files = sorted(
        p for p in folder.glob(pattern)
        if not p.name.startswith(".") and not p.name.endswith("_result.png")
    )
    return files


def a_weighting_db(freqs):
    """ITC-standard A-weighting curve in dB for an array of frequencies."""
    f = np.asarray(freqs, dtype=np.float64)
    f2 = f * f
    num = (12194.0 ** 2) * f2 * f2
    den = (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    ra = num / den
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(ra) + 2.00



# --- Low-frequency compensation (measured system correction) -----------------
# Correction in dB as a function of frequency, compensating a measurement
# chain that under-reads low frequencies. Interpolated linearly in
# log-frequency; the end values are held below 25 Hz and above 500 Hz.
# Override by passing lf_comp=(freqs, corr_db) instead of lf_comp=True.
LF_COMP_FREQS = np.array([25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200,
                          250, 315, 400, 500], dtype=float)
LF_COMP_DB = np.array([36.32, 33.47, 27.36, 22.08, 15.98, 12.60, 8.91,
                       5.76, 3.66, 3.33, 3.93, 2.01, 2.39, 2.07])


def lf_comp_gain_db(f, freqs=None, corr_db=None):
    """Low-frequency correction in dB at frequency/frequencies `f` [Hz]."""
    if freqs is None:
        freqs, corr_db = LF_COMP_FREQS, LF_COMP_DB
    return np.interp(np.log10(np.atleast_1d(np.asarray(f, dtype=float))),
                     np.log10(np.asarray(freqs, dtype=float)),
                     np.asarray(corr_db, dtype=float))


def file_start_time(path):
    """
    Recording start time parsed from the file name.

    '2MA14300_1_20261204_231453.wav' -> datetime(2026, 12, 4, 23, 14, 53),
    i.e. a trailing _YYYYMMDD_HHMMSS stamp. If only a trailing HHMMSS is
    found, today's date is assumed. Returns None if no stamp is found.
    """
    name = Path(path).stem
    m = re.search(r"(\d{8})\D(\d{6})\D?$", name)
    if m is not None:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            return None
    m = re.search(r"(\d{6})$", name)
    if m is not None:
        try:
            return datetime.combine(date.today(), datetime.strptime(m.group(1), "%H%M%S").time())
        except ValueError:
            return None
    return None


def seconds_to_datetimes(start, seconds):
    """Map playback seconds onto absolute datetimes starting at `start`."""
    ns = (np.asarray(seconds, dtype=np.float64) * 1e9).astype("int64")
    return np.datetime64(start, "ns") + ns.astype("timedelta64[ns]")


def _block_generator(path, block_s, channels="mixdown"):
    """Yield float32 blocks of `block_s` seconds. Mono by channel mixdown."""
    info = sf.info(path)
    blocksize = max(1, int(round(block_s * info.samplerate)))
    with sf.SoundFile(path) as f:
        while True:
            block = f.read(blocksize, dtype="float32", always_2d=True)
            if block.shape[0] == 0:
                break
            if channels == "mixdown":
                block = block.mean(axis=1, dtype=np.float32)
            yield block


def _rebin_power(freqs, power, target_freqs):
    """Average PSD bins onto a coarser, fixed frequency grid."""
    idx = np.searchsorted(freqs, target_freqs)
    bounds = np.concatenate(([0], idx))
    out = np.empty(len(target_freqs), dtype=np.float64)
    for i in range(len(target_freqs)):
        lo, hi = bounds[i], bounds[i + 1]
        if hi <= lo:
            out[i] = 0.0
        else:
            out[i] = power[lo:hi].mean()
    return out


def overview_spectrogram(
    path,
    block_s=10.0,
    max_time_cols=1500,
    freq_grid=None,
    fmax=None,
    nperseg_s=0.25,
):
    """
    Compute a coarse time/frequency power grid for a (possibly huge) WAV file.

    Returns (times, freqs, sxx_db) where sxx_db is power spectral density in
    dB re (full-scale unit)^2 / Hz, averaged onto a coarse grid:
      - one time column per ~duration/max_time_cols seconds (capped),
      - `len(freq_grid)` frequency rows (default: 256 linear bins).
    Peak memory use is ~2 blocks of audio (few tens of MB), independent of
    file size.
    """
    info = sf.info(path)
    fs = info.samplerate
    if fmax is None:
        fmax = fs / 2
    if freq_grid is None:
        freq_grid = np.linspace(0, fmax, 257)[1:]  # 256 rows, drop DC

    nperseg = int(2 ** round(np.log2(max(256, nperseg_s * fs))))
    nfft = nperseg * 2
    hop = info.duration / max_time_cols
    hop_s = float(np.clip(hop, 0.5 / fs, block_s))
    hop_samples = max(1, int(round(hop_s * fs)))

    grid = []
    times = []
    t_cursor = 0.0

    for block in _block_generator(path, block_s):
        n = block.shape[0]
        if n < nperseg:
            block = np.pad(block, (0, nperseg - n))
        noverlap = nperseg - hop_samples
        if noverlap < 0 or noverlap >= nperseg:
            noverlap = nperseg // 2
        f, t, sxx = spectrogram(
            block, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
            nfft=nfft, detrend="constant", mode="psd",
        )
        fmask = f <= fmax
        sxx = sxx[fmask]
        f = f[fmask]
        for j in range(sxx.shape[1]):
            grid.append(_rebin_power(f, sxx[:, j], freq_grid))
        times.extend((t_cursor + t).tolist())
        t_cursor += n / fs
        del sxx

    sxx = np.asarray(grid, dtype=np.float32).T  # (freq, time)
    times = np.asarray(times, dtype=np.float64)
    with np.errstate(divide="ignore"):
        sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-18))
    return times, freq_grid, sxx_db


def dba_series(path, window_s=1.0, sensitivity=1.0, lf_comp=False):
    """
    A-weighted equivalent sound pressure level per time window.

    Returns (times, levels_dba). Each value is Leq,A of one `window_s` window
    (e.g. window_s=0.125 gives a value every 125 ms, like "Fast" on a sound
    level meter):
        level = 10*log10( sum(Pxx(f) * 10^(A(f)/10) * df) * sensitivity^2 ) - 20*log10(P_REF)
    with sensitivity = Pa per full-scale unit. Default sensitivity=1.0 gives
    dBFS instead of true dB SPL.

    lf_comp: False = off; True = apply the built-in LF_COMP table; or pass a
    (freqs_hz, corr_db) pair to use a custom table.
    """
    info = sf.info(path)
    fs = info.samplerate
    win = max(1, int(round(window_s * fs)))
    # largest power of two not exceeding the window, so each value
    # integrates exactly window_s seconds
    nperseg = int(2 ** np.floor(np.log2(min(win, fs))))
    window_samples = max(nperseg, win)

    from scipy.signal import welch

    a_hz = np.linspace(0.0, fs / 2.0, int(fs) + 1)  # 1 Hz resolution
    a_lin_1hz = 10.0 ** (a_weighting_db(a_hz) / 10.0)
    a_lin_1hz[0] = 0.0  # kill DC

    if lf_comp is True:
        lf_f, lf_db = LF_COMP_FREQS, LF_COMP_DB
    elif isinstance(lf_comp, (tuple, list)) and len(lf_comp) == 2:
        lf_f = np.asarray(lf_comp[0], dtype=float)
        lf_db = np.asarray(lf_comp[1], dtype=float)
    else:
        lf_f = None

    # Welch frequency grid is deterministic; build per-bin weights once.
    f_grid = np.fft.rfftfreq(nperseg, 1.0 / fs)
    fmask = (f_grid > 0) & (f_grid <= fs / 2)
    weight = np.interp(f_grid[fmask], a_hz, a_lin_1hz)
    if lf_f is not None:
        weight = weight * 10.0 ** (lf_comp_gain_db(f_grid[fmask], lf_f, lf_db) / 10.0)

    levels = []
    times = []
    t_cursor = 0.0
    half_win = window_samples / 2

    # Block size follows the window so windows shorter than 1 s give a
    # correspondingly finer time resolution (one value per window).
    for block in _block_generator(path, window_s):
        n = block.shape[0]
        if n < window_samples:
            block = np.pad(block, (0, window_samples - n))
        # Welch PSD of this window (average of overlapping segments).
        seg = block[:window_samples]
        f, pxx = welch(
            seg, fs=fs, window="hann", nperseg=nperseg,
            noverlap=nperseg // 2, nfft=nperseg, detrend="constant",
        )
        df = fs / nperseg
        band_power = np.sum(pxx[fmask] * weight) * df
        p_a = band_power * sensitivity ** 2
        level = 10.0 * np.log10(max(p_a, 1e-24)) - 20.0 * np.log10(P_REF)
        levels.append(level)
        times.append(t_cursor + half_win / fs)
        t_cursor += n / fs

    return np.asarray(times), np.asarray(levels)


def leq_dba(path, sensitivity=1.0, lf_comp=False):
    """Overall equivalent continuous A-weighted level of the whole file."""
    t, lvl = dba_series(path, window_s=1.0, sensitivity=sensitivity,
                        lf_comp=lf_comp)
    if lvl.size == 0:
        return np.nan
    return 10.0 * np.log10(np.mean(10.0 ** (lvl / 10.0)))


def analyze_file(path, out_dir=None, block_s=10.0, window_s=1.0,
                 sensitivity=1.0, fmax=None, show=False, lf_comp=False):
    """
    Full analysis of one WAV: overview spectrogram + dBA-vs-time graph.

    Saves `<stem>_result.png` next to the file (or in out_dir) and returns a
    summary dict. Never keeps the raw audio in memory.
    """
    import matplotlib.pyplot as plt
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    path = Path(path)
    info = sf.info(path)
    start = file_start_time(path)
    t_spec, f_spec, sxx_db = overview_spectrogram(
        path, block_s=block_s, fmax=fmax
    )
    t_lvl, lvl = dba_series(path, window_s=window_s, sensitivity=sensitivity,
                            lf_comp=lf_comp)
    leq = 10.0 * np.log10(np.mean(10.0 ** (lvl / 10.0))) if lvl.size else np.nan

    if start is not None:
        t_spec = seconds_to_datetimes(start, t_spec)
        t_lvl = seconds_to_datetimes(start, t_lvl)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.8, 7), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    fig.subplots_adjust(left=0.08, right=0.89, top=0.93, bottom=0.08, hspace=0.12)

    # Colorbar only beside the spectrogram; an invisible spacer of the same
    # size is reserved beside the SPL graph so both plots keep equal widths.
    divider1 = make_axes_locatable(ax1)
    cax = divider1.append_axes("right", size="4%", pad=0.15)
    divider2 = make_axes_locatable(ax2)
    spacer = divider2.append_axes("right", size="4%", pad=0.15)
    spacer.axis("off")
    spacer.set_visible(False)

    vmax = sxx_db.max()
    im = ax1.pcolormesh(
        t_spec, f_spec / 1000.0, sxx_db, shading="auto",
        cmap="viridis", vmin=vmax - 80.0, vmax=vmax, rasterized=True,
    )
    fig.colorbar(im, cax=cax, label="PSD [dB re FS²/Hz]")
    ax1.set_ylabel("Frequency [kHz]")
    when = f"  |  start {start:%Y-%m-%d %H:%M:%S}" if start else ""
    ax1.set_title(
        f"{path.name}{when}  |  {info.duration:.1f} s, "
        f"{info.samplerate} Hz, {info.channels} ch"
    )

    ax2.plot(t_lvl, lvl, lw=0.8, color="tab:red")
    ax2.axhline(leq, ls="--", lw=1, color="k",
                label=f"Leq,A = {leq:.1f} dBA{'(FS)' if sensitivity == 1.0 else ''}")
    ax2.set_ylabel("A-weighted SPL [dB]")
    ax2.set_xlabel("Time [s]")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    title = ("dB(FS) units \u2014 set `sensitivity` (Pa/FS) for true dB SPL"
             if sensitivity == 1.0 else
             f"Calibrated: sensitivity = {sensitivity:.3g} Pa/FS")
    if lf_comp:
        title += " + LF compensation (25\u2013500 Hz table)"
    fig.suptitle(title, y=0.99, fontsize=9)

    for ax in (ax1, ax2):
        if start is not None:
            locator = AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))

    out_png = None
    if not show:
        out_dir = Path(out_dir) if out_dir else path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_png = out_dir / f"{path.stem}_result.png"
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
    else:
        plt.show()

    return {
        "file": str(path),
        "duration_s": round(info.duration, 2),
        "samplerate_hz": info.samplerate,
        "channels": info.channels,
        "leq_dba": round(float(leq), 1),
        "laf_max_db": round(float(lvl.max()), 1) if lvl.size else np.nan,
        "plot": str(out_png) if out_png else None,
        "figure": fig if show else None,
    }


def analyze_folder(folder, out_dir=None, recursive=False, block_s=10.0,
                   window_s=1.0, sensitivity=1.0, fmax=None, show=False,
                   lf_comp=False):
    """Analyze every WAV in a folder; returns a list of summary dicts."""
    results = []
    for p in list_wav_files(folder, recursive=recursive):
        results.append(
            analyze_file(p, out_dir=out_dir, block_s=block_s,
                         window_s=window_s, sensitivity=sensitivity,
                         fmax=fmax, show=show, lf_comp=lf_comp)
        )
    return results
