"""
Interactive audio playback for inspected WAV files.

This module is extracted from wav_analysis_workflow.ipynb (playback section)
so that the notebook and the Voila app (audio_app.ipynb) share one
implementation instead of keeping separate copies in sync.

`PlayerPanel` bundles the widgets for one WAV file:
- a gain slider ("Förstärkning"),
- a play button that reads the current zoom of the spectrogram figure and
  plays exactly that time/frequency span (bandpass filtered),
- a `SyncedPlayer` anywidget: transport controls and a mini SPL overview
  (red span band + live position dot) rendered in the browser, with the dot
  driven by the audio element's own clock, so pause and seeking stay in sync
  without kernel round-trips.

Without `anywidget` the panel falls back to a plain audio widget.
"""

import base64
import io
from pathlib import Path

import ipywidgets as widgets
import matplotlib.dates as mdates
import numpy as np
import soundfile as sf
from IPython.display import Audio, clear_output
from scipy import signal

from audio_analysis import dba_series, file_start_time

try:
    import anywidget
    import traitlets
    HAVE_ANYWIDGET = True
except ImportError:
    HAVE_ANYWIDGET = False

MAX_PLAY_S = 60.0   # playback cap: longer zoom spans are truncated
PAD_S = 1.0         # filter padding to reduce edge artefacts

# Fully synced audio player (anywidget): transport controls, the mini SPL
# overview and the red position dot are drawn entirely in the browser. The
# dot is driven by the audio element's own clock, so playback, pause and
# seeking are always in sync and the Python kernel is never involved while
# audio plays (the SPL graph stays responsive).
PLAYER_ESM = """
function render({ model, el }) {
  el.style.fontFamily = "var(--jp-ui-font-family, sans-serif)";

  const audio = new Audio();
  audio.preload = "auto";
  const b64 = model.get("audio_b64");
  if (b64) audio.src = "data:audio/wav;base64," + b64;

  // --- controls row ---
  const controls = document.createElement("div");
  controls.style.cssText =
    "display:flex;gap:8px;align-items:center;margin:2px 0;flex-wrap:wrap;";

  const playBtn = document.createElement("button");
  playBtn.textContent = "▶ Spela";
  playBtn.style.cssText = "min-width:92px;padding:2px 10px;";

  const stopBtn = document.createElement("button");
  stopBtn.textContent = "⏹ Stoppa";
  stopBtn.style.cssText = "min-width:92px;padding:2px 10px;";

  const volLabel = document.createElement("span");
  volLabel.textContent = " Volym:";
  const vol = document.createElement("input");
  vol.type = "range"; vol.min = "0"; vol.max = "100"; vol.value = "100";
  vol.style.width = "120px";

  const readout = document.createElement("span");
  readout.style.cssText = "margin-left:8px;font-size:12px;white-space:nowrap;";

  controls.append(playBtn, stopBtn, volLabel, vol, readout);

  // --- mini SPL overview canvas ---
  const canvas = document.createElement("canvas");
  canvas.style.cssText =
    "width:100%;height:140px;cursor:crosshair;" +
    "border:1px solid #ccc;border-radius:4px;";
  const ctx = canvas.getContext("2d");

  el.append(controls, canvas);

  const START_SOD = () => model.get("start_sod");  // seconds of day, -1 = unknown
  const FILE_DUR  = () => model.get("file_dur");
  const T_START   = () => model.get("t_start");
  const SPAN_DUR  = () => model.get("span_dur");
  const X_MARGIN  = () => model.get("x_margin");  // margin as fraction of span

  function fileTime(t) {          // t = seconds within the file
    const sod = START_SOD();
    if (sod < 0) return null;
    let s = ((sod + t) % 86400 + 86400) % 86400;
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = Math.floor(s % 60);
    const p = (n) => String(n).padStart(2, "0");
    return p(h) + ":" + p(m) + ":" + p(sec);
  }

  function fmtPos(t) {
    const mm = Math.floor(t / 60), ss = Math.floor(t % 60);
    const rel = mm + ":" + String(ss).padStart(2, "0");
    const c = fileTime(t);
    return c ? rel + "  (kl " + c + ")" : rel;
  }

  function geom() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) ||
        canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: w, h: h, ml: 48, mr: 10, mt: 20, mb: 20 };
  }

  // x-axis window: the selected span plus a margin on each side (20% of
  // the span by default), clamped to the file; full file before any span
  // is loaded.
  function view() {
    const dur = Math.max(FILE_DUR(), 1e-6);
    const t0 = T_START(), sd = SPAN_DUR();
    if (sd <= 0) return [0, dur];
    const m = Math.max(X_MARGIN(), 0) * sd;
    return [Math.max(0, t0 - m), Math.min(dur, t0 + sd + m)];
  }

  function xOf(t, g, v) {
    return g.ml + ((t - v[0]) / ((v[1] - v[0]) || 1)) * (g.w - g.ml - g.mr);
  }
  function yOf(v, g, vmin, vmax) {
    return g.h - g.mb - ((v - vmin) / ((vmax - vmin) || 1)) * (g.h - g.mt - g.mb);
  }

  function lvlAt(ct, cl, t) {
    if (!ct.length) return 0;
    if (t <= ct[0]) return cl[0];
    if (t >= ct[ct.length - 1]) return cl[ct.length - 1];
    let lo = 0, hi = ct.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (ct[mid] < t) lo = mid; else hi = mid;
    }
    const f = (t - ct[lo]) / ((ct[hi] - ct[lo]) || 1);
    return cl[lo] + f * (cl[hi] - cl[lo]);
  }

  // cached polyline (Path2D), rebuilt only when data, view or size change -
  // keeps redraws cheap now that the curve has full WINDOW_S resolution
  let curvePath = null, curveKey = "";

  function draw() {
    const g = geom();
    const v = view();
    const ct = model.get("curve_t"), cl = model.get("curve_lvl");
    ctx.clearRect(0, 0, g.w, g.h);

    let vmin = Infinity, vmax = -Infinity;
    for (const v of cl) { if (v < vmin) vmin = v; if (v > vmax) vmax = v; }
    if (!isFinite(vmin)) { vmin = 0; vmax = 1; }
    const pad = Math.max(0.5, (vmax - vmin) * 0.1);
    vmin -= pad; vmax += pad;

    // axes
    ctx.strokeStyle = "#999"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(g.ml, g.mt);
    ctx.lineTo(g.ml, g.h - g.mb);
    ctx.lineTo(g.w - g.mr, g.h - g.mb);
    ctx.stroke();

    // x ticks as real clock time when the start time is known
    ctx.fillStyle = "#666"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
    for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
      const t = v[0] + frac * (v[1] - v[0]);
      const x = xOf(t, g, v);
      ctx.beginPath();
      ctx.moveTo(x, g.h - g.mb); ctx.lineTo(x, g.h - g.mb + 4); ctx.stroke();
      const lbl = fileTime(t) || (t.toFixed(0) + " s");
      ctx.fillText(lbl, Math.min(Math.max(x, g.ml + 20), g.w - g.mr - 20),
                    g.h - g.mb + 14);
    }
    ctx.textAlign = "right";
    for (const v of [vmin, vmax]) {
      ctx.fillText(v.toFixed(0), g.ml - 6, yOf(v, g, vmin, vmax) + 4);
    }

    // SPL curve (Path2D-cached)
    if (ct.length > 1) {
      const key = [ct.length, cl[0], cl[cl.length - 1], v[0], v[1],
                   g.w, g.h, vmin, vmax].join("|");
      if (key !== curveKey) {
        curveKey = key;
        curvePath = new Path2D();
        for (let i = 0; i < ct.length; i++) {
          const x = xOf(ct[i], g, v), y = yOf(cl[i], g, vmin, vmax);
          if (i === 0) curvePath.moveTo(x, y); else curvePath.lineTo(x, y);
        }
      }
      ctx.strokeStyle = "#444"; ctx.lineWidth = 1.2;
      ctx.stroke(curvePath);
    }

    // red band for the played span
    const t0 = T_START(), sd = SPAN_DUR();
    if (sd > 0) {
      const x0 = xOf(t0, g, v), x1 = xOf(t0 + sd, g, v);
      ctx.fillStyle = "rgba(214, 39, 40, 0.18)";
      ctx.fillRect(x0, g.mt, Math.max(2, x1 - x0), g.h - g.mt - g.mb);
    }

    // red dot at the current playback position (audio element's own clock)
    const cur = t0 + (isFinite(audio.duration) ? audio.currentTime : 0);
    ctx.fillStyle = "rgb(214, 39, 40)";
    ctx.beginPath();
    ctx.arc(xOf(Math.min(Math.max(cur, v[0]), v[1]), g, v),
            yOf(lvlAt(ct, cl, cur), g, vmin, vmax), 5, 0, 2 * Math.PI);
    ctx.fill();

    // title + position readout
    ctx.fillStyle = "#333"; ctx.textAlign = "left";
    ctx.fillText("Uppspelningsläge (röd band = spelat intervall, prick = aktuell position)",
                 g.ml, g.mt - 7);
    readout.textContent = "Position: " + fmtPos(cur);
  }

  // --- transport ---
  let lastSync = 0;
  function tick() {
    draw();
    const now = performance.now();
    if (now - lastSync > 500) {
      lastSync = now;
      model.set("clock", T_START() + audio.currentTime);
      model.save_changes();
    }
    if (!audio.paused) requestAnimationFrame(tick);
  }

  playBtn.onclick = () => { if (audio.paused) audio.play(); else audio.pause(); };
  stopBtn.onclick = () => { audio.pause(); audio.currentTime = 0; draw(); };
  audio.onplay  = () => { playBtn.textContent = "⏸ Pausa"; requestAnimationFrame(tick); };
  audio.onpause = () => { playBtn.textContent = "▶ Spela"; draw(); };
  audio.onseeked = () => draw();
  audio.onloadedmetadata = () => draw();
  vol.oninput = () => { audio.volume = vol.value / 100; };

  // click on the overview curve seeks
  canvas.onclick = (ev) => {
    const g = geom();
    const v = view();
    const rect = canvas.getBoundingClientRect();
    const frac = ((ev.clientX - rect.left) - g.ml) / (g.w - g.ml - g.mr);
    if (frac >= 0 && frac <= 1) {
      const clickT = v[0] + frac * (v[1] - v[0]);
      const target = Math.min(Math.max(clickT - T_START(), 0),
                              isFinite(audio.duration) ? audio.duration : 0);
      audio.currentTime = target;
      draw();
    }
  };

  // new audio / data prepared by Python -> reset and redraw
  model.on("change:audio_b64", () => {
    audio.src = "data:audio/wav;base64," + model.get("audio_b64");
    draw();
  });
  model.on("change:curve_t", () => draw());
  model.on("change:curve_lvl", () => draw());
  model.on("change:t_start", () => draw());

  if (window.ResizeObserver) {
    new ResizeObserver(() => draw()).observe(canvas);
  }
  draw();
}
export default { render };
"""

if HAVE_ANYWIDGET:
    class SyncedPlayer(anywidget.AnyWidget):
        """Browser-side audio player with a fully synced position dot.

        All timing and drawing happen in JavaScript; the red dot on the mini
        SPL overview follows the audio element's own clock, so it stays exact
        through pause and seeking. The kernel only receives the position via
        the "clock" trait about twice per second.
        """
        _esm = PLAYER_ESM
        audio_b64 = traitlets.Unicode("").tag(sync=True)
        curve_t = traitlets.List(trait=traitlets.Float()).tag(sync=True)
        curve_lvl = traitlets.List(trait=traitlets.Float()).tag(sync=True)
        t_start = traitlets.Float(0.0).tag(sync=True)
        span_dur = traitlets.Float(0.0).tag(sync=True)
        file_dur = traitlets.Float(0.0).tag(sync=True)
        start_sod = traitlets.Float(-1.0).tag(sync=True)
        clock = traitlets.Float(0.0).tag(sync=True)
        x_margin = traitlets.Float(0.2).tag(sync=True)
        # extra view margin on each side of the played span,
        # as a fraction of the span


class PlayerPanel:
    """Playback widgets for one WAV file, synced to a spectrogram figure.

    `fig` is the (interactive) matplotlib figure created by
    `audio_analysis.analyze_file(..., show=True)`; its first axes' current
    zoom defines the time/frequency span that is played.
    """

    def __init__(self, path, fig=None, sensitivity=1.0, lf_comp=False,
                 window_s=1.0):
        self.path = Path(path)
        info = sf.info(self.path)
        self.fs = info.samplerate
        self.frames = info.frames
        self.dur = info.duration
        self.start = file_start_time(self.path)
        self.fig = fig
        self.sensitivity = sensitivity
        self.lf_comp = lf_comp
        self.window_s = window_s

        self.gain_slider = widgets.FloatSlider(
            value=0, min=0, max=50, step=1,
            description='Förstärkning:',
            readout_format='.0f',
            layout=widgets.Layout(width='450px')
        )
        self.play_button = widgets.Button(
            description='Spela upp valt intervall',
            button_style='success',
            icon='play',
            layout=widgets.Layout(width='220px')
        )
        self.output = widgets.Output()
        self.play_button.on_click(lambda b: self.play())

        # The mini SPL overview + transport live inside the SyncedPlayer
        # widget (browser side). The red dot follows the audio element's own
        # clock, so it stays in sync through pause and seeking without any
        # kernel round-trips.
        if HAVE_ANYWIDGET:
            mini_t, mini_lvl = dba_series(self.path, window_s=window_s,
                                          sensitivity=sensitivity,
                                          lf_comp=lf_comp)
            if self.start is not None:
                start_sod = (self.start.hour * 3600 + self.start.minute * 60
                             + self.start.second
                             + self.start.microsecond / 1e6)
            else:
                start_sod = -1.0
            self.player = SyncedPlayer(
                curve_t=[float(t) for t in mini_t],
                curve_lvl=[float(v) for v in mini_lvl],
                t_start=0.0,
                span_dur=0.0,
                file_dur=float(self.dur),
                start_sod=float(start_sod),
            )
            self.widget = widgets.VBox(
                [self.gain_slider, self.play_button, self.output, self.player])
        else:
            self.player = None
            self.widget = widgets.VBox(
                [self.gain_slider, self.play_button, self.output])

    def current_zoom(self):
        """(t_span_seconds, f_span_hz) currently shown in the spectrogram."""
        if self.fig is not None:
            ax = self.fig.axes[0]
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            if self.start is not None:
                t0 = (mdates.num2date(x0).replace(tzinfo=None)
                      - self.start).total_seconds()
                t1 = (mdates.num2date(x1).replace(tzinfo=None)
                      - self.start).total_seconds()
            else:
                t0, t1 = x0, x1
            return (t0, t1), (y0 * 1000.0, y1 * 1000.0)
        return (0.0, self.dur), (0.0, self.fs / 2)

    def play(self):
        """Play the spectrogram's current zoom span (filtered + gain)."""
        with self.output:
            clear_output(wait=True)

            (t_min, t_max), (f_min, f_max) = self.current_zoom()
            t_min = max(0.0, min(t_min, t_max))
            t_max = min(self.dur, max(t_min, t_max))

            if t_max - t_min > MAX_PLAY_S:
                print(f"Tidsintervallet ({t_max - t_min:.1f} s) begränsas till "
                      f"{MAX_PLAY_S:.0f} s för uppspelning.")
                t_max = t_min + MAX_PLAY_S
            if t_max - t_min <= 0:
                print("Det valda tidsintervallet är tomt.")
                return

            low = max(f_min, 1.0)
            high = min(f_max, self.fs / 2 * 0.999)
            if low >= high:
                print("Ogiltigt frekvensintervall.")
                return

            # Läs endast utsnittet (med filtermarginal) från disken –
            # minnesanvändningen skalar inte med filstorleken.
            i0 = max(0, int((t_min - PAD_S) * self.fs))
            i1 = min(self.frames, int(np.ceil((t_max + PAD_S) * self.fs)))
            x, _ = sf.read(self.path, start=i0, stop=i1, dtype="float32",
                           always_2d=True)
            x = x.mean(axis=1, dtype=np.float32)

            # Bandpassfilter (hoppas över om hela frekvensområdet redan visas)
            if low > 1.0 or high < self.fs / 2 * 0.99:
                sos = signal.butter(6, [low, high], btype="bandpass",
                                    fs=self.fs, output="sos")
                try:
                    x = signal.sosfiltfilt(sos, x)
                except ValueError as e:
                    print(f"Kunde inte filtrera ljudet: {e}")
                    return

            # Klipp bort filtermarginalen
            a = max(0, int(t_min * self.fs) - i0)
            b = min(len(x), int(np.ceil(t_max * self.fs)) - i0)
            audio_segment = x[a:b].copy()
            if len(audio_segment) == 0:
                print("Inget ljud finns i det valda intervallet.")
                return

            peak_before = np.max(np.abs(audio_segment))
            if peak_before == 0:
                print("Signalen innehåller bara nollor.")
                return

            gain_db = self.gain_slider.value
            audio_amplified = audio_segment * 10 ** (gain_db / 20)
            if np.max(np.abs(audio_amplified)) > 1:
                audio_amplified /= np.max(np.abs(audio_amplified))
            actual_gain_db = 20 * np.log10(
                np.max(np.abs(audio_amplified)) / peak_before)

            print(f"Ursprunglig toppnivå: {20 * np.log10(peak_before):.2f} dBFS")
            print(f"Frekvens: {low:.0f}–{high:.0f} Hz | "
                  f"Tid: {t_min:.2f}–{t_max:.2f} s")
            print(f"Begärd förstärkning: +{gain_db:.1f} dB | "
                  f"Faktisk: {actual_gain_db:.2f} dB")
            if actual_gain_db < gain_db - 0.01:
                print("VARNING: Signalen har begränsats för att undvika klippning.")

            if HAVE_ANYWIDGET:
                # Encode the prepared excerpt as 16-bit WAV and hand it to the
                # synced player; the browser takes over from here.
                buf = io.BytesIO()
                sf.write(buf, audio_amplified, self.fs, format="WAV",
                         subtype="PCM_16")
                self.player.audio_b64 = base64.b64encode(
                    buf.getvalue()).decode("ascii")
                self.player.t_start = float(t_min)
                self.player.span_dur = float(t_max - t_min)
                self.player.clock = float(t_min)
            else:
                # Fallback when anywidget is not installed: plain audio widget.
                display(Audio(audio_amplified, rate=self.fs, normalize=False))
