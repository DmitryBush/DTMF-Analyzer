"""
Отчёт анализа одного DTMF-кадра (режим --once).

Каждый график — в ОТДЕЛЬНОМ окне (и отдельным PNG при сохранении):
  1. Сигнал вокруг выбранного кадра (короткое окно, кадр хорошо виден);
  2. Отсчёты сигнала крупным планом (видно синусоиду и точки-отсчёты);
  3. Спектр: линия + точки-бины, пунктиры DTMF, две метки-победителя;
  4. Двусторонний спектр и его копии на ±fs.

Клавиши (в любом окне): R — перезахват, S — сохранить, Q/Esc — выход.
Зависимости: numpy + matplotlib + stdlib.
"""
from __future__ import annotations

import json
import logging
import os
import wave
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import KeyEvent
from numpy.typing import NDArray

from config import Config, DTMF_HIGH_FREQS, DTMF_LOW_FREQS
from dsp_utils import DB_FLOOR, amplitude_spectrum, clip_percent, measure_peak, rms

logger: logging.Logger = logging.getLogger("dtmf.analysis_view")

# DejaVu Sans входит в matplotlib (новых пакетов не нужно), кириллица есть;
# unicode_minus=False — обычный дефис вместо U+2212.
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

DTMF_FREQS: List[int] = sorted(set(DTMF_LOW_FREQS + DTMF_HIGH_FREQS))
_SAFE_NAMES: Dict[str, str] = {"*": "star", "#": "hash", "?": "none", " ": ""}


def _json_safe(obj: Any) -> Any:
    """Рекурсивно привести numpy-типы к встроенным (для json.dump)."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class AnalysisView:
    """
    Отчёт по одному кадру: 4 отдельных окна.

    cfg          — конфигурация;
    context_data — контекст (~1 с);
    frame_data   — аналитический кадр (N = 2^n);
    meta         — метаданные детектора (last_meta / measure());
    frame_offset — индекс начала кадра внутри контекста.
    """

    # (заголовок окна, метод отрисовки, суффикс файла)
    _WINDOWS: Tuple[Tuple[str, str, str], ...] = (
        ("DTMF — сигнал", "_draw_overview", "1_signal"),
        ("DTMF — отсчёты", "_draw_zoom", "2_samples"),
        ("DTMF — спектр", "_draw_spectrum", "3_spectrum"),
        ("DTMF — двусторонний спектр", "_draw_educational", "4_two_sided"),
    )

    def __init__(self, cfg: Config, context_data: NDArray, frame_data: NDArray,
                 meta: Optional[Dict] = None, device_name: str = "default",
                 frame_offset: Optional[int] = None) -> None:
        self._cfg = cfg
        self._context = np.asarray(context_data, dtype=np.float64).ravel()
        self._frame = np.asarray(frame_data, dtype=np.float64).ravel()
        self._meta: Dict = dict(meta or {})
        self._device_name = str(device_name)
        N, N_ctx = len(self._frame), len(self._context)
        self._offset = int(frame_offset) if frame_offset is not None else max(0, N_ctx - N)
        self._offset = max(0, min(self._offset, max(0, N_ctx - N)))
        self._figs: List[plt.Figure] = []
        self._axes: List[plt.Axes] = []
        self._meas: Dict[str, Any] = {}
        self._saved_path: Optional[str] = None
        self._saved_paths: List[str] = []

    # ---------------- вычисления ----------------
    def _spectrum(self, two_sided: bool = False):
        return amplitude_spectrum(self._frame, self._cfg.sample_rate,
                                  two_sided=two_sided, dc_block=self._cfg.dc_block)

    def measurements(self) -> Dict[str, Any]:
        """Измерения по ТОМУ ЖЕ кадру, что нарисован (для JSON и таблицы в записку)."""
        fs, N = self._cfg.sample_rate, len(self._frame)
        freqs, mag_db, _ = self._spectrum()
        out: Dict[str, Any] = {
            "N": N, "fs": fs, "df": fs / N, "frame_ms": 1000.0 * N / fs,
            "T_us": 1e6 / fs, "bins_rfft": N // 2 + 1,
            "power_of_two": (N & (N - 1)) == 0,
            "rms": rms(self._frame),
            "clip_percent": clip_percent(self._frame, self._cfg.clip_threshold),
            "frame_offset": self._offset,
            "peaks": {},
        }
        for f in (self._meta.get("low_freq", 0), self._meta.get("high_freq", 0)):
            if f:
                out["peaks"][str(f)] = measure_peak(freqs, mag_db, float(f),
                                                    self._cfg.peak_search_hz)
        return out

    def _db_ylim(self, mag_db: NDArray) -> Tuple[float, float]:
        return DB_FLOOR, max(5.0, float(np.max(mag_db)) + 8.0)

    # ---------------- окно 1: сигнал вокруг кадра ----------------
    def _draw_overview(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        win_ms = float(getattr(self._cfg, "overview_ms", 300.0))
        half = int(round(win_ms * fs / 2000.0))
        center = self._offset + N // 2
        lo = max(0, center - half)
        hi = min(len(self._context), center + half)
        lo = min(lo, self._offset)                       # кадр обязан влезть целиком
        hi = max(hi, min(len(self._context), self._offset + N))
        if hi <= lo:
            lo, hi = 0, len(self._context)
        t = np.arange(lo, hi, dtype=np.float64) / fs * 1e3
        seg = self._context[lo:hi]
        ax.plot(t, seg, color="#1f77b4", lw=0.9)
        t0 = self._offset / fs * 1e3
        t1 = (self._offset + N) / fs * 1e3
        ax.axvspan(t0, t1, color="red", alpha=0.15, label=f"кадр {N / fs * 1e3:.0f} мс")
        for x in (t0, t1):
            ax.axvline(x, color="red", lw=1.0, alpha=0.6)
        ax.axhline(0.0, color="gray", lw=0.5, alpha=0.5)
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_xlabel("Время, мс")
        ax.set_ylabel("Амплитуда")
        ax.set_title("1. Сигнал: какой участок взят для анализа")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
        ax.text(0.02, 0.96,
                f"окно обзора: {win_ms:.0f} мс\n"
                f"кадр: {t0:.0f}…{t1:.0f} мс ({N} отсчётов)\n"
                f"RMS кадра: {rms(self._frame):.4f}\n"
                f"порог: {self._meta.get('threshold', self._cfg.energy_threshold):.4f}\n"
                f"шум. пол: {self._meta.get('noise_floor', 0.0):.4f}",
                transform=ax.transAxes, fontsize=8, va="top", family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))

    # ---------------- окно 2: отсчёты крупным планом ----------------
    def _draw_zoom(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        T = 1.0 / fs
        zoom_ms = float(getattr(self._cfg, "zoom_ms", 10.0))
        n_show = max(8, min(N, int(round(zoom_ms * fs / 1000.0))))
        t = np.arange(n_show, dtype=np.float64) / fs * 1e3
        y = self._frame[:n_show]
        ax.plot(t, y, color="#1f77b4", lw=1.0, alpha=0.9)
        if self._cfg.show_samples:
            ax.plot(t, y, linestyle="none", marker="o", markersize=5,
                    color="#ff7f00", zorder=5)
        ax.axhline(0.0, color="gray", lw=0.6, alpha=0.6)
        ax.set_xlim(0.0, float(t[-1]))
        pad = max(0.05, float(np.max(np.abs(y))) * 0.15)
        ax.set_ylim(float(np.min(y)) - pad, float(np.max(y)) + pad)
        ax.set_xlabel("Время, мс")
        ax.set_ylabel("Амплитуда")
        ax.set_title("2. Отсчёты сигнала крупным планом")
        ax.grid(True, alpha=0.3)
        pow2 = f" = 2^{N.bit_length() - 1}" if (N & (N - 1)) == 0 else " (не 2^n!)"
        clip = clip_percent(self._frame, self._cfg.clip_threshold)
        ax.text(0.02, 0.96,
                f"показано {n_show} из {N} отсчётов ({zoom_ms:.0f} мс)\n"
                f"N = {N}{pow2}\n"
                f"T = 1/fs = {T * 1e6:.1f} мкс\n"
                f"N·T = {N * T * 1e3:.1f} мс\n"
                f"Δf = 1/(N·T) = {fs / N:.2f} Гц",
                transform=ax.transAxes, fontsize=8, va="top", family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
        ax.text(0.98, 0.96, f"CLIP {clip:.2f}%\n(по всему кадру)",
                transform=ax.transAxes, fontsize=9, ha="right", va="top",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.25",
                          facecolor="lightcoral" if clip > 0 else "lightgreen", alpha=0.9))

    # ---------------- окно 3: рабочий спектр ----------------
    def _draw_spectrum(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        freqs, mag_db, _ = self._spectrum()
        ax.plot(freqs, mag_db, color="#1f77b4", lw=0.9, zorder=3)
        ax.plot(freqs, mag_db, linestyle="none", marker=".", markersize=3,
                color="#1f77b4", alpha=0.5, zorder=3)
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Уровень, дБ (0 дБ = синус амплитуды 1)")
        ax.set_title("3. Спектр: две частоты, из которых состоит сигнал")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.0, fs / 2.0)
        ax.set_ylim(*self._db_ylim(mag_db))
        for f in DTMF_FREQS:
            ax.axvline(f, color="gray", ls=":", alpha=0.45, lw=0.8)
            ax.text(f, ax.get_ylim()[0] + 3, str(f), rotation=90, fontsize=7,
                    color="gray", va="bottom", ha="right")
        for key, color, marker, tag in (("low_freq", "red", "v", "низ"),
                                        ("high_freq", "blue", "^", "верх")):
            f = int(self._meta.get(key, 0) or 0)
            if not f:
                continue
            m = measure_peak(freqs, mag_db, float(f), self._cfg.peak_search_hz)
            ax.plot(m["f_hat"], m["level_db"], marker=marker, color=color,
                    markersize=11, zorder=6, label=f"{f} Гц ({tag})")
        if self._meta.get("low_freq") or self._meta.get("high_freq"):
            ax.legend(fontsize=9, loc="upper right")
        ax.text(0.02, 0.03,
                f"Δf = {fs / N:.2f} Гц   бинов = {N // 2 + 1}\n"
                f"Найквист = {fs / 2:.0f} Гц   допуск ±{self._cfg.freq_tolerance_pct:.1f} %\n"
                f"окно Ханна, DC убран",
                transform=ax.transAxes, fontsize=8, va="bottom", family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    # ---------------- окно 4: двусторонний спектр ----------------
    def _draw_educational(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        f_full, db_full, _ = self._spectrum(two_sided=True)
        f_one, db_one, _ = self._spectrum(two_sided=False)
        ax.plot(f_full, db_full, color="#2ca02c", lw=1.0, label="основной спектр (N бинов)")
        for shift in (-fs, fs):
            ax.plot(f_full + shift, db_full, ls="--", lw=0.8, color="#2ca02c",
                    alpha=0.55, label="копия на ±fs" if shift == fs else None)
        ax.axvline(0, color="gray", ls="--", alpha=0.5, lw=0.8)
        for x in (-fs / 2, fs / 2):
            ax.axvline(x, color="gray", ls="--", alpha=0.6)
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Уровень, дБ")
        ax.set_title("4. Тот же спектр от −fs до +fs и его повторения")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-1.5 * fs, 1.5 * fs)
        ax.set_ylim(*self._db_ylim(db_full))
        delta = None
        f0 = int(self._meta.get("low_freq", 0) or 0)
        if f0:
            i_one = int(np.argmin(np.abs(f_one - f0)))
            i_two = int(np.argmin(np.abs(f_full - f0)))
            delta = float(db_one[i_one] - db_full[i_two])
        txt = (f"шаг по частоте Δf = 1/(N·T) = {fs / N:.2f} Гц\n"
               f"границы Найквиста ±1/(2T) = ±{fs / 2:.0f} Гц\n"
               f"период копий 1/T = fs = {fs} Гц\n"
               f"односторонний спектр: N/2+1 = {N // 2 + 1} бинов")
        if delta is not None:
            txt += f"\nодносторонний = ×2 по амплитуде: +{delta:.2f} дБ"
        ax.text(0.02, 0.96, txt, transform=ax.transAxes, fontsize=8, va="top",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
        ax.legend(fontsize=9, loc="upper right")

    # ---------------- общая подпись под каждым окном ----------------
    def _add_footer(self, fig: plt.Figure) -> None:
        m, fs, N = self._meta, self._cfg.sample_rate, len(self._frame)
        symbol = m.get("symbol") or m.get("candidate") or "?"
        peaks = self._meas.get("peaks", {})
        parts = [f"символ: {symbol}"]
        for f, p in peaks.items():
            parts.append(f"{f} Гц → {p['f_hat']:.1f} Гц ({p['err_pct']:+.2f} %)")
        parts.append(f"twist {m.get('twist_db', 0.0):+.1f} дБ")
        parts.append(f"margin {m.get('margin_db', 0.0):.0f} дБ")
        line1 = " | ".join(parts)
        line2 = (f"N={N}, fs={fs} Гц, Δf={fs / N:.2f} Гц, кадр {1000.0 * N / fs:.0f} мс"
                 f" | {m.get('algorithm', self._cfg.algorithm)}"
                 f" | {self._device_name}"
                 f" | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        fig.text(0.5, 0.012, line1 + "\n" + line2, ha="center", va="bottom",
                 fontsize=8, family="monospace",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.85))

    # ---------------- показ / клавиши / сохранение ----------------
    def show(self) -> None:
        """Создать по отдельному окну на каждый график (не блокирует)."""
        self.close()
        self._meas = self.measurements()
        figsize = tuple(getattr(self._cfg, "window_figsize", (9.5, 5.5)))
        dpi = int(getattr(self._cfg, "report_dpi", 100))
        for title, method, _suffix in self._WINDOWS:
            if method == "_draw_educational" and not self._cfg.show_two_sided:
                continue
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            getattr(self, method)(ax)
            self._add_footer(fig)
            fig.tight_layout(rect=[0, 0.085, 1, 1])
            try:
                fig.canvas.manager.set_window_title(title)
            except Exception:
                pass
            self._figs.append(fig)
            self._axes.append(ax)

    def wait_for_key(self, save_dir: Optional[str] = None) -> str:
        """
        Показать все окна и ждать клавишу в любом из них:
        'r' — перезахват, 's' — сохранить, 'q'/Esc — выход.
        Отчёт сохраняется ДО закрытия окон.
        """
        if not self._figs:
            return "q"
        holder: List[str] = [""]

        def _on_key(event: KeyEvent) -> None:
            if event.key in ("r", "R", "s", "S", "q", "Q", "escape"):
                holder[0] = event.key
                if event.key in ("s", "S") and save_dir:
                    try:
                        self._saved_path = self.save_report(save_dir)
                    except Exception as exc:
                        logger.error("Не удалось сохранить отчёт: %s", exc)
                for fig in list(self._figs):
                    plt.close(fig)

        for fig in self._figs:
            fig.canvas.mpl_connect("key_press_event", _on_key)
        plt.show(block=True)
        return holder[0] or "q"

    @property
    def saved_path(self) -> Optional[str]:
        """Путь первого PNG, сохранённого по клавише S."""
        return self._saved_path

    @property
    def saved_paths(self) -> List[str]:
        """Пути всех сохранённых PNG."""
        return list(self._saved_paths)

    def close(self) -> None:
        for fig in self._figs:
            plt.close(fig)
        self._figs = []
        self._axes = []

    def save_report(self, report_dir: str = "reports", save_context: bool = True) -> str:
        """По PNG на каждое окно + WAV кадра (+ WAV контекста) + JSON."""
        if not self._figs:
            self.show()
        os.makedirs(report_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw = str(self._meta.get("symbol") or self._meta.get("candidate") or "none")
        symbol = _SAFE_NAMES.get(raw, raw)
        symbol = "".join(ch for ch in symbol if ch.isalnum()) or "none"
        base = os.path.join(report_dir, f"report_{symbol}_{ts}")
        self._saved_paths = []
        for fig, (_title, _method, suffix) in zip(self._figs, self._WINDOWS):
            path = f"{base}_{suffix}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            self._saved_paths.append(path)

        def _wav(path: str, data: NDArray) -> None:
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self._cfg.sample_rate)
                wf.writeframes((np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

        _wav(base + "_frame.wav", self._frame)
        if save_context and len(self._context):
            _wav(base + "_context.wav", self._context)
        payload = {
            "meta": self._meta,
            "view_measurements": self._meas or self.measurements(),
            "config": {
                "sample_rate": self._cfg.sample_rate, "chunk_size": self._cfg.chunk_size,
                "algorithm": self._cfg.algorithm, "window": "hann",
                "freq_tolerance_pct": self._cfg.freq_tolerance_pct,
                "overview_ms": float(getattr(self._cfg, "overview_ms", 300.0)),
                "zoom_ms": float(getattr(self._cfg, "zoom_ms", 10.0)),
                "frame_select": getattr(self._cfg, "frame_select", "best"),
            },
            "device": self._device_name,
            "timestamp": ts,
        }
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)
        logger.info("Отчёт сохранён: %s_*.png (%d шт.) + WAV + JSON",
                    base, len(self._saved_paths))
        return self._saved_paths[0] if self._saved_paths else base + ".json"