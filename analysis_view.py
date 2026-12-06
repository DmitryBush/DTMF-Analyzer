"""
Статический отчёт анализа одного DTMF-кадра (режим --once).

4 панели:
  1. Обзор          — осциллограмма контекста (~1 с) + выделенный фрейм;
  2. Zoom           — N отсчётов (N = 2^n), T, N*T, CLIP% + врезка ~10 мс,
                      где отдельные отсчёты видны глазами;
  3. Рабочий спектр — линия + точки-бины (пики, не столбы), пунктиры DTMF,
                      измеренные частоты пиков и отклонение в %;
  4. Учебный спектр — двусторонний fftshift, копии на ±fs, аннотации
                      1/(N*T), ±1/(2T), 1/T и соотношение ×2 (+6 dB).

Клавиши: R — перезахват, S — сохранить отчёт, Q/Esc — выход.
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

# DejaVu Sans входит в состав matplotlib (новых пакетов не нужно),
# содержит кириллицу; unicode_minus=False — обычный дефис вместо U+2212.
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
    Отчёт по одному кадру.

    cfg          — конфигурация;
    context_data — контекст (~1 с);
    frame_data   — аналитический кадр (N = 2^n);
    meta         — метаданные детектора (last_meta / measure());
    frame_offset — индекс начала кадра внутри контекста (для честного axvspan).
    """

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
        self._fig: Optional[plt.Figure] = None
        self._axes: List[plt.Axes] = []
        self._saved_path: Optional[str] = None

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

    # ---------------- фигура ----------------
    def _create_figure(self) -> None:
        self._fig, axes = plt.subplots(2, 2, figsize=self._cfg.report_figsize,
                                       dpi=self._cfg.report_dpi)
        symbol = self._meta.get("symbol") or self._meta.get("candidate") or "?"
        self._fig.suptitle(f"DTMF Analysis Report — символ '{symbol}'",
                           fontsize=15, fontweight="bold")
        self._axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    def _draw_overview(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        t = np.arange(len(self._context), dtype=np.float64) / fs * 1e3
        ax.plot(t, self._context, color="#1f77b4", lw=0.6, alpha=0.85)
        start_ms = self._offset / fs * 1e3
        ax.axvspan(start_ms, (self._offset + N) / fs * 1e3, color="red", alpha=0.18,
                   label=f"фрейм {start_ms:.0f}..{start_ms + N / fs * 1e3:.0f} мс")
        ax.set_xlabel("Время (мс)")
        ax.set_ylabel("Амплитуда")
        ax.set_title(f"1. Обзор: контекст {len(self._context) / fs:.2f} с "
                     f"(выбран кадр с максимумом энергии DTMF)")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-1.05, 1.05)
        ax.legend(loc="upper right", fontsize=8)
        ax.text(0.02, 0.95,
                f"RMS кадра: {rms(self._frame):.4f}\n"
                f"порог: {self._meta.get('threshold', self._cfg.energy_threshold):.4f}\n"
                f"шум. пол: {self._meta.get('noise_floor', 0.0):.4f}",
                transform=ax.transAxes, fontsize=8, va="top", family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.85))

    def _draw_zoom(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        T = 1.0 / fs
        t = np.arange(N, dtype=np.float64) / fs * 1e3
        ax.plot(t, self._frame, color="#1f77b4", lw=0.6, alpha=0.8)
        if self._cfg.show_samples:
            ax.plot(t, self._frame, linestyle="none", marker="o", markersize=1.8,
                    color="#ff7f00", alpha=0.7)
        ax.set_xlabel("Время (мс)")
        ax.set_ylabel("Амплитуда")
        ax.grid(True, alpha=0.3)
        pow2 = f" = 2^{N.bit_length() - 1}" if (N & (N - 1)) == 0 else " (не 2^n!)"
        ax.set_title(f"2. Zoom кадра: N={N}{pow2}, T={T * 1e6:.1f} мкс, "
                     f"N·T={N * T * 1e3:.1f} мс")
        clip = clip_percent(self._frame, self._cfg.clip_threshold)
        ax.text(0.02, 0.03,
                f"N = {N}{pow2}\nT = 1/fs = {T * 1e6:.1f} мкс\n"
                f"N·T = {N * T * 1e3:.1f} мс\nΔf = 1/(N·T) = {fs / N:.2f} Гц",
                transform=ax.transAxes, fontsize=8, va="bottom", family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
        ax.text(0.98, 0.03, f"CLIP {clip:.2f}%", transform=ax.transAxes, fontsize=9,
                ha="right", va="bottom", family="monospace",
                bbox=dict(boxstyle="round,pad=0.25",
                          facecolor="lightcoral" if clip > 0 else "lightgreen", alpha=0.9))
        # Врезка: первые ~10 мс — тут отдельные отсчёты действительно видны
        n_ins = max(8, min(N, int(round(self._cfg.zoom_inset_ms * fs / 1000.0))))
        try:
            axi = ax.inset_axes([0.30, 0.55, 0.66, 0.40])
            axi.plot(t[:n_ins], self._frame[:n_ins], color="#1f77b4", lw=0.8)
            axi.plot(t[:n_ins], self._frame[:n_ins], linestyle="none", marker="o",
                     markersize=4, color="#ff7f00")
            axi.set_title(f"врезка {n_ins / fs * 1e3:.0f} мс = {n_ins} отсчётов", fontsize=8)
            axi.tick_params(labelsize=7)
            axi.grid(True, alpha=0.3)
            axi.set_facecolor("white")
            ax.indicate_inset_zoom(axi, edgecolor="gray", alpha=0.6)
        except Exception as exc:                      # старые версии matplotlib
            logger.debug("Inset zoom недоступен: %s", exc)

    def _draw_spectrum(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        freqs, mag_db, _ = self._spectrum()
        ax.plot(freqs, mag_db, color="#1f77b4", lw=0.8, alpha=0.95, zorder=3)
        ax.plot(freqs, mag_db, linestyle="none", marker=".", markersize=2.5,
                color="#1f77b4", alpha=0.45, zorder=3)
        ax.set_xlabel("Частота (Гц)")
        ax.set_ylabel("Амплитуда (dBFS, 0 dB = синус амплитуды 1.0)")
        ax.set_title(f"3. Рабочий спектр: Δf={fs / N:.2f} Гц, бинов={N // 2 + 1}, "
                     f"Найквист={fs / 2:.0f} Гц")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.0, fs / 2.0)
        ax.set_ylim(*self._db_ylim(mag_db))
        for f in DTMF_FREQS:
            ax.axvline(f, color="gray", ls=":", alpha=0.45, lw=0.8)
            ax.text(f, ax.get_ylim()[0] + 3, str(f), rotation=90, fontsize=6,
                    color="gray", va="bottom", ha="right")
        for key, color, marker in (("low_freq", "red", "v"), ("high_freq", "blue", "^")):
            f = int(self._meta.get(key, 0) or 0)
            if not f:
                continue
            m = measure_peak(freqs, mag_db, float(f), self._cfg.peak_search_hz)
            ax.plot(m["f_hat"], m["level_db"], marker=marker, color=color, markersize=9,
                    zorder=6, label=f"{f} Гц")
            ax.annotate(f"k={m['k']}\nf_изм={m['f_hat']:.1f} Гц ({m['err_pct']:+.2f} %)\n"
                        f"{m['level_db']:.1f} dB",
                        xy=(m["f_hat"], m["level_db"]), xytext=(14, 22),
                        textcoords="offset points", fontsize=8, family="monospace",
                        color=color,
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))
        if self._meta.get("low_freq") or self._meta.get("high_freq"):
            ax.legend(fontsize=8, loc="upper right")
        ax.text(0.02, 0.03,
                f"допуск частоты ±{self._cfg.freq_tolerance_pct:.1f} %\nокно Ханна, DC убран",
                transform=ax.transAxes, fontsize=8, va="bottom", family="monospace",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))

    def _draw_educational(self, ax: plt.Axes) -> None:
        fs, N = self._cfg.sample_rate, len(self._frame)
        f_full, db_full, _ = self._spectrum(two_sided=True)
        f_one, db_one, _ = self._spectrum(two_sided=False)
        ax.plot(f_full, db_full, color="#2ca02c", lw=0.9, label="двусторонний (N бинов)")
        for shift in (-fs, fs):
            ax.plot(f_full + shift, db_full, ls="--", lw=0.7, color="#2ca02c", alpha=0.5)
        ax.axvline(0, color="gray", ls="--", alpha=0.5, lw=0.8)
        for x in (-fs / 2, fs / 2):
            ax.axvline(x, color="gray", ls="--", alpha=0.6)
        ax.set_xlabel("Частота (Гц)")
        ax.set_ylabel("Амплитуда (dB)")
        ax.set_title(f"4. Учебный спектр: период 1/T = fs = {fs} Гц, копии на ±fs")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-1.5 * fs, 1.5 * fs)
        ax.set_ylim(*self._db_ylim(db_full))
        delta = None
        f0 = int(self._meta.get("low_freq", 0) or 0)
        if f0:
            i_one = int(np.argmin(np.abs(f_one - f0)))
            i_two = int(np.argmin(np.abs(f_full - f0)))
            delta = float(db_one[i_one] - db_full[i_two])
        txt = (f"Δf = 1/(N·T) = {fs / N:.2f} Гц\n"
               f"±1/(2T) = ±{fs / 2:.0f} Гц\n"
               f"1/T = {fs} Гц\n"
               f"rfft: N/2+1 = {N // 2 + 1} бинов")
        if delta is not None:
            txt += f"\nодносторонний = ×2: +{delta:.2f} dB"
        ax.text(0.02, 0.96, txt, transform=ax.transAxes, fontsize=8, va="top",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
        ax.legend(fontsize=8, loc="upper right")

    def _add_info_panel(self) -> None:
        m, fs, N = self._meta, self._cfg.sample_rate, len(self._frame)
        symbol = m.get("symbol") or m.get("candidate") or "?"
        reason = m.get("reject_reason") or "ok"
        lines = [
            f"символ: {symbol}",
            f"решение: {reason}",
            f"RMS: {m.get('rms', rms(self._frame)):.4f}",
            f"twist: {m.get('twist_db', 0.0):+.1f} dB",
            f"margin: {m.get('margin_db', 0.0):.1f} dB",
            f"N={N} fs={fs} Δf={fs / N:.2f} Hz",
            f"алгоритм: {m.get('algorithm', self._cfg.algorithm)}",
            f"устройство: {self._device_name}",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ]
        self._fig.text(0.5, 0.005, " | ".join(lines), ha="center", va="bottom",
                       fontsize=8, family="monospace",
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    # ---------------- показ / клавиши / сохранение ----------------
    def show(self) -> None:
        self._create_figure()
        self._draw_overview(self._axes[0])
        self._draw_zoom(self._axes[1])
        self._draw_spectrum(self._axes[2])
        if self._cfg.show_two_sided:
            self._draw_educational(self._axes[3])
        else:
            self._axes[3].axis("off")
        self._add_info_panel()
        self._fig.tight_layout(rect=[0, 0.035, 1, 0.95])

    def wait_for_key(self, save_dir: Optional[str] = None) -> str:
        """
        Блокирующий показ: 'r' — перезахват, 's' — сохранить, 'q'/Esc — выход.
        Если задан save_dir, отчёт сохраняется ДО закрытия окна (иначе canvas
        уже уничтожен и savefig может упасть).
        """
        if self._fig is None:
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
                plt.close(self._fig)

        self._fig.canvas.mpl_connect("key_press_event", _on_key)
        plt.show(block=True)
        return holder[0] or "q"

    @property
    def saved_path(self) -> Optional[str]:
        """Путь PNG, сохранённого по клавише S (иначе None)."""
        return self._saved_path

    def close(self) -> None:
        if self._fig is not None:
            plt.close(self._fig)
            self._fig = None

    def save_report(self, report_dir: str = "reports", save_context: bool = True) -> str:
        """PNG + WAV кадра (+ WAV контекста) + JSON с измерениями."""
        if self._fig is None:
            self.show()
        os.makedirs(report_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw = str(self._meta.get("symbol") or self._meta.get("candidate") or "none")
        symbol = _SAFE_NAMES.get(raw, raw)
        symbol = "".join(ch for ch in symbol if ch.isalnum()) or "none"
        base = os.path.join(report_dir, f"report_{symbol}_{ts}")
        self._fig.savefig(base + ".png", dpi=150, bbox_inches="tight")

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
            "view_measurements": self.measurements(),
            "config": {
                "sample_rate": self._cfg.sample_rate, "chunk_size": self._cfg.chunk_size,
                "algorithm": self._cfg.algorithm, "window": "hann",
                "freq_tolerance_pct": self._cfg.freq_tolerance_pct,
                "twist_min": self._cfg.twist_min, "twist_max": self._cfg.twist_max,
                "peak_ratio_db": self._cfg.peak_ratio_db,
                "debounce_frames": self._cfg.debounce_frames,
                "frame_select": self._cfg.frame_select,
            },
            "device": self._device_name,
            "timestamp": ts,
        }
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)
        logger.info("Отчёт сохранён: %s.png / _frame.wav / .json", base)
        return base + ".png"