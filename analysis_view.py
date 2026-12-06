"""
Статический отчёт анализа DTMF-сигнала (режим --once).

Структура фигуры (4 панели):
  1. Обзор — осциллограмма контекста (~1 с), axvspan на выделенном фрейме
  2. Zoom — оцифрованные отсчёты, N=2^n, T, N·T, CLIP%
  3. Рабочий спектр — линия + точки-бины в dB (без "стены" и столбов),
     пунктиры на частотах DTMF, маркеры двух пиков-победителей
  4. Учебный спектр — двусторонний fftshift + пунктирные копии на ±fs,
     аннотации 1/(N·T), ±1/(2T), 1/T (как на рисунке лекции)

Использование:
    >>> from analysis_view import AnalysisView
    >>> view = AnalysisView(cfg, context_data, frame_data, meta)
    >>> view.show()
    >>> key = view.wait_for_key()  # 'R', 'S', or 'q'
"""

from __future__ import annotations

import json
import logging
import os
import wave
from datetime import datetime
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from config import Config, DTMF_LOW_FREQS, DTMF_HIGH_FREQS

logger: logging.Logger = logging.getLogger("dtmf.analysis_view")

# Все 8 частот DTMF для разметки спектра
DTMF_FREQS: List[int] = sorted(set(DTMF_LOW_FREQS + DTMF_HIGH_FREQS))

DB_FLOOR: float = -100.0  # нижняя граница dB-оси (шумовой пол)


def _json_safe(obj: Any) -> Any:
    """Рекурсивно привести numpy-типы к встроенным для json.dump."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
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
    Статический отчёт анализа одного DTMF-кадра.

    Аргументы конструктора:
        cfg: Конфигурация.
        context_data: Полный контекстный буфер (сэмплы, заканчивается кадром захвата).
        frame_data: Выделенный аналитический фрейм (сэмплы, N = 2^n).
        meta: Метаданные детектора (last_meta).
        device_name: Имя аудиоустройства.
    """

    def __init__(
            self,
            cfg: Config,
            context_data: NDArray[np.float64],
            frame_data: NDArray[np.float64],
            meta: Dict,
            device_name: str = "default",
    ) -> None:
        self._cfg: Config = cfg
        self._context: NDArray[np.float64] = np.asarray(context_data, dtype=np.float64)
        self._frame: NDArray[np.float64] = np.asarray(frame_data, dtype=np.float64)
        self._meta: Dict = meta
        self._device_name: str = device_name
        self._fig: Optional[plt.Figure] = None
        self._axes: List[plt.Axes] = []

    # ------------------------------------------------------------------
    # Общие вычисления
    # ------------------------------------------------------------------
    def _magnitude_db(
            self,
            frame: NDArray[np.float64],
            window: NDArray[np.float64],
            two_sided: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Амплитудный спектр в dB с компенсацией когерентного усиления окна.

        Деление на sum(window)/2 (а не на N/2) даёт 0 dB для синуса
        амплитуды 1.0 независимо от окна; для Ханна это убирает ошибку -6 dB.
        """
        fs: int = self._cfg.sample_rate
        N: int = len(frame)
        windowed: NDArray[np.float64] = frame * window
        gain: float = float(window.sum()) / 2.0
        if two_sided:
            X: NDArray[np.complex128] = np.fft.fftshift(np.fft.fft(windowed))
            freqs: NDArray[np.float64] = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))
        else:
            X = np.fft.rfft(windowed)
            freqs = np.fft.rfftfreq(N, d=1.0 / fs)
        mag_db: NDArray[np.float64] = 20.0 * np.log10(np.abs(X) / gain + 1e-12)
        return freqs, mag_db

    def _db_ylim(self, mag_db: NDArray[np.float64]) -> tuple[float, float]:
        return DB_FLOOR, max(5.0, float(np.max(mag_db)) + 5.0)

    # ------------------------------------------------------------------
    # Создание фигуры
    # ------------------------------------------------------------------
    def _create_figure(self) -> None:
        """Создать фигуру с 4 панелями."""
        self._fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=100)
        self._fig.suptitle(
            f"DTMF Analysis Report — Symbol: {self._meta.get('symbol', '?')}",
            fontsize=14, fontweight="bold",
        )
        self._axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    # ------------------------------------------------------------------
    # Панель 1: Обзор
    # ------------------------------------------------------------------
    def _draw_overview(self, ax: plt.Axes) -> None:
        """Панель 1 — осциллограмма контекста с выделением фрейма."""
        N_ctx: int = len(self._context)
        fs: int = self._cfg.sample_rate
        t_ctx: NDArray[np.float64] = np.arange(N_ctx, dtype=np.float64) / fs * 1e3

        ax.plot(t_ctx, self._context, color="#1f77b4", linewidth=0.6, alpha=0.8)
        ax.set_xlabel("Время (мс)")
        ax.set_ylabel("Амплитуда")
        ax.set_title("1. Обзор (контекст ~1 с)")
        ax.grid(True, alpha=0.3)

        # Выделяем аналитический фрейм (последние N отсчётов контекста)
        N_frame: int = len(self._frame)
        ctx_start: int = max(0, N_ctx - N_frame)
        ax.axvspan(
            ctx_start / fs * 1e3, (ctx_start + N_frame) / fs * 1e3,
            color="red", alpha=0.15, label="Аналитический фрейм",
        )
        ax.legend(loc="upper right", fontsize=8)

        ax.text(
            0.02, 0.95, f"RMS: {self._meta.get('rms', 0.0):.4f}",
            transform=ax.transAxes, fontsize=9, va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
        )

    # ------------------------------------------------------------------
    # Панель 2: Zoom
    # ------------------------------------------------------------------
    def _draw_zoom(self, ax: plt.Axes) -> None:
        """Панель 2 — оцифрованные отсчёты с подписями N, T, N·T и CLIP%."""
        N: int = len(self._frame)
        fs: int = self._cfg.sample_rate
        T: float = 1.0 / fs
        t_ms: NDArray[np.float64] = np.arange(N, dtype=np.float64) / fs * 1e3

        ax.plot(t_ms, self._frame, color="#1f77b4", linewidth=0.5, alpha=0.7)
        ax.scatter(t_ms, self._frame, color="#ff7f00", s=8, alpha=0.6, zorder=5)
        ax.set_xlabel("Время (мс)")
        ax.set_ylabel("Амплитуда")
        ax.grid(True, alpha=0.3)

        pow2: str = f" = 2^{N.bit_length() - 1}" if (N & (N - 1)) == 0 else ""
        ax.set_title(f"2. Zoom (N={N}, T={T * 1e3:.3f} мс, N·T={N * T * 1e3:.1f} мс)")
        ax.text(
            0.02, 0.95,
            "\n".join([
                f"N = {N}{pow2}",
                f"T = {T * 1e3:.3f} мс",
                f"N·T = {N * T * 1e3:.1f} мс",
            ]),
            transform=ax.transAxes, fontsize=8, va="top", family="monospace",
        )

        # CLIP: доля отсчётов на полной шкале, в процентах
        clip_pct: float = float(np.mean(np.abs(self._frame) >= self._cfg.clip_threshold)) * 100.0
        ax.text(
            0.98, 0.95, f"CLIP {clip_pct:.1f}%",
            transform=ax.transAxes, fontsize=8, ha="right", va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.2",
                      facecolor="lightcoral" if clip_pct > 0 else "lightgreen", alpha=0.8),
        )

    # ------------------------------------------------------------------
    # Панель 3: Рабочий спектр (пики, не столбы)
    # ------------------------------------------------------------------
    def _draw_spectrum(self, ax: plt.Axes) -> None:
        """Панель 3 — односторонний спектр: линия + точки-бины, без заливки."""
        N: int = len(self._frame)
        fs: int = self._cfg.sample_rate
        freqs, mag_db = self._magnitude_db(self._frame, np.hanning(N))

        # Линия спектра + дискретные бины точками: пики читаются, "стены" нет
        ax.plot(freqs, mag_db, color="#1f77b4", linewidth=0.7, alpha=0.9, zorder=3)
        ax.plot(freqs, mag_db, linestyle="none", marker=".", markersize=2.5,
                color="#1f77b4", alpha=0.5, zorder=3)

        ax.set_xlabel("Частота (Гц)")
        ax.set_ylabel("Амплитуда (dB)")
        ax.set_title(
            f"3. Рабочий спектр (Δf={fs / N:.1f} Гц, бинов={N // 2 + 1}, "
            f"Найквист={fs / 2:.0f} Гц)"
        )
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.0, fs / 2.0)
        ax.set_ylim(*self._db_ylim(mag_db))

        # Пунктиры на частотах DTMF
        for f_dtmf in DTMF_FREQS:
            ax.axvline(x=f_dtmf, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)

        # Маркеры двух пиков-победителей
        low_freq: int = int(self._meta.get("low_freq", 0))
        high_freq: int = int(self._meta.get("high_freq", 0))
        if low_freq > 0:
            i: int = int(np.argmin(np.abs(freqs - low_freq)))
            ax.plot(freqs[i], mag_db[i], "rv", markersize=10, zorder=5,
                    label=f"Низ: {low_freq} Гц")
        if high_freq > 0:
            i = int(np.argmin(np.abs(freqs - high_freq)))
            ax.plot(freqs[i], mag_db[i], "b^", markersize=10, zorder=5,
                    label=f"Выс: {high_freq} Гц")
        ax.legend(fontsize=8, loc="upper right")

    # ------------------------------------------------------------------
    # Панель 4: Учебный (двусторонний) спектр, как на лекции
    # ------------------------------------------------------------------
    def _draw_educational(self, ax: plt.Axes) -> None:
        """Панель 4 — fftshift(fft), N бинов, периодические копии на ±fs."""
        N: int = len(self._frame)
        fs: int = self._cfg.sample_rate
        freqs_full, mag_db_full = self._magnitude_db(
            self._frame, np.hanning(N), two_sided=True,
        )

        ax.plot(freqs_full, mag_db_full, color="#2ca02c", linewidth=0.8)
        ax.set_xlabel("Частота (Гц)")
        ax.set_ylabel("Амплитуда (dB)")
        ax.set_title(
            f"4. Учебный спектр (N={N} бинов, 1/(N·T)={fs / N:.1f} Гц, "
            f"±fs/2={fs / 2:.0f} Гц)"
        )
        ax.grid(True, alpha=0.3)

        df: float = fs / N
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.text(
            0.02, 0.95,
            f"1/(N·T) = {df:.1f} Гц\n±1/(2T) = ±{fs / 2:.0f} Гц\n"
            f"1/T = {fs} Гц\nrfft: N/2+1 = {N // 2 + 1}",
            transform=ax.transAxes, fontsize=8, va="top", family="monospace",
        )

        # Периодические копии спектра (период 1/T = fs) — как на слайде лекции
        for shift in (-fs, fs):
            ax.plot(freqs_full + shift, mag_db_full, ls="--", lw=0.7,
                    color="#2ca02c", alpha=0.5)
        ax.axvline(fs / 2, color="gray", ls="--", alpha=0.6)
        ax.axvline(-fs / 2, color="gray", ls="--", alpha=0.6)
        ax.set_xlim(-1.5 * fs, 1.5 * fs)
        ax.set_ylim(*self._db_ylim(mag_db_full))

    # ------------------------------------------------------------------
    # Инфоблок
    # ------------------------------------------------------------------
    def _add_info_panel(self) -> None:
        """Информационная строка снизу фигуры."""
        meta: Dict = self._meta
        N: int = len(self._frame)
        fs: int = self._cfg.sample_rate
        ts: str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines: List[str] = [
            f"Символ: {meta.get('symbol', '?')}",
            f"RMS: {meta.get('rms', 0):.4f}",
            f"twist_db: {meta.get('twist_db', 0):.1f}",
            f"margin_db: {meta.get('margin_db', 0):.1f}",
            f"N = {N}, fs = {fs} Hz",
            f"Δf = {fs / N:.1f} Hz",
            f"Устройство: {self._device_name}",
            f"Время: {ts}",
        ]
        self._fig.text(
            0.5, 0.005, " | ".join(lines),
            ha="center", va="bottom", fontsize=8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7),
            transform=self._fig.transFigure,
        )

    # ------------------------------------------------------------------
    # Показать / клавиши / сохранение
    # ------------------------------------------------------------------
    def show(self) -> None:
        """Создать фигуру отчёта (блокирующий показ — в wait_for_key)."""
        self._create_figure()
        self._draw_overview(self._axes[0])
        self._draw_zoom(self._axes[1])
        self._draw_spectrum(self._axes[2])
        self._draw_educational(self._axes[3])
        self._add_info_panel()
        self._fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    def wait_for_key(self) -> str:
        """
        Блокирующий показ и ожидание клавиши:
            'R' — rearm, 'S' — сохранить отчёт, 'q'/'Esc' — закрыть.
        """
        if self._fig is None:
            return "q"
        key_holder: List[str] = ['']

        def _on_key(event: plt.KeyEvent) -> None:
            if event.key in ('r', 'R', 's', 'S', 'q', 'Q', 'escape'):
                key_holder[0] = event.key
                plt.close(self._fig)

        self._fig.canvas.mpl_connect('key_press_event', _on_key)
        plt.show(block=True)
        return key_holder[0] if key_holder[0] else 'q'

    def save_report(self, report_dir: str = "reports") -> str:
        """Сохранить PNG + WAV фрейма + JSON метаданных; вернуть путь к PNG."""
        if self._fig is None:
            self.show()
        os.makedirs(report_dir, exist_ok=True)
        ts: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        symbol: str = self._meta.get("symbol", "unknown")

        png_path: str = os.path.join(report_dir, f"report_{symbol}_{ts}.png")
        self._fig.savefig(png_path, dpi=150, bbox_inches="tight")
        logger.info("Saved report PNG: %s", png_path)

        wav_path: str = os.path.join(report_dir, f"frame_{symbol}_{ts}.wav")
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self._cfg.sample_rate)
            frame_int16: NDArray[np.int16] = (
                    np.clip(self._frame, -1.0, 1.0) * 32767
            ).astype(np.int16)
            wf.writeframes(frame_int16.tobytes())
        logger.info("Saved frame WAV: %s", wav_path)

        meta_path: str = os.path.join(report_dir, f"meta_{symbol}_{ts}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(self._meta), f, ensure_ascii=False, indent=2)
        logger.info("Saved metadata JSON: %s", meta_path)
        return png_path
