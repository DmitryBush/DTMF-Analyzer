"""
Визуализация DTMF-сигналов в реальном времени.

Использует matplotlib.animation.FuncAnimation для неблокирующего
обновления графиков в отдельном потоке.

Состав графика:
  1. Осциллограмма — временное представление сигнала
  2. Столбчатая диаграмма DTMF Energy — энергии 8 целевых частот DTMF
  3. Текстовый блок с текущим вердиктом
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Optional, Tuple

import matplotlib

# Автоматический выбор доступного backend
_available_backends = ["TkAgg", "Qt5Agg", "Qt4Agg", "WXAgg", "Agg"]
_backend_selected = False
for _backend in _available_backends:
    try:
        matplotlib.use(_backend, force=True)
        _backend_selected = True
        break
    except Exception:
        continue
if not _backend_selected:
    matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.visualizer")

# Цвета столбцов как на референсе: синий для низких частот, фиолетовый для высоких
_COLOR_LOW_BASE = "#4c72b0"
_COLOR_HIGH_BASE = "#7a68a6"
_COLOR_LOW_ACTIVE = "#2b5c8f"
_COLOR_HIGH_ACTIVE = "#5e43a3"


class DTMFVisualizer:
    """
    Визуализация DTMF-анализа в реальном времени.

    Создаёт окно matplotlib с двумя подграфиками:
    - Осциллограмма (верхний)
    - Столбчатая диаграмма DTMF Energy (нижний)
    """

    def __init__(self, config: Config) -> None:
        """
        Инициализация визуализатора.

        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._fig: Optional[plt.Figure] = None
        self._ax_osc: Optional[plt.Axes] = None
        self._ax_spec: Optional[plt.Axes] = None
        self._line_osc: Optional[Line2D] = None
        self._bars: List[Rectangle] = []
        self._text_symbol: Optional[plt.Text] = None
        self._text_rms: Optional[plt.Text] = None
        self._animation: Optional[FuncAnimation] = None
        self._lock: threading.Lock = threading.Lock()

        # Список 8 частот DTMF (4 низкие + 4 высокие)
        self._dtmf_freqs: List[int] = self._config.all_dtmf_freqs
        self._freq_labels: List[str] = [str(f) for f in self._dtmf_freqs]
        self._n_freqs: int = len(self._dtmf_freqs)

        # Данные для графиков
        self._time_data: np.ndarray = np.zeros(0, dtype=np.float32)
        self._bar_heights: np.ndarray = np.zeros(self._n_freqs, dtype=np.float32)
        self._spec_data: Dict[str, float] = {}
        self._detected_symbol: Optional[str] = None
        self._detected_low_freq: int = 0
        self._detected_high_freq: int = 0
        self._rms_value: float = 0.0
        self._state_label: str = "IDLE"

        # Предвычисленная ось времени для осциллограммы
        self._osc_t_axis: np.ndarray = np.arange(
            -self._config.chunk_size, 0, dtype=np.float32
        )

        # Прямой маппинг символ → (low_freq, high_freq)
        self._symbol_freqs: Dict[str, Tuple[int, int]] = {
            sym: (int(low), int(high))
            for (low, high), sym in self._config.symbols.items()
        }

        # Текстовые данные
        self._text_symbol_text: str = "Symbol: —"
        self._text_rms_text: str = "RMS: 0.000\nState: IDLE"

        plt.rcParams.update({
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        })

    # ------------------------------------------------------------------
    # Создание графика
    # ------------------------------------------------------------------
    def _create_figure(self) -> None:
        """Создать фигуру matplotlib с подграфиками."""
        self._fig, (self._ax_osc, self._ax_spec) = plt.subplots(
            2, 1,
            figsize=self._config.viz_figsize,
            dpi=self._config.viz_dpi,
        )

        self._fig.tight_layout(rect=[0, 0.06, 1, 0.95], h_pad=2.5)
        self._fig.suptitle(
            "DTMF Analyzer — Real-time Signal Analysis",
            fontsize=14, fontweight="bold",
        )

        # --- 1. Осциллограмма ---
        self._ax_osc.set_title("Oscilloscope (Time Domain)")
        self._ax_osc.set_xlabel("Time (samples)")
        self._ax_osc.set_ylabel("Amplitude")
        self._ax_osc.grid(True, alpha=0.3)

        n_osc: int = self._config.chunk_size
        t_axis: np.ndarray = np.arange(-n_osc, 0, dtype=np.float32)

        self._line_osc, = self._ax_osc.plot(
            t_axis, np.zeros(n_osc),
            color="#1f77b4", linewidth=0.8, alpha=0.8,
        )
        self._ax_osc.set_ylim(-1.1, 1.1)

        # --- 2. Столбчатая диаграмма DTMF Energy ---
        self._ax_spec.set_title("DTMF Energy")
        x_pos = np.arange(self._n_freqs)
        bar_colors = [
            _COLOR_LOW_BASE if f in self._config.low_freqs else _COLOR_HIGH_BASE
            for f in self._dtmf_freqs
        ]

        container = self._ax_spec.bar(
            x_pos,
            np.zeros(self._n_freqs),
            width=0.78,
            color=bar_colors,
            edgecolor="none",
        )
        self._bars = list(container)

        # Оформление осей точно как на скриншоте
        self._ax_spec.set_xticks(x_pos)
        self._ax_spec.set_xticklabels(self._freq_labels, fontsize=10)
        self._ax_spec.set_xlim(-0.6, self._n_freqs - 0.4)
        self._ax_spec.set_ylim(0.0, 1.1)
        self._ax_spec.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self._ax_spec.yaxis.set_minor_locator(AutoMinorLocator(5))

        # Убираем верхнюю и правую рамки, настраиваем засечки
        self._ax_spec.spines["top"].set_visible(False)
        self._ax_spec.spines["right"].set_visible(False)
        self._ax_spec.tick_params(axis="x", direction="in", length=6, width=1)
        self._ax_spec.tick_params(axis="y", which="major", direction="in", length=6, width=1)
        self._ax_spec.tick_params(axis="y", which="minor", direction="in", length=3, width=0.6)

        # --- 3. Текстовые блоки ---
        self._text_symbol = self._fig.text(
            0.5, 0.01,
            "Symbol: —",
            ha="center", va="bottom",
            fontsize=15, fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="lightyellow", alpha=0.8,
            ),
            transform=self._fig.transFigure,
        )

        self._text_rms = self._fig.text(
            0.02, 0.01,
            "RMS: 0.000\nState: IDLE",
            ha="left", va="bottom",
            fontsize=9, family="monospace",
            transform=self._fig.transFigure,
        )

    # ------------------------------------------------------------------
    # Обновление данных
    # ------------------------------------------------------------------
    def update(
            self,
            audio_data: np.ndarray,
            energies: Dict[str, float],
            detected_symbol: Optional[str],
            state_label: str = "IDLE",
    ) -> None:
        """
        Обновить все данные для визуализации.
        """
        with self._lock:
            self._update_oscilloscope(audio_data)
            self._update_spectrum(energies, detected_symbol)
            self._detected_symbol = detected_symbol
            self._state_label = state_label

            if detected_symbol:
                self._detected_low_freq, self._detected_high_freq = self._symbol_freqs.get(
                    detected_symbol, (0, 0)
                )
            else:
                self._detected_low_freq = 0
                self._detected_high_freq = 0

            self._text_symbol_text = (
                f"Symbol: {self._detected_symbol}"
                if self._detected_symbol else "Symbol: —"
            )
            self._text_rms_text = (
                f"RMS: {self._rms_value:.4f}\nState: {self._state_label}"
            )

    def _update_oscilloscope(self, audio_data: np.ndarray) -> None:
        """Обновить данные осциллограммы."""
        if audio_data is None or len(audio_data) == 0:
            return
        self._time_data = audio_data.astype(np.float32, copy=True)
        self._rms_value = float(np.sqrt(np.mean(np.square(self._time_data))))

    def _update_spectrum(
            self,
            energies: Dict[str, float],
            detected_symbol: Optional[str],
    ) -> None:
        """
        Обновить высоты 8 столбцов DTMF с нормализацией в диапазон [0, 1].
        """
        self._spec_data = energies
        self._detected_symbol = detected_symbol

        if not energies or self._rms_value < self._config.energy_threshold * 0.5:
            self._bar_heights.fill(0.0)
            return

        raw_vals = np.array(
            [float(energies.get(k, 0.0)) for k in self._freq_labels],
            dtype=np.float32,
        )
        # Используем амплитуду (корень из энергии) для наглядности, как на графике DTMF Energy
        amplitudes = np.sqrt(np.maximum(raw_vals, 0.0))
        max_val = float(np.max(amplitudes))

        if max_val > 1e-9:
            self._bar_heights = amplitudes / max_val
        else:
            self._bar_heights.fill(0.0)

    # ------------------------------------------------------------------
    # Callback для FuncAnimation
    # ------------------------------------------------------------------
    def _animate(self, frame: int) -> tuple:
        """Callback для FuncAnimation. Вызывается каждый кадр."""
        with self._lock:
            # 1. Обновляем осциллограмму
            if self._line_osc is not None and len(self._time_data) > 0:
                n: int = len(self._time_data)
                self._line_osc.set_data(self._osc_t_axis[:n], self._time_data)

            # 2. Обновляем высоты и подсветку столбцов DTMF Energy
            for i, rect in enumerate(self._bars):
                rect.set_height(float(self._bar_heights[i]))
                freq = self._dtmf_freqs[i]
                is_low = freq in self._config.low_freqs

                if freq in (self._detected_low_freq, self._detected_high_freq):
                    rect.set_facecolor(_COLOR_LOW_ACTIVE if is_low else _COLOR_HIGH_ACTIVE)
                    rect.set_edgecolor("#111111")
                    rect.set_linewidth(1.2)
                else:
                    rect.set_facecolor(_COLOR_LOW_BASE if is_low else _COLOR_HIGH_BASE)
                    rect.set_edgecolor("none")
                    rect.set_linewidth(0.0)

            # 3. Обновляем текстовые блоки
            if self._text_symbol:
                self._text_symbol.set_text(self._text_symbol_text)
                if self._text_symbol.get_bbox_patch():
                    facecolor = "lightgreen" if self._detected_symbol else "lightyellow"
                    self._text_symbol.get_bbox_patch().set_facecolor(facecolor)

            if self._text_rms:
                self._text_rms.set_text(self._text_rms_text)

        return ()

    # ------------------------------------------------------------------
    # Управление жизненным циклом
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Запустить визуализацию."""
        logger.info("Starting visualizer")
        self._create_figure()

        self._animation = FuncAnimation(
            self._fig,
            self._animate,
            interval=self._config.viz_update_ms,
            blit=False,
            cache_frame_data=False,
            save_count=0,
        )

        plt.ion()
        self._fig.show()
        logger.info("Visualizer started")

    def stop(self) -> None:
        """Остановить визуализацию и закрыть окно."""
        logger.info("Stopping visualizer")
        if self._animation is not None:
            self._animation.event_source.stop()
            self._animation = None
        if self._fig is not None:
            try:
                plt.close(self._fig)
            except Exception as exc:
                logger.error("Error closing figure: %s", exc)
        logger.info("Visualizer stopped")

    def __enter__(self) -> "DTMFVisualizer":
        self.start()
        return self

    def finalize(
            self,
            audio_data: np.ndarray,
            detected: List[Tuple[float, str]],
            sample_rate: int,
    ) -> None:
        """
        Показать финальный график с осциллограммой всего файла
        и столбчатой диаграммой DTMF Energy.
        """
        if self._animation is not None:
            self._animation.event_source.stop()
            self._animation = None

        old_fig = self._fig
        self._fig = None

        fig, (ax_osc, ax_spec) = plt.subplots(2, 1, figsize=(10, 8))
        fig.tight_layout(rect=[0, 0.05, 1, 0.95], h_pad=2.8)

        n_symbols = len(detected)
        duration = len(audio_data) / sample_rate if sample_rate else 0.0
        title = (
            f"DTMF Analyzer — Final: {n_symbols} symbol(s) detected "
            f"({duration:.2f}s)"
        )
        fig.suptitle(title, fontsize=14, fontweight="bold")

        # --- 1. Осциллограмма всего файла ---
        ax_osc.set_title("Oscilloscope (Time Domain) — Full File")
        ax_osc.set_xlabel("Time (s)")
        ax_osc.set_ylabel("Amplitude")
        ax_osc.grid(True, alpha=0.3)

        t_axis_full = np.arange(len(audio_data), dtype=np.float32) / sample_rate
        ax_osc.plot(t_axis_full, audio_data, color="#1f77b4", linewidth=0.5)
        if len(audio_data) > 0:
            ylim_max = max(1.0, float(np.max(np.abs(audio_data))) * 1.1)
            ax_osc.set_ylim(-ylim_max, ylim_max)

        colors_markers = [
            "#ff0000", "#00aa00", "#0000ff", "#ff8800", "#8800ff",
            "#008888", "#ff0088", "#88aa00", "#0088ff", "#880088",
        ]
        for idx, (time_sec, symbol) in enumerate(detected):
            color = colors_markers[idx % len(colors_markers)]
            ax_osc.axvline(
                x=time_sec,
                color=color,
                linestyle=":" if idx > 0 else "-",
                alpha=0.7,
                linewidth=1.2,
            )
            if idx == 0 or abs(detected[idx - 1][0] - time_sec) > 0.15:
                ax_osc.text(
                    time_sec,
                    0.93,
                    symbol,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                    color=color,
                    transform=ax_osc.get_xaxis_transform(),
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        facecolor=color,
                        alpha=0.2,
                    ),
                )

        # --- 2. Столбчатая диаграмма DTMF Energy по файлу ---
        ax_spec.set_title("DTMF Energy")
        x_pos = np.arange(self._n_freqs)
        bar_colors = [
            _COLOR_LOW_BASE if f in self._config.low_freqs else _COLOR_HIGH_BASE
            for f in self._dtmf_freqs
        ]

        # Вычисляем суммарную амплитуду на 8 частотах DTMF
        if len(audio_data) > 0 and sample_rate > 0:
            fft_vals = np.abs(np.fft.rfft(audio_data))
            fft_freqs = np.fft.rfftfreq(len(audio_data), d=1.0 / sample_rate)
            bar_vals = np.zeros(self._n_freqs, dtype=np.float32)
            tol = self._config.frequency_tolerance
            for i, f in enumerate(self._dtmf_freqs):
                mask = (fft_freqs >= f - tol) & (fft_freqs <= f + tol)
                if np.any(mask):
                    bar_vals[i] = float(np.max(fft_vals[mask]))
            max_bar = float(np.max(bar_vals))
            if max_bar > 1e-9:
                bar_vals = bar_vals / max_bar
        else:
            bar_vals = np.zeros(self._n_freqs, dtype=np.float32)

        ax_spec.bar(x_pos, bar_vals, width=0.78, color=bar_colors)
        ax_spec.set_xticks(x_pos)
        ax_spec.set_xticklabels(self._freq_labels, fontsize=10)
        ax_spec.set_xlim(-0.6, self._n_freqs - 0.4)
        ax_spec.set_ylim(0.0, 1.1)
        ax_spec.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_spec.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax_spec.spines["top"].set_visible(False)
        ax_spec.spines["right"].set_visible(False)
        ax_spec.tick_params(axis="x", direction="in", length=6, width=1)
        ax_spec.tick_params(axis="y", which="major", direction="in", length=6, width=1)
        ax_spec.tick_params(axis="y", which="minor", direction="in", length=3, width=0.6)

        # --- 3. Текстовый блок с деталями ---
        if detected:
            symbol_list = ", ".join(f"{sym}@{t:.2f}s" for t, sym in detected)
            text_content = f"Total: {n_symbols} symbols | {symbol_list}"
            facecolor = "lightgreen"
        else:
            text_content = "No DTMF symbols detected"
            facecolor = "lightyellow"

        fig.text(
            0.5, 0.01,
            text_content,
            ha="center", va="bottom",
            fontsize=11, fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor=facecolor, alpha=0.8,
            ),
            transform=fig.transFigure,
        )

        logger.info("Showing final plot — close window to exit")
        plt.show(block=True)

        plt.close(fig)
        if old_fig is not None:
            try:
                plt.close(old_fig)
            except Exception:
                pass
        logger.info("Final plot closed")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()