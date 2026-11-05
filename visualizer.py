"""
Визуализация DTMF-сигналов в реальном времени.

Использует matplotlib.animation.FuncAnimation для неблокирующего
обновления графиков в отдельном потоке.

Состав графика:
  1. Осциллограмма — временное представление сигнала
  2. Амплитудный спектр — с маркерами на частотах DTMF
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
import numpy as np

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.visualizer")


class DTMFVisualizer:
    """
    Визуализация DTMF-анализа в реальном времени.

    Создаёт окно matplotlib с двумя подграфиками:
    - Осциллограмма (верхний)
    - Спектр с маркерами DTMF (нижний)

    Пример:
        >>> config = Config()
        >>> viz = DTMFVisualizer(config)
        >>> viz.start()
        >>> viz.update(data, energies, detected_symbol)
        >>> # ... later ...
        >>> viz.stop()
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
        self._line_spec: Optional[Line2D] = None
        self._markers: List[Line2D] = []
        self._marker_low: Optional[Line2D] = None
        self._marker_high: Optional[Line2D] = None
        self._text_symbol: Optional[plt.Text] = None
        self._text_rms: Optional[plt.Text] = None
        self._animation: Optional[FuncAnimation] = None
        self._lock: threading.Lock = threading.Lock()

        # Данные для графиков
        self._time_data: np.ndarray = np.zeros(0, dtype=np.float64)
        self._spec_data: Dict[str, float] = {}
        # Предвычисленный массив спектра — обновляется в _update_spectrum
        # Размер = rfft output size = chunk_size/2 + 1
        n_fft: int = min(self._config.fft_bins, self._config.chunk_size)
        n_rfft: int = n_fft // 2 + 1
        self._spec_array: np.ndarray = np.zeros(n_rfft, dtype=np.float64)
        self._detected_symbol: Optional[str] = None
        # Предвычисленные частоты обнаруженного символа (без поиска по словарю)
        self._detected_low_freq: float = 0.0
        self._detected_high_freq: float = 0.0
        self._rms_value: float = 0.0
        self._state_label: str = "IDLE"

        # Оптимизация 4: Предвычисленная ось времени для осциллограммы
        self._osc_t_axis: np.ndarray = np.arange(
            -self._config.chunk_size, 0, dtype=np.float64
        )

        # Оптимизация 5: Прямой маппинг символ → (low_freq, high_freq) — O(1)
        self._symbol_freqs: Dict[str, Tuple[float, float]] = {
            sym: (float(low), float(high))
            for (low, high), sym in self._config.symbols.items()
        }

        # Оптимизация 6: Текстовые данные хранятся отдельно от Artist
        self._text_symbol_text: str = "Symbol: —"
        self._text_rms_text: str = "RMS: 0.000\nState: IDLE"

        # Настройка шрифтов
        plt.rcParams.update({
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
        })

    # ------------------------------------------------------------------
    # Создание графика
    # ------------------------------------------------------------------
    def _create_figure(self) -> None:
        """Создать фигуру matplotlib с подграфиками."""
        # Оптимизация 3: Убран constrained_layout (дорогой пересчёт каждый кадр)
        # tight_layout вызывается ОДИН РАЗ при создании
        self._fig, (self._ax_osc, self._ax_spec) = plt.subplots(
            2, 1,
            figsize=(8, 6),  # Уменьшен для экономии памяти GPU
        )
        # rect оставляет место для suptitle сверху и bottom text снизу
        self._fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        self._fig.suptitle(
            "DTMF Analyzer — Real-time Signal Analysis",
            fontsize=14, fontweight="bold",
        )

        # --- Осциллограмма ---
        self._ax_osc.set_title("Oscilloscope (Time Domain)")
        self._ax_osc.set_xlabel("Time (samples)")
        self._ax_osc.set_ylabel("Amplitude")
        self._ax_osc.grid(True, alpha=0.3)

        # Осциллограмма показывает один чанк (размер = chunk_size)
        n_osc: int = self._config.chunk_size
        t_axis: np.ndarray = np.arange(-n_osc, 0, dtype=np.float64)

        self._line_osc, = self._ax_osc.plot(
            t_axis, np.zeros(n_osc),
            color="#1f77b4", linewidth=0.8, alpha=0.8,
        )
        self._ax_osc.set_ylim(-1.1, 1.1)

        # --- Спектр ---
        self._ax_spec.set_title(
            "Spectrum (Frequency Domain) — DTMF Detection",
        )
        self._ax_spec.set_xlabel("Frequency (Hz)")
        self._ax_spec.set_ylabel("Energy")
        self._ax_spec.grid(True, alpha=0.3)

        # Частотная ось
        n_fft: int = min(self._config.fft_bins, self._config.chunk_size)
        self._freq_axis: np.ndarray = np.fft.rfftfreq(
            n_fft, d=1.0 / self._config.sample_rate,
        )
        # Кэш индексов для быстрого маппинга частот DTMF → бин спектра
        self._spec_indices: np.ndarray = np.array(
            [int(round(f * n_fft / self._config.sample_rate)) for f in self._config.all_dtmf_freqs],
            dtype=np.intp,
        )
        max_freq: float = min(self._config.sample_rate / 2, 2000)

        self._line_spec, = self._ax_spec.plot(
            self._freq_axis, np.zeros_like(self._freq_axis),
            color="#d62728", linewidth=1.0,
        )
        self._ax_spec.set_xlim(0, max_freq)
        self._ax_spec.set_ylim(0, None)

        # Вертикальные линии на целевых частотах DTMF
        colors_dtmf: List[str] = [
            "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
            "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ]
        for i, freq in enumerate(self._config.all_dtmf_freqs):
            color = colors_dtmf[i % len(colors_dtmf)]
            line = self._ax_spec.axvline(
                x=freq, color=color, linestyle="--",
                alpha=0.25, linewidth=0.8,
            )
            self._markers.append(line)

        # Маркеры для обнаруженных частот
        self._marker_low, = self._ax_spec.plot(
            [], [], "o", color="gold", markersize=12,
            label="Low freq detected", zorder=10,
        )
        self._marker_high, = self._ax_spec.plot(
            [], [], "o", color="cyan", markersize=12,
            label="High freq detected", zorder=10,
        )
        self._ax_spec.legend(loc="upper right", fontsize=8)

        # --- Текстовые блоки ---
        self._text_symbol = self._fig.text(
            0.5, 0.01,
            "Symbol: —",
            ha="center", va="bottom",
            fontsize=16, fontweight="bold",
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

        Args:
            audio_data: Аудио-чанк для осциллограммы.
            energies: Словарь энергий {частота: значение}.
            detected_symbol: Обнаруженный символ или None.
            state_label: Текстовое состояние debounce.
        """
        with self._lock:
            self._update_oscilloscope(audio_data)
            self._update_spectrum(energies, detected_symbol)
            self._detected_symbol = detected_symbol
            self._state_label = state_label
            # Оптимизация 5: O(1) lookup вместо O(16) цикла
            if detected_symbol:
                self._detected_low_freq, self._detected_high_freq = self._symbol_freqs.get(
                    detected_symbol, (0.0, 0.0)
                )
            else:
                self._detected_low_freq = 0.0
                self._detected_high_freq = 0.0
            # Оптимизация 6: сохраняем текстовые данные, визуальное обновление — в _animate()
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
        # Храним как np.ndarray вместо list — быстрее для set_data
        # copy=True обязателен — sounddevice может переиспользовать буфер
        self._time_data = audio_data.astype(np.float64, copy=True)
        self._rms_value = float(np.sqrt(
            np.mean(np.square(self._time_data))
        ))

    def _update_spectrum(
            self,
            energies: Dict[str, float],
            detected_symbol: Optional[str],
    ) -> None:
        """Обновить данные спектра и маркеры.

        Заполняет предвычисленный self._spec_array напрямую,
        без Python-цикла в _animate().
        """
        # Очищаем массив
        self._spec_array.fill(0.0)
        # Заполняем только те бины, где есть энергии
        for freq_str, energy in energies.items():
            try:
                freq_val: float = float(freq_str)
                idx: int = int(round(
                    freq_val * self._config.chunk_size
                    / self._config.sample_rate
                ))
                if 0 <= idx < len(self._spec_array):
                    self._spec_array[idx] = energy
            except (ValueError, TypeError):
                continue
        self._spec_data = energies  # сохраняем для отладки
        self._detected_symbol = detected_symbol

    def _update_text(self) -> None:
        """Обновить текстовые блоки на графике.

        DEPRECATED: при blit=True текстовые блоки обновляются в _animate().
        Оставлен для обратной совместимости.
        """
        pass

    # ------------------------------------------------------------------
    # Callback для FuncAnimation
    # ------------------------------------------------------------------
    def _animate(self, frame: int) -> tuple:
        """
        Callback для FuncAnimation. Вызывается каждый кадр.

        Args:
            frame: Номер кадра.

        Returns:
            Список обновлённых Artist'ов (при blit=False игнорируется).
        """
        with self._lock:
            # Оптимизация 4: используем предвычисленную ось
            if self._line_osc is not None and len(self._time_data) > 0:
                n: int = len(self._time_data)
                self._line_osc.set_data(self._osc_t_axis[:n], self._time_data)

            # Обновляем спектр
            if self._line_spec and self._freq_axis is not None:
                self._line_spec.set_data(self._freq_axis, self._spec_array)

            # Обновляем маркеры на частотах обнаруженного символа
            if self._marker_low and self._detected_low_freq > 0:
                self._marker_low.set_data([self._detected_low_freq], [0.0])
            if self._marker_high and self._detected_high_freq > 0:
                self._marker_high.set_data([self._detected_high_freq], [0.0])

            # Обновляем текстовые блоки
            if self._text_symbol:
                self._text_symbol.set_text(self._text_symbol_text)
                if self._text_symbol.get_bbox_patch():
                    facecolor = "lightgreen" if self._detected_symbol else "lightyellow"
                    self._text_symbol.get_bbox_patch().set_facecolor(facecolor)

            if self._text_rms:
                self._text_rms.set_text(self._text_rms_text)

        # При blit=False возвращаемый список игнорируется matplotlib
        return ()

    # ------------------------------------------------------------------
    # Управление жизненным циклом
    # ------------------------------------------------------------------
    def start(self) -> None:
        """
        Запустить визуализацию.

        Создаёт фигуру и запускает FuncAnimation.
        """
        logger.info("Starting visualizer")
        self._create_figure()

        self._animation = FuncAnimation(
            self._fig,
            self._animate,
            interval=50,
            blit=False,  # blit=True вызывает AttributeError на TkAgg (matplotlib bug)
            cache_frame_data=False,
            save_count=0,
        )

        # FuncAnimation сам обрабатывает интерактивный режим.
        # plt.ion() НУЖЕН для корректной работы с TkAgg/Qt5Agg backend.
        plt.ion()
        self._fig.show()
        logger.info("Visualizer started")

    def stop(self) -> None:
        """Остановить визуализацию и закрыть окно."""
        logger.info("Stopping visualizer")
        if self._animation is not None:
            self._animation.event_source.stop()
            self._animation = None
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
        и маркерами позиций обнаруженных символов.

        Args:
            audio_data: Полный моно-сигнал float64.
            detected: Список кортежей (позиция_в_секундах, символ).
            sample_rate: Частота дискретизации.
        """
        if self._fig is None:
            logger.warning("No figure to finalize")
            return

        with self._lock:
            # Обновляем осциллограмму на весь файл
            if self._line_osc is not None:
                t_axis_full = np.arange(len(audio_data), dtype=np.float64) / sample_rate
                self._line_osc.set_data(t_axis_full, audio_data)
                self._ax_osc.set_xlim(0, t_axis_full[-1])
                self._ax_osc.set_xlabel("Time (s)")
                # Автомасштаб по амплитуде
                if len(audio_data) > 0:
                    self._ax_osc.set_ylim(-max(1.0, np.max(np.abs(audio_data)) * 1.1),
                                          max(1.0, np.max(np.abs(audio_data)) * 1.1))

            # Добавляем вертикальные линии на позициях обнаруженных символов
            colors_markers = [
                "#ff0000", "#00ff00", "#0000ff", "#ff8800", "#8800ff",
                "#008888", "#ff0088", "#88ff00", "#0088ff", "#880088",
                "#ffff00", "#00ffff", "#ff4444", "#44ff44", "#4444ff",
                "#ff8844", "#44ff88", "#8844ff", "#4488ff", "#88ff44",
                "#ff4488", "#8844ff", "#4488ff", "#ff8844", "#44ff88",
            ]
            for idx, (time_sec, symbol) in enumerate(detected):
                color = colors_markers[idx % len(colors_markers)]
                self._ax_osc.axvline(
                    x=time_sec,
                    color=color,
                    linestyle=":" if idx > 0 else "-",
                    alpha=0.6,
                    linewidth=1.0,
                )
                # Подпись символа
                if idx == 0 or abs(detected[idx - 1][0] - time_sec) > 0.3:
                    self._ax_osc.text(
                        time_sec,
                        0.95,
                        symbol,
                        ha="center",
                        va="bottom",
                        fontsize=10,
                        fontweight="bold",
                        color=color,
                        transform=self._ax_osc.get_xaxis_transform(),
                        bbox=dict(
                            boxstyle="round,pad=0.2",
                            facecolor=color,
                            alpha=0.3,
                        ),
                    )

            # Обновляем заголовок с итогами
            n_symbols = len(detected)
            duration = len(audio_data) / sample_rate
            title = (
                f"DTMF Analyzer — Final: {n_symbols} symbol(s) detected "
                f"({duration:.2f}s)"
            )
            self._fig.suptitle(title, fontsize=14, fontweight="bold")

            # Текстовый блок с деталями
            if detected:
                symbol_list = ", ".join(
                    f"{sym}@{t:.3f}s" for t, sym in detected
                )
                self._text_symbol_text = f"Total: {n_symbols} symbols\n{symbol_list}"
                self._text_symbol.set_text(self._text_symbol_text)
                self._text_symbol.get_bbox_patch().set_facecolor("lightgreen")
            else:
                self._text_symbol_text = "No DTMF symbols detected"
                self._text_symbol.set_text(self._text_symbol_text)
                self._text_symbol.get_bbox_patch().set_facecolor("lightyellow")

        logger.info("Finalizing: %d symbols, %.3fs duration", n_symbols, duration)
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

        logger.info("Showing final plot — close window to exit")
        plt.pause(0.1)  # Ensure window is drawn
        plt.show(block=True)  # Block until user closes the window

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
        self.stop()
