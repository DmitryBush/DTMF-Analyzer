"""
Быстрая real-time визуализация DTMF-сигналов.
Реализация на PyQtGraph вместо matplotlib.

Основные преимущества:
- высокая скорость обновления;
- поток аудио только копирует данные, не рисует;
- GUI обновляется по таймеру в Qt-потоке;
- поддерживается тот же публичный интерфейс:
    DTMFVisualizer(config)
    start()
    update(...)
    stop()
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore
except ImportError as exc:
    raise ImportError(
        "Для быстрой визуализации нужно установить pyqtgraph и Qt-биндинг. "
        "Например: pip install pyqtgraph PyQt6"
    ) from exc

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.visualizer")

# Скорость важнее сглаживания.
# При желании можно включить antialias=True, но это медленнее.
pg.setConfigOptions(
    antialias=False,
    useOpenGL=False,
    background="k",
    foreground="w",
)


class DTMFVisualizer:
    """
    Визуализация DTMF-анализа в реальном времени на PyQtGraph.

    Опциональные настройки в Config:
        config.viz_fps = 30
        config.viz_max_osc_points = 2048
        config.viz_max_spec_hz = 2000.0
        config.viz_spec_ylim = 1.0
        config.viz_osc_ylim = 1.1
        config.viz_text_update_frames = 3
    """

    def __init__(self, config: Config) -> None:
        self._config: Config = config

        # ------------------------------------------------------------------
        # Настройки производительности
        # ------------------------------------------------------------------
        self._fps: int = max(5, int(getattr(config, "viz_fps", 30)))
        self._interval_ms: int = max(10, int(1000 / self._fps))

        self._sample_rate: float = float(config.sample_rate)

        self._max_osc_points: int = max(
            256,
            int(getattr(config, "viz_max_osc_points", 2048)),
        )

        self._max_spec_hz: float = float(
            getattr(
                config,
                "viz_max_spec_hz",
                min(self._sample_rate / 2.0, 2000.0),
            )
        )

        self._spec_ylim: float = max(
            1e-9,
            float(getattr(config, "viz_spec_ylim", 1.0)),
        )

        self._osc_ylim: float = max(
            1e-9,
            float(getattr(config, "viz_osc_ylim", 1.1)),
        )

        self._text_update_frames: int = max(
            1,
            int(getattr(config, "viz_text_update_frames", 3)),
        )

        # ------------------------------------------------------------------
        # Qt / UI объекты
        # ------------------------------------------------------------------
        self._app = None
        self._widget = None
        self._timer = None
        self._layout = None

        self._plot_osc = None
        self._plot_spec = None

        self._curve_osc = None
        self._curve_spec = None

        self._marker_low = None
        self._marker_high = None

        self._label_symbol = None
        self._label_rms = None

        # ------------------------------------------------------------------
        # Потоки и данные
        # ------------------------------------------------------------------
        self._lock: threading.Lock = threading.Lock()

        self._chunk_size: int = int(config.chunk_size)

        self._n_fft: int = int(
            min(getattr(config, "fft_bins", self._chunk_size), self._chunk_size)
        )
        if self._n_fft <= 0:
            self._n_fft = max(1, self._chunk_size)
        self._n_fft = max(1, self._n_fft)

        # Декомация осциллограммы, чтобы не рисовать слишком много точек.
        self._osc_decim: int = max(
            1,
            int(math.ceil(self._chunk_size / self._max_osc_points)),
        )

        self._osc_n: int = max(
            1,
            int(math.ceil(self._chunk_size / self._osc_decim)),
        )

        self._osc_x: np.ndarray = np.arange(
            -self._osc_n,
            0,
            dtype=np.float32,
        )

        self._time_data: np.ndarray = np.zeros(self._osc_n, dtype=np.float32)

        self._last_osc_len: int = self._osc_n
        self._last_osc_x: np.ndarray = self._osc_x

        # Ось спектра ограничиваем нужным диапазоном частот.
        freq_full: np.ndarray = np.fft.rfftfreq(
            self._n_fft,
            d=1.0 / self._sample_rate,
        )

        max_freq: float = min(self._sample_rate / 2.0, self._max_spec_hz)

        self._spec_len: int = max(
            1,
            int(np.searchsorted(freq_full, max_freq, side="right")),
        )

        self._freq_axis: np.ndarray = freq_full[: self._spec_len].astype(
            np.float32,
            copy=False,
        )

        self._spec_array: np.ndarray = np.zeros(self._spec_len, dtype=np.float32)

        # ------------------------------------------------------------------
        # Маппинги символов и частот
        # ------------------------------------------------------------------
        self._symbol_freqs: Dict[str, Tuple[float, float]] = {}
        for (low, high), sym in config.symbols.items():
            self._symbol_freqs[sym] = (float(low), float(high))

        self._spec_index_map: Dict[object, int] = {}
        self._spec_index_cache: Dict[object, int] = {}
        self._freq_to_index: Dict[float, int] = {}

        for f in config.all_dtmf_freqs:
            ff: float = float(f)
            idx: int = int(round(ff * self._n_fft / self._sample_rate))

            if 0 <= idx < self._spec_len:
                self._freq_to_index[ff] = idx
                self._spec_index_map[ff] = idx

                if ff.is_integer():
                    self._spec_index_map[int(ff)] = idx

                for key in {
                    str(ff),
                    f"{ff:g}",
                    f"{ff:.0f}",
                    f"{ff:.1f}",
                }:
                    self._spec_index_map[key] = idx

        self._symbol_info: Dict[str, Tuple[float, Optional[int], float, Optional[int]]] = {}
        for sym, (low, high) in self._symbol_freqs.items():
            self._symbol_info[sym] = (
                low,
                self._freq_to_index.get(low),
                high,
                self._freq_to_index.get(high),
            )

        # ------------------------------------------------------------------
        # Данные, приходящие из update()
        # ------------------------------------------------------------------
        self._pending_audio: Optional[np.ndarray] = None
        self._pending_energies: Optional[Dict[object, float]] = None
        self._pending_symbol: Optional[str] = None
        self._pending_state: str = "IDLE"
        self._has_new_data: bool = False

        # ------------------------------------------------------------------
        # Данные для отрисовки
        # ------------------------------------------------------------------
        self._detected_symbol: Optional[str] = None
        self._detected_info: Optional[Tuple[float, Optional[int], float, Optional[int]]] = None
        self._state_label: str = "IDLE"
        self._rms_value: float = 0.0

        self._frame_count: int = 0
        self._last_symbol: Optional[str] = None
        self._last_symbol_active: bool = False
        self._last_state_label: str = ""

    # ------------------------------------------------------------------
    # Qt app / widget
    # ------------------------------------------------------------------
    def _ensure_app(self):
        if self._app is None:
            self._app = pg.mkQApp()
        return self._app

    def get_widget(self):
        """
        Возвращает QWidget для встраивания в существующий Qt-интерфейс.

        Если приложение используется как самостоятельное окно,
        лучше вызывать start() или run().
        """
        self._ensure_app()

        if self._widget is None:
            self._build_ui()

        if self._timer is None:
            self._timer = QtCore.QTimer(self._widget)

            try:
                self._timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
            except AttributeError:
                self._timer.setTimerType(QtCore.Qt.PreciseTimer)

            self._timer.timeout.connect(self._render)
            self._timer.start(self._interval_ms)

        return self._widget

    def start(self) -> None:
        """
        Создать окно и запустить обновление.

        Важно: для Qt должен работать событийный цикл.
        Если приложение самостоятельное, используйте run():

            viz = DTMFVisualizer(config)
            viz.run()

        Или запустите свой Qt-цикл:

            viz.start()
            app.exec()
        """
        widget = self.get_widget()

        if widget is not None:
            widget.show()

        logger.info(
            "Visualizer started: pyqtgraph, fps=%s",
            self._fps,
        )

    def exec(self) -> int:
        """
        Запустить визуализацию и войти в Qt-событийный цикл.
        Блокирует до закрытия окна.
        """
        self.start()

        app = self._app
        if app is None:
            return 1

        try:
            if hasattr(app, "exec"):
                return app.exec()
            return app.exec_()
        finally:
            self.stop()

    def run(self) -> int:
        """
        Синоним для exec().
        """
        return self.exec()

    def process_events(self) -> None:
        """
        Если вы не используете app.exec(), но у вас есть свой основной цикл,
        периодически вызывайте этот метод, чтобы окно обновлялось.

        Например:

            while running:
                ...
                viz.process_events()
                time.sleep(0.01)
        """
        if self._app is not None:
            self._app.processEvents()

    def stop(self) -> None:
        """
        Остановить таймер и закрыть окно.
        """
        logger.info("Stopping visualizer")

        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception as exc:
                logger.debug("Error stopping timer: %s", exc)
            self._timer = None

        if self._widget is not None:
            try:
                self._widget.close()
            except Exception as exc:
                logger.debug("Error closing widget: %s", exc)
            self._widget = None

        logger.info("Visualizer stopped")

    def _on_widget_destroyed(self, *args) -> None:
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None

        self._widget = None

    # ------------------------------------------------------------------
    # Обновление данных из внешнего потока
    # ------------------------------------------------------------------
    def update(
            self,
            audio_data: np.ndarray,
            energies: Dict[str, float],
            detected_symbol: Optional[str],
            state_label: str = "IDLE",
    ) -> None:
        """
        Обновить данные визуализации.

        Этот метод можно вызывать из рабочего потока аудио-анализа.
        Он не рисует напрямую, а только сохраняет последние данные.
        """
        audio_copy: Optional[np.ndarray] = None

        if audio_data is not None:
            # Копия обязательна: аудио-библиотека может переиспользовать буфер.
            audio_copy = np.asarray(audio_data, dtype=np.float32).copy()

        energies_copy = None if energies is None else dict(energies)

        with self._lock:
            self._pending_audio = audio_copy
            self._pending_energies = energies_copy
            self._pending_symbol = detected_symbol
            self._pending_state = state_label
            self._has_new_data = True

    # ------------------------------------------------------------------
    # Обработка данных в GUI-потоке
    # ------------------------------------------------------------------
    def _take_pending(self) -> bool:
        """
        Забирает новые данные из потока анализа и обрабатывает их.
        Возвращает True, если есть новые данные для отрисовки.
        """
        with self._lock:
            if not self._has_new_data:
                return False

            audio = self._pending_audio
            energies = self._pending_energies
            symbol = self._pending_symbol
            state = self._pending_state

            self._pending_audio = None
            self._pending_energies = None
            self._has_new_data = False

        if audio is not None:
            self._process_audio(audio)

        if energies is not None:
            self._process_energies(energies)

        self._detected_symbol = symbol
        self._state_label = state

        if symbol:
            self._detected_info = self._symbol_info.get(symbol)
        else:
            self._detected_info = None

        return True

    def _process_audio(self, data: np.ndarray) -> None:
        if data.ndim > 1:
            # Если вдруг пришёл стерео-сигнал, усредняем каналы.
            data = data.mean(axis=1, dtype=np.float32)

        flat = data.ravel()

        if flat.size == 0:
            self._time_data = np.zeros(0, dtype=np.float32)
            self._rms_value = 0.0
            return

        rms_value = float(np.dot(flat, flat)) / flat.size

        if rms_value > 0.0 and math.isfinite(rms_value):
            self._rms_value = math.sqrt(rms_value)
        else:
            self._rms_value = 0.0

        if self._osc_decim > 1:
            display = flat[:: self._osc_decim]
        else:
            display = flat

        # PyQtGraph быстрее работает с компактными массивами.
        self._time_data = np.ascontiguousarray(display, dtype=np.float32)

    def _process_energies(self, energies: Dict[object, float]) -> None:
        spec = np.zeros(self._spec_len, dtype=np.float32)
        self._fill_spectrum(spec, energies)
        self._spec_array = spec

    def _fill_spectrum(self, spec: np.ndarray, energies: Dict[object, float]) -> None:
        mapping = self._spec_index_map
        cache = self._spec_index_cache
        n_fft = self._n_fft
        fs = self._sample_rate
        spec_len = self._spec_len

        for key, energy in energies.items():
            idx = mapping.get(key)

            if idx is None:
                idx = cache.get(key)

                if idx is None:
                    try:
                        f = float(key)
                    except (TypeError, ValueError):
                        continue

                    idx = int(round(f * n_fft / fs))
                    cache[key] = idx

            if 0 <= idx < spec_len:
                try:
                    spec[idx] = energy
                except (TypeError, ValueError):
                    try:
                        spec[idx] = float(energy)
                    except (TypeError, ValueError):
                        pass

    # ------------------------------------------------------------------
    # Построение UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self._widget = pg.GraphicsLayoutWidget()
        self._widget.setWindowTitle("DTMF Analyzer — Real-time Signal Analysis")
        self._widget.resize(1000, 700)

        try:
            self._widget.destroyed.connect(self._on_widget_destroyed)
        except Exception:
            pass

        layout = self._widget.ci
        self._layout = layout

        # ------------------------------------------------------------------
        # Осциллограмма
        # ------------------------------------------------------------------
        self._plot_osc = layout.addPlot(row=0, col=0)
        self._plot_osc.setTitle("Oscilloscope (Time Domain)")
        self._plot_osc.setLabel("bottom", "Time (samples)")
        self._plot_osc.setLabel("left", "Amplitude")
        self._plot_osc.showGrid(x=True, y=True, alpha=0.3)

        self._plot_osc.setRange(
            xRange=(-self._osc_n, 0),
            yRange=(-self._osc_ylim, self._osc_ylim),
            padding=0,
        )

        # Отключаем интерактивность, чтобы не тратить ресурсы.
        self._plot_osc.setMouseEnabled(x=False, y=False)
        self._plot_osc.setMenuEnabled(False)
        self._plot_osc.hideButtons()

        self._curve_osc = self._plot_osc.plot(
            self._osc_x,
            self._time_data,
            pen=pg.mkPen("#1f77b4", width=1),
        )

        # Дополнительные ускорения для большого числа точек.
        self._curve_osc.setDownsampling(auto=True, method="peak")
        self._curve_osc.setClipToView(True)

        # ------------------------------------------------------------------
        # Спектр
        # ------------------------------------------------------------------
        self._plot_spec = layout.addPlot(row=1, col=0)
        self._plot_spec.setTitle("Spectrum (Frequency Domain) — DTMF Detection")
        self._plot_spec.setLabel("bottom", "Frequency (Hz)")
        self._plot_spec.setLabel("left", "Energy")
        self._plot_spec.showGrid(x=True, y=True, alpha=0.3)

        self._plot_spec.setMouseEnabled(x=False, y=False)
        self._plot_spec.setMenuEnabled(False)
        self._plot_spec.hideButtons()

        upper_hz: float = float(self._freq_axis[-1]) if self._freq_axis.size else 1.0

        self._plot_spec.setRange(
            xRange=(0.0, max(upper_hz, 1.0)),
            yRange=(0.0, self._spec_ylim),
            padding=0,
        )

        self._plot_spec.addLegend(offset=(5, 5))

        self._curve_spec = self._plot_spec.plot(
            self._freq_axis,
            self._spec_array,
            pen=pg.mkPen("#d62728", width=1),
            name="Spectrum",
        )

        # Вертикальные линии целевых DTMF-частот.
        colors: List[str] = [
            "#2ca02c",
            "#ff7f0e",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]

        try:
            dash_style = QtCore.Qt.PenStyle.DashLine
        except AttributeError:
            dash_style = QtCore.Qt.DashLine

        for i, f in enumerate(self._config.all_dtmf_freqs):
            ff = float(f)

            if ff <= self._max_spec_hz:
                self._plot_spec.addItem(
                    pg.InfiniteLine(
                        pos=ff,
                        angle=90,
                        pen=pg.mkPen(
                            color=colors[i % len(colors)],
                            width=1,
                            style=dash_style,
                        ),
                    )
                )

        # Маркеры обнаруженных частот.
        self._marker_low = self._plot_spec.plot(
            [],
            [],
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolBrush="y",
            name="Low freq",
        )

        self._marker_high = self._plot_spec.plot(
            [],
            [],
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolBrush="c",
            name="High freq",
        )

        # ------------------------------------------------------------------
        # Текстовые блоки
        # ------------------------------------------------------------------
        self._label_symbol = layout.addLabel(
            "Symbol: —",
            row=2,
            col=0,
            justify="center",
            color="r",
        )

        self._label_rms = layout.addLabel(
            "RMS: 0.000\nState: IDLE",
            row=3,
            col=0,
            justify="left",
            color="w",
        )

        # Растягиваем графики, подписи оставляем компактными.
        try:
            layout.setRowStretchFactor(0, 3)
            layout.setRowStretchFactor(1, 3)
            layout.setRowStretchFactor(2, 0)
            layout.setRowStretchFactor(3, 0)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Timer callback
    # ------------------------------------------------------------------
    def _render(self) -> None:
        """
        Обновление графиков по таймеру.
        Вызывается в GUI-потоке.
        """
        if (
                self._curve_osc is None
                or self._curve_spec is None
                or self._marker_low is None
                or self._marker_high is None
                or self._label_symbol is None
                or self._label_rms is None
        ):
            return

        if not self._take_pending():
            return

        # ------------------------------------------------------------------
        # Осциллограмма
        # ------------------------------------------------------------------
        time_data = self._time_data

        if time_data.size:
            n = time_data.size

            if n == self._osc_n:
                x = self._osc_x
            else:
                if n != self._last_osc_len:
                    self._last_osc_x = np.arange(-n, 0, dtype=np.float32)
                    self._last_osc_len = n

                x = self._last_osc_x

            self._curve_osc.setData(x, time_data)
        else:
            self._curve_osc.setData([], [])

        # ------------------------------------------------------------------
        # Спектр
        # ------------------------------------------------------------------
        spec = self._spec_array

        if spec.size == self._freq_axis.size:
            self._curve_spec.setData(self._freq_axis, spec)
        else:
            m = min(spec.size, self._freq_axis.size)
            self._curve_spec.setData(self._freq_axis[:m], spec[:m])

        # ------------------------------------------------------------------
        # Маркеры
        # ------------------------------------------------------------------
        info = self._detected_info

        if info is not None:
            low_f, low_i, high_f, high_i = info

            if low_i is not None and 0 <= low_i < spec.size:
                self._marker_low.setData([low_f], [float(spec[low_i])])
            else:
                self._marker_low.setData([low_f], [0.0])

            if high_i is not None and 0 <= high_i < spec.size:
                self._marker_high.setData([high_f], [float(spec[high_i])])
            else:
                self._marker_high.setData([high_f], [0.0])
        else:
            self._marker_low.setData([], [])
            self._marker_high.setData([], [])

        # ------------------------------------------------------------------
        # Текстовая информация
        # ------------------------------------------------------------------
        self._frame_count += 1

        active = bool(self._detected_symbol)

        if active != self._last_symbol_active or self._detected_symbol != self._last_symbol:
            text = f"Symbol: {self._detected_symbol}" if active else "Symbol: —"
            color = "g" if active else "r"

            try:
                self._label_symbol.setText(text, color=color)
            except TypeError:
                self._label_symbol.setText(text)
                try:
                    self._label_symbol.setAttr("color", color)
                except Exception:
                    pass

            self._last_symbol = self._detected_symbol
            self._last_symbol_active = active

        if (
                self._frame_count % self._text_update_frames == 0
                or self._state_label != self._last_state_label
        ):
            self._label_rms.setText(
                f"RMS: {self._rms_value:.3f}\nState: {self._state_label}"
            )
            self._last_state_label = self._state_label

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------
    def __enter__(self) -> "DTMFVisualizer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def is_running(self) -> bool:
        """
        Возвращает True, если визуализация запущена.
        """
        return self._widget is not None and self._timer is not None
