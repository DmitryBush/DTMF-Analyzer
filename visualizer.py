"""
Real-time визуализация DTMF-сигналов на PyQtGraph.
Pre-allocated буферы, минимум аллокаций в горячем пути.
"""
from __future__ import annotations

import logging
import math
import threading
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore
except ImportError as exc:
    raise ImportError(
        "pip install pyqtgraph PyQt6"
    ) from exc

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.visualizer")

pg.setConfigOptions(
    antialias=False,
    useOpenGL=False,
    background="k",
    foreground="w",
)


class DTMFVisualizer:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._fps = max(5, int(getattr(config, "viz_fps", 30)))
        self._interval_ms = max(10, int(1000 / self._fps))
        self._sample_rate = float(config.sample_rate)
        self._max_osc_points = max(256, int(getattr(config, "viz_max_osc_points", 2048)))
        self._max_spec_hz = float(
            getattr(config, "viz_max_spec_hz", min(self._sample_rate / 2.0, 2000.0))
        )
        self._spec_ylim = max(1e-9, float(getattr(config, "viz_spec_ylim", 1.0)))
        self._osc_ylim = max(1e-9, float(getattr(config, "viz_osc_ylim", 1.1)))
        self._text_update_frames = max(1, int(getattr(config, "viz_text_update_frames", 3)))

        # Qt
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

        # Данные
        self._lock = threading.Lock()
        self._chunk_size = int(config.chunk_size)
        self._n_fft = int(min(getattr(config, "fft_bins", self._chunk_size), self._chunk_size))
        self._n_fft = max(1, self._n_fft)

        # Осциллограмма: децимация
        self._osc_decim = max(1, math.ceil(self._chunk_size / self._max_osc_points))
        self._osc_n = max(1, math.ceil(self._chunk_size / self._osc_decim))

        # Pre-allocated буферы
        self._osc_x = np.arange(-self._osc_n, 0, dtype=np.float32)
        self._time_data = np.zeros(self._osc_n, dtype=np.float32)

        # Спектр
        freq_full = np.fft.rfftfreq(self._n_fft, d=1.0 / self._sample_rate)
        max_freq = min(self._sample_rate / 2.0, self._max_spec_hz)
        self._spec_len = max(1, int(np.searchsorted(freq_full, max_freq, side="right")))
        self._freq_axis = freq_full[: self._spec_len].astype(np.float32)
        self._spec_array = np.zeros(self._spec_len, dtype=np.float32)

        # Маппинг частот → индексы спектра
        self._symbol_freqs: Dict[str, Tuple[float, float]] = {}
        for (low, high), sym in config.symbols.items():
            self._symbol_freqs[sym] = (float(low), float(high))

        self._freq_to_index: Dict[float, int] = {}
        for f in config.all_dtmf_freqs:
            ff = float(f)
            idx = int(round(ff * self._n_fft / self._sample_rate))
            if 0 <= idx < self._spec_len:
                self._freq_to_index[ff] = idx

        self._symbol_info: Dict[str, Tuple[float, Optional[int], float, Optional[int]]] = {}
        for sym, (low, high) in self._symbol_freqs.items():
            self._symbol_info[sym] = (
                low, self._freq_to_index.get(low),
                high, self._freq_to_index.get(high),
            )

        # Pending данные
        self._pending_audio: Optional[np.ndarray] = None
        self._pending_energies: Optional[Dict[str, float]] = None
        self._pending_symbol: Optional[str] = None
        self._pending_state: str = "IDLE"
        self._has_new_data: bool = False

        # Состояние отрисовки
        self._detected_symbol: Optional[str] = None
        self._detected_info = None
        self._state_label = "IDLE"
        self._rms_value = 0.0
        self._frame_count = 0
        self._last_symbol: Optional[str] = None
        self._last_symbol_active = False
        self._last_state_label = ""

    # ------------------------------------------------------------------
    # Qt app / widget
    # ------------------------------------------------------------------
    def _ensure_app(self):
        if self._app is None:
            self._app = pg.mkQApp()
        return self._app

    def get_widget(self):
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
        widget = self.get_widget()
        if widget is not None:
            widget.show()
        logger.info("Visualizer started: fps=%d", self._fps)

    def exec(self) -> int:
        self.start()
        app = self._app
        if app is None:
            return 1
        try:
            return app.exec() if hasattr(app, "exec") else app.exec_()
        finally:
            self.stop()

    def run(self) -> int:
        return self.exec()

    def process_events(self) -> None:
        if self._app is not None:
            self._app.processEvents()

    def stop(self) -> None:
        logger.info("Stopping visualizer")
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None
        if self._widget is not None:
            try:
                self._widget.close()
            except Exception:
                pass
            self._widget = None

    def _on_widget_destroyed(self, *args) -> None:
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None
        self._widget = None

    # ------------------------------------------------------------------
    # Обновление из рабочего потока
    # ------------------------------------------------------------------
    def update(
            self,
            audio_data: np.ndarray,
            energies: Dict[str, float],
            detected_symbol: Optional[str],
            state_label: str = "IDLE",
    ) -> None:
        audio_copy = None
        if audio_data is not None:
            audio_copy = np.asarray(audio_data, dtype=np.float32)

        energies_copy = dict(energies) if energies else None

        with self._lock:
            self._pending_audio = audio_copy
            self._pending_energies = energies_copy
            self._pending_symbol = detected_symbol
            self._pending_state = state_label
            self._has_new_data = True

    # ------------------------------------------------------------------
    # Обработка в GUI-потоке
    # ------------------------------------------------------------------
    def _take_pending(self) -> bool:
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
        self._detected_info = self._symbol_info.get(symbol) if symbol else None
        return True

    def _process_audio(self, data: np.ndarray) -> None:
        flat = data.ravel()
        if flat.size == 0:
            self._time_data[:0] = 0
            self._rms_value = 0.0
            return

        self._rms_value = float(np.sqrt(np.mean(flat ** 2)))

        if self._osc_decim > 1:
            display = flat[:: self._osc_decim]
        else:
            display = flat

        n = min(len(display), self._osc_n)
        # Записываем в pre-allocated буфер
        self._time_data[:n] = display[:n]
        if n < self._osc_n:
            self._time_data[n:] = 0.0

    def _process_energies(self, energies: Dict[str, float]) -> None:
        self._spec_array[:] = 0.0
        for key, energy in energies.items():
            try:
                f = float(key)
            except (TypeError, ValueError):
                continue
            idx = self._freq_to_index.get(f)
            if idx is not None and 0 <= idx < self._spec_len:
                self._spec_array[idx] = energy

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self._widget = pg.GraphicsLayoutWidget()
        self._widget.setWindowTitle("DTMF Analyzer")
        self._widget.resize(1000, 700)

        try:
            self._widget.destroyed.connect(self._on_widget_destroyed)
        except Exception:
            pass

        layout = self._widget.ci
        self._layout = layout

        # Осциллограмма
        self._plot_osc = layout.addPlot(row=0, col=0)
        self._plot_osc.setTitle("Oscilloscope")
        self._plot_osc.setLabel("bottom", "Time (samples)")
        self._plot_osc.setLabel("left", "Amplitude")
        self._plot_osc.showGrid(x=True, y=True, alpha=0.3)
        self._plot_osc.setRange(
            xRange=(-self._osc_n, 0),
            yRange=(-self._osc_ylim, self._osc_ylim),
            padding=0,
        )
        self._plot_osc.setMouseEnabled(x=False, y=False)
        self._plot_osc.setMenuEnabled(False)
        self._plot_osc.hideButtons()

        self._curve_osc = self._plot_osc.plot(
            self._osc_x, self._time_data,
            pen=pg.mkPen("#1f77b4", width=1),
        )
        self._curve_osc.setDownsampling(auto=True, method="peak")
        self._curve_osc.setClipToView(True)

        # Спектр
        self._plot_spec = layout.addPlot(row=1, col=0)
        self._plot_spec.setTitle("Spectrum — DTMF Detection")
        self._plot_spec.setLabel("bottom", "Frequency (Hz)")
        self._plot_spec.setLabel("left", "Energy")
        self._plot_spec.showGrid(x=True, y=True, alpha=0.3)
        self._plot_spec.setMouseEnabled(x=False, y=False)
        self._plot_spec.setMenuEnabled(False)
        self._plot_spec.hideButtons()

        upper_hz = float(self._freq_axis[-1]) if self._freq_axis.size else 1.0
        self._plot_spec.setRange(
            xRange=(0.0, max(upper_hz, 1.0)),
            yRange=(0.0, self._spec_ylim),
            padding=0,
        )

        self._curve_spec = self._plot_spec.plot(
            self._freq_axis, self._spec_array,
            pen=pg.mkPen("#d62728", width=1),
        )

        # Вертикальные линии целевых частот
        colors = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
                  "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
        try:
            dash = QtCore.Qt.PenStyle.DashLine
        except AttributeError:
            dash = QtCore.Qt.DashLine

        for i, f in enumerate(self._config.all_dtmf_freqs):
            ff = float(f)
            if ff <= self._max_spec_hz:
                self._plot_spec.addItem(
                    pg.InfiniteLine(
                        pos=ff, angle=90,
                        pen=pg.mkPen(color=colors[i % len(colors)], width=1, style=dash),
                    )
                )

        # Маркеры
        self._marker_low = self._plot_spec.plot(
            [], [], pen=None, symbol="o", symbolSize=10, symbolBrush="y",
        )
        self._marker_high = self._plot_spec.plot(
            [], [], pen=None, symbol="o", symbolSize=10, symbolBrush="c",
        )

        # Текст
        self._label_symbol = layout.addLabel("Symbol: —", row=2, col=0, justify="center", color="r")
        self._label_rms = layout.addLabel("RMS: 0.000\nState: IDLE", row=3, col=0, justify="left", color="w")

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
        if (self._curve_osc is None or self._curve_spec is None
                or self._marker_low is None or self._marker_high is None
                or self._label_symbol is None or self._label_rms is None):
            return

        if not self._take_pending():
            return

        # Осциллограмма
        self._curve_osc.setData(self._osc_x, self._time_data)

        # Спектр
        self._curve_spec.setData(self._freq_axis, self._spec_array)

        # Маркеры
        info = self._detected_info
        if info is not None:
            low_f, low_i, high_f, high_i = info
            if low_i is not None and 0 <= low_i < len(self._spec_array):
                self._marker_low.setData([low_f], [float(self._spec_array[low_i])])
            else:
                self._marker_low.setData([low_f], [0.0])
            if high_i is not None and 0 <= high_i < len(self._spec_array):
                self._marker_high.setData([high_f], [float(self._spec_array[high_i])])
            else:
                self._marker_high.setData([high_f], [0.0])
        else:
            self._marker_low.setData([], [])
            self._marker_high.setData([], [])

        # Текст
        self._frame_count += 1
        active = bool(self._detected_symbol)
        if active != self._last_symbol_active or self._detected_symbol != self._last_symbol:
            text = f"Symbol: {self._detected_symbol}" if active else "Symbol: —"
            color = "g" if active else "r"
            try:
                self._label_symbol.setText(text, color=color)
            except TypeError:
                self._label_symbol.setText(text)
            self._last_symbol = self._detected_symbol
            self._last_symbol_active = active

        if self._frame_count % self._text_update_frames == 0 or self._state_label != self._last_state_label:
            self._label_rms.setText(f"RMS: {self._rms_value:.3f}\nState: {self._state_label}")
            self._last_state_label = self._state_label

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------
    def __enter__(self) -> "DTMFVisualizer":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def is_running(self) -> bool:
        return self._widget is not None and self._timer is not None