import logging
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from config import Config

logger = logging.getLogger("dtmf.visualizer")

pg.setConfigOptions(antialias=False, background="w", foreground="k")

_OSC_TARGET_POINTS: int = 256


# ---------------------------------------------------------------------------
# Совместимость PyQt5 / PyQt6 / PySide2 / PySide6
# ---------------------------------------------------------------------------
def _qt_exec(obj) -> int:
    """PyQt6/PySide6: .exec(); PyQt5/PySide2: .exec_()."""
    if hasattr(obj, "exec"):
        return obj.exec()
    return obj.exec_()


try:
    _DASH_LINE = QtCore.Qt.PenStyle.DashLine
except AttributeError:
    _DASH_LINE = QtCore.Qt.DashLine

try:
    _ALIGN_CENTER = QtCore.Qt.AlignmentFlag.AlignCenter
except AttributeError:
    _ALIGN_CENTER = QtCore.Qt.AlignCenter

class DTMFVisualizer:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._lock = threading.Lock()

        self._osc_y = np.zeros(_OSC_TARGET_POINTS, dtype=np.float64)
        self._bar_heights = np.zeros(8, dtype=np.float64)
        self._bar_colors: List[str] = []  # ТОЛЬКО строки, не QBrush!
        self._symbol_text = "—"
        self._info_text = "RMS: 0.000 | State: IDLE"

        self._all_freqs = list(config.all_dtmf_freqs)
        self._n_freqs = len(self._all_freqs)
        self._symbol_freqs = {
            sym: (int(low), int(high))
            for (low, high), sym in config.symbols.items()
        }
        self._freq_to_idx = {f: i for i, f in enumerate(self._all_freqs)}
        self._default_colors = [
            "#4C72B0" if f in config.low_freqs else "#8172B3"
            for f in self._all_freqs
        ]
        self._bar_colors = list(self._default_colors)

        step = max(1, config.chunk_size // _OSC_TARGET_POINTS)
        self._osc_x = (
            np.arange(-config.chunk_size, 0, step, dtype=np.float64)
            / config.sample_rate
        )
        self._osc_n = len(self._osc_x)

        self._app: Optional[QtWidgets.QApplication] = None
        self._win: Optional[pg.GraphicsLayoutWidget] = None
        self._plot_osc: Optional[pg.PlotItem] = None
        self._plot_spec: Optional[pg.PlotItem] = None
        self._curve_osc: Optional[pg.PlotDataItem] = None
        self._bars: Optional[pg.BarGraphItem] = None
        self._label_symbol: Optional[pg.LabelItem] = None
        self._label_info: Optional[pg.LabelItem] = None
        self._timer: Optional[QtCore.QTimer] = None
        self._running = False

    # ------------------------------------------------------------------
    def _create_gui(self) -> None:
        # mkQApp возвращает существующий QApplication или создаёт новый.
        # Это рекомендуемый pyqtgraph-способ — безопаснее QApplication([]).
        self._app = pg.mkQApp("DTMF Analyzer")

        self._win = pg.GraphicsLayoutWidget(title="DTMF Analyzer")
        self._win.resize(800, 600)
        self._win.ci.layout.setSpacing(0)

        # --- Осциллограмма ---
        self._plot_osc = self._win.addPlot(row=0, col=0, title="Oscilloscope")
        self._plot_osc.setYRange(-1.1, 1.1, padding=0)
        self._plot_osc.setXRange(float(self._osc_x[0]), 0.0, padding=0)
        self._plot_osc.showGrid(x=False, y=True, alpha=0.15)
        self._plot_osc.hideAxis("bottom")
        self._curve_osc = self._plot_osc.plot(pen=pg.mkPen("#1f77b4", width=1))

        # --- Спектр ---
        self._plot_spec = self._win.addPlot(row=1, col=0, title="DTMF Energy")
        self._plot_spec.setYRange(0, 1.1, padding=0)
        self._plot_spec.setXRange(-0.5, self._n_freqs - 0.5, padding=0)
        self._plot_spec.getAxis("bottom").setTicks(
            [[(i, str(f)) for i, f in enumerate(self._all_freqs)]]
        )
        self._bars = pg.BarGraphItem(
            x=np.arange(self._n_freqs),
            height=self._bar_heights,
            width=0.8,
            brushes=[pg.mkBrush(c) for c in self._default_colors],
            pen=None,
        )
        self._plot_spec.addItem(self._bars)

        # --- Текст ---
        self._label_symbol = pg.LabelItem(justify="center")
        self._label_info = pg.LabelItem(justify="left")
        self._win.addItem(self._label_symbol, row=2, col=0)
        self._win.addItem(self._label_info, row=3, col=0)
        self._label_symbol.setText(
            "<span style='font-size:24pt;color:#888'>—</span>"
        )
        self._label_info.setText(
            "<span style='font-size:9pt;font-family:monospace'>"
            "RMS: 0.000 | State: IDLE</span>"
        )

        self._win.show()

        # --- Таймер ---
        self._timer = QtCore.QTimer()
        self._timer.timeout.connect(self._redraw)
        self._timer.start(max(20, self._config.viz_update_ms))

    # ------------------------------------------------------------------
    def start(self) -> None:
        logger.info("Starting pyqtgraph visualizer")
        self._running = True
        self._create_gui()
        logger.info("Visualizer started (exec_ will block)")

    def stop(self) -> None:
        logger.info("Stopping visualizer")
        self._running = False
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None
        if self._win is not None:
            try:
                self._win.close()
            except Exception:
                pass
            self._win = None
        # quit() вызывается из main.py.stop()

    def exec_(self) -> int:
        if self._app is None:
            logger.error("exec_() called with no QApplication")
            return 1
        logger.info(">>> Entering Qt event loop")
        code = _qt_exec(self._app)
        logger.info("<<< Qt event loop exited with code %s", code)
        return code

    # ------------------------------------------------------------------
    def update(
        self,
        audio_data: np.ndarray,
        energies: Dict[str, float],
        detected_symbol: Optional[str],
        state_label: str = "IDLE",
    ) -> None:
        # Только числа и строки — НИКАКИХ Qt-объектов!
        with self._lock:
            if audio_data is not None and len(audio_data) > 0:
                step = max(1, len(audio_data) // self._osc_n)
                ds = audio_data[::step]
                m = min(len(ds), self._osc_n)
                self._osc_y[:m] = ds[:m]
                if m < self._osc_n:
                    self._osc_y[m:] = 0.0
                n = len(audio_data)
                rms = float(np.sqrt(np.dot(audio_data, audio_data) / n))
            else:
                self._osc_y.fill(0.0)
                rms = 0.0

            for i, f in enumerate(self._all_freqs):
                self._bar_heights[i] = energies.get(str(f), 0.0)
            mx = float(self._bar_heights.max())
            if mx > 0:
                self._bar_heights /= mx

            if detected_symbol and detected_symbol in self._symbol_freqs:
                low, high = self._symbol_freqs[detected_symbol]
                colors = list(self._default_colors)
                li = self._freq_to_idx.get(low)
                hi = self._freq_to_idx.get(high)
                if li is not None:
                    colors[li] = "#DD8452"
                if hi is not None:
                    colors[hi] = "#55A868"
                self._bar_colors = colors
                self._symbol_text = detected_symbol
            else:
                self._bar_colors = list(self._default_colors)
                self._symbol_text = "—"

            self._info_text = f"RMS: {rms:.4f} | State: {state_label}"

    # ------------------------------------------------------------------
    def _redraw(self) -> None:
        if not self._running:
            return
        with self._lock:
            osc_y = self._osc_y.copy()
            heights = self._bar_heights.copy()
            colors = list(self._bar_colors)  # строки!
            symbol = self._symbol_text
            info = self._info_text

        # QBrush создаётся ЗДЕСЬ — в GUI-потоке
        self._curve_osc.setData(self._osc_x, osc_y)
        self._bars.setOpts(
            height=heights,
            brushes=[pg.mkBrush(c) for c in colors],
        )

        if symbol != "—":
            self._label_symbol.setText(
                f"<span style='font-size:24pt;color:#2ca02c;font-weight:bold'>"
                f"{symbol}</span>"
            )
        else:
            self._label_symbol.setText(
                "<span style='font-size:24pt;color:#888'>—</span>"
            )
        self._label_info.setText(
            f"<span style='font-size:9pt;font-family:monospace'>{info}</span>"
        )

    # ------------------------------------------------------------------
    def finalize(
        self,
        audio_data: np.ndarray,
        detected: List[Tuple[float, str]],
        sample_rate: int,
    ) -> None:
        """
        Показать финальный график. НЕ вызывает exec_() повторно —
        вместо этого показывает модальное окно, которое блокируется само.
        """
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

        # Закрываем живое окно (если ещё открыто)
        if self._win is not None:
            self._win.close()
            self._win = None

        if self._app is None:
            return

        # --- Создаём окно с финальным результатом ---
        dialog = QtWidgets.QDialog()
        dialog.setWindowTitle("DTMF Final Result")
        dialog.resize(1000, 800)
        layout = QtWidgets.QVBoxLayout(dialog)

        glw = pg.GraphicsLayoutWidget()
        layout.addWidget(glw)

        # Осциллограмма всего файла
        p_osc = glw.addPlot(row=0, col=0, title="Full File Oscilloscope")
        p_osc.setLabel("bottom", "Time (s)")
        p_osc.setLabel("left", "Amplitude")
        t = np.arange(len(audio_data)) / sample_rate
        p_osc.plot(t, audio_data, pen=pg.mkPen("#1f77b4", width=0.5))
        for t_sec, sym in detected:
            # Вертикальная линия на месте символа
            p_osc.addLine(
                x=t_sec,
                pen=pg.mkPen("#d62728", style=_DASH_LINE),
            )
            # Текстовая метка над линией (в координатах данных)
            label = pg.TextItem(
                text=sym,
                color="#d62728",
                anchor=(0.5, 1.0),  # якорь: середина по X, низ по Y
            )
            p_osc.addItem(label)
            label.setPos(t_sec, 0.95)

            # Спектр
        p_spec = glw.addPlot(row=1, col=0, title="DTMF Frequencies — Max Energy")
        p_spec.setYRange(0, 1.1, padding=0)
        p_spec.getAxis("bottom").setTicks(
            [[(i, str(f)) for i, f in enumerate(self._all_freqs)]]
        )
        max_energies = np.zeros(self._n_freqs, dtype=np.float64)
        if len(audio_data) > 0:
            n_fft = min(4096, len(audio_data))
            chunk = audio_data[:n_fft]
            window = np.hanning(n_fft)
            spec = np.abs(np.fft.rfft(chunk * window)) ** 2 / np.sum(window ** 2)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
            for i, f in enumerate(self._all_freqs):
                j = int(np.argmin(np.abs(freqs - f)))
                max_energies[i] = float(spec[j])
            mx = max_energies.max() if max_energies.max() > 0 else 1.0
            max_energies /= mx
        p_spec.addItem(
            pg.BarGraphItem(
                x=np.arange(self._n_freqs),
                height=max_energies,
                width=0.8,
                brushes=[pg.mkBrush(c) for c in self._default_colors],
                pen=None,
            )
        )

        # Текст
        if detected:
            seq = "".join(s for _, s in detected)
            text = f"{len(detected)} symbols — sequence: {seq}"
            color = "lightgreen"
        else:
            text = "No DTMF symbols detected"
            color = "lightyellow"
        label = QtWidgets.QLabel(text)
        label.setAlignment(_ALIGN_CENTER)
        label.setStyleSheet(
            f"background:{color};padding:6px;font-weight:bold;font-size:12pt;"
        )
        layout.addWidget(label)

        # Модальный показ — блокируется сам, exec_() повторно НЕ нужен
        logger.info("Showing final dialog (modal) — close window to exit")
        _qt_exec(dialog)
        logger.info("Final dialog closed")

    def __enter__(self) -> "DTMFVisualizer":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()