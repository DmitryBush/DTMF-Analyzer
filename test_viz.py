#!/usr/bin/env python3
"""Минимальный тест pyqtgraph-визуализатора без main.py."""
import sys
import numpy as np
import pyqtgraph as pg

print(f"pyqtgraph: {pg.__version__}")
print(f"Qt binding: {pg.Qt.QT_LIB}")

from pyqtgraph.Qt import QtCore

from config import Config
from visualizer import DTMFVisualizer

config = Config()
viz = DTMFVisualizer(config)
viz.start()
print("start() returned OK, entering exec_()...")

counter = [0]
def feed():
    counter[0] += 1
    n = config.chunk_size
    t = np.arange(n) / config.sample_rate
    audio = 0.3 * (np.sin(2*np.pi*697*t) + np.sin(2*np.pi*1209*t))
    energies = {str(f): (10.0 if f in (697, 1209) else 0.1)
                for f in config.all_dtmf_freqs}
    symbol = "1" if counter[0] > 5 else None
    viz.update(audio, energies, symbol, "DEBOUNCING" if symbol else "IDLE")

timer = QtCore.QTimer()
timer.timeout.connect(feed)
timer.start(50)

sys.exit(viz.exec_())