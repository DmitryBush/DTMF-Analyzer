"""
Общие DSP-функции DTMF-Analyzer: окно, спектр, выбор кадра, измерение пика.
Зависимости: только numpy + stdlib (ничего нового в env не требуется).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

logger: logging.Logger = logging.getLogger("dtmf.dsp")

DB_EPS: float = 1e-12
DB_FLOOR: float = -120.0
_WIN_CACHE: Dict[int, NDArray[np.float64]] = {}


def hann(N: int) -> NDArray[np.float64]:
    """Окно Ханна float64 с кэшем по длине (не пересчитывать каждый кадр)."""
    w = _WIN_CACHE.get(N)
    if w is None:
        w = np.hanning(N).astype(np.float64)
        _WIN_CACHE[N] = w
    return w


def remove_dc(x: NDArray) -> NDArray[np.float64]:
    """Убрать постоянную составляющую (DC-offset микрофона)."""
    x = np.asarray(x, dtype=np.float64)
    return x - float(np.mean(x)) if x.size else x


def rms(x: NDArray) -> float:
    """RMS кадра."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def clip_percent(x: NDArray, threshold: float = 0.99) -> float:
    """Доля отсчётов на полной шкале, % (индикатор перегрузки)."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(np.abs(x) >= threshold) * 100.0) if x.size else 0.0


def bin_index(f: float, N: int, fs: int) -> int:
    """Номер ближайшего бина ДПФ для частоты f: k = round(f*N/fs)."""
    return int(round(f * N / fs))


def amplitude_spectrum(
    frame: NDArray,
    fs: int,
    two_sided: bool = False,
    apply_window: bool = True,
    dc_block: bool = True,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Амплитудный спектр с компенсацией когерентного усиления окна.

    Односторонний (rfft): gain = sum(w)/2  -> синус амплитуды A даёт ровно A (0 dB при A=1).
    Двусторонний (fft):   gain = sum(w)    -> каждая из линий +/-f0 даёт A/2 (-6 dB).
    Разница ровно x2 (+6.02 dB) — это и есть переход односторонний <-> двусторонний.

    Returns: (freqs, mag_db, mag_lin)
    """
    x = np.asarray(frame, dtype=np.float64)
    N = len(x)
    if dc_block:
        x = remove_dc(x)
    w = hann(N) if apply_window else np.ones(N, dtype=np.float64)
    xw = x * w
    gain = float(w.sum()) / (1.0 if two_sided else 2.0)
    gain = max(gain, DB_EPS)
    if two_sided:
        X = np.fft.fftshift(np.fft.fft(xw))
        freqs = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))
    else:
        X = np.fft.rfft(xw)
        freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    mag = np.abs(X) / gain
    mag_db = 20.0 * np.log10(mag + DB_EPS)
    return freqs, mag_db, mag


def measure_peak(
    freqs: NDArray[np.float64],
    mag_db: NDArray[np.float64],
    f_target: float,
    search_hz: float = 60.0,
) -> Dict[str, float]:
    """
    Измерить пик около f_target: бин, уточнённая частота (парабола по dB),
    уровень в dB и отклонение от номинала в Гц и %.
    """
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    k0 = int(np.argmin(np.abs(freqs - f_target)))
    span = max(2, int(round(search_hz / df)))
    lo = max(1, k0 - span)
    hi = min(len(mag_db) - 2, k0 + span)
    k = lo + int(np.argmax(mag_db[lo:hi + 1])) if hi >= lo else k0
    k = int(np.clip(k, 1, len(mag_db) - 2))
    a, b, c = float(mag_db[k - 1]), float(mag_db[k]), float(mag_db[k + 1])
    den = a - 2.0 * b + c
    delta = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    f_hat = float(freqs[k] + delta * df)
    level = float(b - 0.25 * (a - c) * delta)   # вершина параболы
    return {
        "k": k,
        "f_bin": float(freqs[k]),
        "f_hat": f_hat,
        "level_db": level,
        "err_hz": f_hat - float(f_target),
        "err_pct": 100.0 * (f_hat - float(f_target)) / float(f_target),
    }


def pick_frame(
    context: NDArray,
    N: int,
    fs: int,
    freqs: Sequence[int],
    hop: Optional[int] = None,
) -> Tuple[int, float]:
    """
    Выбрать лучший аналитический кадр внутри контекста.
    Критерий: доля энергии спектра, приходящаяся на 8 полос DTMF
    (устойчивее, чем RMS: не ловит щелчки, речь и паузы).

    Returns: (start_index, score 0..1)
    """
    ctx = np.asarray(context, dtype=np.float64)
    if len(ctx) < N:
        ctx = np.pad(ctx, (0, N - len(ctx)))
    hop = int(hop) if hop and hop > 0 else max(1, N // 8)
    idx = np.array([bin_index(f, N, fs) for f in freqs], dtype=np.intp)
    w = hann(N)
    best_score, best_start = -1.0, 0
    for s in range(0, len(ctx) - N + 1, hop):
        seg = remove_dc(ctx[s:s + N])
        P = np.abs(np.fft.rfft(seg * w)) ** 2
        total = float(P.sum()) + DB_EPS
        score = float(P[idx].sum() / total)
        if score > best_score:
            best_score, best_start = score, s
    return best_start, best_score