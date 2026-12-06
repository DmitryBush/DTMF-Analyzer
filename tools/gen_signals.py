"""
Генерация учебно-тестовых сигналов для DTMF-анализатора.

Функции:
    gen_dtmf(freq_low, freq_high, duration, sample_rate) -> np.ndarray
    gen_sine(freq, duration, sample_rate, amplitude=1.0) -> np.ndarray
    gen_noise(duration, sample_rate, amplitude=0.01, seed=42) -> np.ndarray
    gen_dtmf_sequence(pairs, duration_per=0.2, silence_between=0.1, sample_rate=8000) -> np.ndarray

Пример:
    >>> from tools.gen_signals import gen_dtmf, gen_sine, gen_noise
    >>> tone = gen_dtmf(697, 1209, 0.2, 8000)
    >>> sine = gen_sine(1000, 0.5, 8000)
    >>> noise = gen_noise(0.5, 8000)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray


def gen_dtmf(
        freq_low: int,
        freq_high: int,
        duration: float,
        sample_rate: int = 8000,
        amplitude: float = 0.5,
) -> NDArray[np.float64]:
    """
    Сгенерировать DTMF-сигнал из двух частот.

    Args:
        freq_low: Частота низкой группы (697, 770, 852, 941 Гц).
        freq_high: Частота высокой группы (1209, 1336, 1477, 1633 Гц).
        duration: Длительность в секундах.
        sample_rate: Частота дискретизации.
        amplitude: Амплитуда каждого тона.

    Returns:
        Массив сэмплов float64.
    """
    t: NDArray[np.float64] = np.arange(int(duration * sample_rate), dtype=np.float64) / sample_rate
    return amplitude * (
            np.sin(2 * np.pi * freq_low * t)
            + np.sin(2 * np.pi * freq_high * t)
    )


def gen_sine(
        freq: float,
        duration: float,
        sample_rate: int = 8000,
        amplitude: float = 1.0,
) -> NDArray[np.float64]:
    """
    Сгенерировать синусоидальный сигнал.

    Args:
        freq: Частота в Гц.
        duration: Длительность в секундах.
        sample_rate: Частота дискретизации.
        amplitude: Амплитуда.

    Returns:
        Массив сэмплов float64.
    """
    t: NDArray[np.float64] = np.arange(int(duration * sample_rate), dtype=np.float64) / sample_rate
    return amplitude * np.sin(2 * np.pi * freq * t)


def gen_noise(
        duration: float,
        sample_rate: int = 8000,
        amplitude: float = 0.01,
        seed: int = 42,
) -> NDArray[np.float64]:
    """
    Сгенерировать белый шум.

    Args:
        duration: Длительность в секундах.
        sample_rate: Частота дискретизации.
        amplitude: Амплитуда шума.
        seed: Сид для воспроизводимости.

    Returns:
        Массив сэмплов float64.
    """
    rng: np.random.Generator = np.random.default_rng(seed)
    n_samples: int = int(duration * sample_rate)
    return amplitude * rng.standard_normal(n_samples)


def gen_dtmf_sequence(
        pairs: List[Tuple[int, int]],
        duration_per: float = 0.2,
        silence_between: float = 0.1,
        sample_rate: int = 8000,
) -> NDArray[np.float64]:
    """
    Сгенерировать последовательность DTMF-сигналов с паузами.

    Args:
        pairs: Список пар (freq_low, freq_high).
        duration_per: Длительность каждого символа.
        silence_between: Длительность паузы между символами.
        sample_rate: Частота дискиретизации.

    Returns:
        Массив сэмплов float64.
    """
    segments: List[NDArray[np.float64]] = []
    for i, (f_low, f_high) in enumerate(pairs):
        segments.append(gen_dtmf(f_low, f_high, duration_per, sample_rate))
        if i < len(pairs) - 1:
            segments.append(gen_noise(silence_between, sample_rate, amplitude=0.0))
    return np.concatenate(segments)


def gen_sine_for_dtmf(
        freq: float,
        duration: float,
        sample_rate: int = 8000,
) -> NDArray[np.float64]:
    """
    Сгенерировать синусоидальный сигнал для тестирования триггеров
    manual/level (не DTMF, один тон).

    Args:
        freq: Частота в Гц (не из DTMF-диапазона).
        duration: Длительность в секундах.
        sample_rate: Частота дискретизации.

    Returns:
        Массив сэмплов float64.
    """
    return gen_sine(freq, duration, sample_rate, amplitude=0.5)
