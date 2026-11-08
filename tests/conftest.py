"""
Общие фикстуры для всех тестов DTMF-анализатора.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Добавляем корень проекта в sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config
from dtmf_decoder import DTMFDetector, FFTDecoder, GoertzelDecoder


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------
@pytest.fixture
def config() -> Config:
    """Базовая конфигурация для тестов."""
    return Config(sample_rate=8000, chunk_size=1024)


@pytest.fixture
def config_fft() -> Config:
    """Конфигурация с алгоритмом FFT."""
    return Config(sample_rate=8000, chunk_size=1024, algorithm="fft")


# ---------------------------------------------------------------------------
# Декодеры
# ---------------------------------------------------------------------------
@pytest.fixture
def goertzel_decoder(config: Config) -> GoertzelDecoder:
    return GoertzelDecoder(config)


@pytest.fixture
def fft_decoder(config_fft: Config) -> FFTDecoder:
    return FFTDecoder(config_fft)


@pytest.fixture
def detector(config: Config) -> DTMFDetector:
    return DTMFDetector(config)


# ---------------------------------------------------------------------------
# Синтетические сигналы
# ---------------------------------------------------------------------------
@pytest.fixture
def dtmf_signal_1(config: Config) -> np.ndarray:
    """Синтетический сигнал для кнопки '1' (697 Hz + 1209 Hz)."""
    t = np.arange(config.chunk_size) / config.sample_rate
    return np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)


@pytest.fixture
def dtmf_signal_0(config: Config) -> np.ndarray:
    """Синтетический сигнал для кнопки '0' (941 Hz + 1336 Hz)."""
    t = np.arange(config.chunk_size) / config.sample_rate
    return np.sin(2 * np.pi * 941 * t) + np.sin(2 * np.pi * 1336 * t)


@pytest.fixture
def dtmf_signal_star(config: Config) -> np.ndarray:
    """Синтетический сигнал для кнопки '*' (941 Hz + 1209 Hz)."""
    t = np.arange(config.chunk_size) / config.sample_rate
    return np.sin(2 * np.pi * 941 * t) + np.sin(2 * np.pi * 1209 * t)


@pytest.fixture
def silence(config: Config) -> np.ndarray:
    return np.zeros(config.chunk_size)


@pytest.fixture
def noise(config: Config) -> np.ndarray:
    return np.random.RandomState(42).randn(config.chunk_size) * 0.01


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_rate() -> int:
    return 8000
