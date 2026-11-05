"""
Конфигурация приложения DTMF-Analyzer.
Все «магические числа» вынесены в класс Config для централизованного управления.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger: logging.Logger = logging.getLogger("dtmf.config")

# ---------------------------------------------------------------------------
# DTMF-частоты и маппинг
# ---------------------------------------------------------------------------
DTMF_LOW_FREQS: List[int] = [697, 770, 852, 941]
DTMF_HIGH_FREQS: List[int] = [1209, 1336, 1477, 1633]
DTMF_SYMBOLS: Dict[Tuple[int, int], str] = {
    (697, 1209): "1", (697, 1336): "2", (697, 1477): "3",
    (770, 1209): "4", (770, 1336): "5", (770, 1477): "6",
    (852, 1209): "7", (852, 1336): "8", (852, 1477): "9",
    (941, 1209): "*", (941, 1336): "0", (941, 1477): "#"
}


@dataclass(frozen=True)
class Config:
    """Неизменяемая конфигурация DTMF-анализатора."""

    # --- Аудио ---
    sample_rate: int = 8000
    """Частота дискретизации (Гц). Допустимые значения: 8000, 16000."""

    chunk_size: int = 1024
    """Размер аудио-чанка (сэмплов). Диапазон: 512–4096."""

    input_device: int = -1
    """Индекс аудио-устройства (-1 = устройство по умолчанию)."""

    # --- Алгоритм ---
    algorithm: str = "goertzel"
    """Метод детектирования: 'goertzel' или 'fft'."""

    # --- Частоты DTMF ---
    low_freqs: List[int] = field(default_factory=lambda: list(DTMF_LOW_FREQS))
    high_freqs: List[int] = field(default_factory=lambda: list(DTMF_HIGH_FREQS))
    symbols: Dict[Tuple[int, int], str] = field(default_factory=lambda: dict(DTMF_SYMBOLS))

    # --- Допуск частоты (Гц) ---
    frequency_tolerance: int = 15

    # --- Пороги энергии ---
    energy_threshold: float = 0.05
    max_energy: float = 500000.0

    # --- Twist detection (дБ) ---
    twist_min: float = -10.0
    twist_max: float = 10.0
    peak_ratio_db: float = 10.0

    # --- Дебаунсинг ---
    debounce_frames: int = 1
    cooldown_frames: int = 1

    # --- Визуализация ---
    history_length: int = 4096
    fft_bins: int = 1024

    # --- Логирование ---
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.sample_rate not in (8000, 16000):
            raise ValueError(f"sample_rate must be 8000 or 16000, got {self.sample_rate}")
        if not (512 <= self.chunk_size <= 4096):
            raise ValueError(f"chunk_size must be 512-4096, got {self.chunk_size}")
        if self.algorithm not in ("goertzel", "fft"):
            raise ValueError(f"algorithm must be 'goertzel' or 'fft', got {self.algorithm}")
        if self.frequency_tolerance < 0:
            raise ValueError("frequency_tolerance must be non-negative")
        if self.energy_threshold < 0:
            raise ValueError("energy_threshold must be non-negative")
        if self.max_energy <= 0:
            raise ValueError("max_energy must be positive")

    @cached_property
    def goertzel_k(self) -> Dict[str, int]:
        N: int = self.chunk_size
        fs: int = self.sample_rate
        all_freqs: List[int] = self.low_freqs + self.high_freqs
        return {str(f): round(f * N / fs) for f in all_freqs}

    @property
    def all_dtmf_freqs(self) -> List[int]:
        return sorted(set(self.low_freqs + self.high_freqs))