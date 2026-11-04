"""
Конфигурация приложения DTMF-Analyzer.

Все «магические числа» (частоты DTMF, пороги, размеры буферов)
вынесены в класс Config для централизованного управления.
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
    (697, 1209): "1", (697, 1336): "2", (697, 1477): "3", (697, 1633): "A",
    (770, 1209): "4", (770, 1336): "5", (770, 1477): "6", (770, 1633): "B",
    (852, 1209): "7", (852, 1336): "8", (852, 1477): "9", (852, 1633): "C",
    (941, 1209): "*", (941, 1336): "0", (941, 1477): "#", (941, 1633): "D",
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
    """
    Индекс аудио-устройства (-1 = устройство по умолчанию).
    Используйте --list-devices для просмотра доступных устройств.
    Индекс соответствует отображаемому номеру в списке (0, 1, 2, ...).
    """

    # --- Алгоритм ---
    algorithm: str = "goertzel"
    """Метод детектирования: 'goertzel' или 'fft'."""

    # --- Частоты DTMF ---
    low_freqs: List[int] = field(default_factory=lambda: list(DTMF_LOW_FREQS))
    high_freqs: List[int] = field(default_factory=lambda: list(DTMF_HIGH_FREQS))
    symbols: Dict[Tuple[int, int], str] = field(default_factory=lambda: dict(DTMF_SYMBOLS))

    # --- Допуск частоты (Гц) ---
    frequency_tolerance: int = 15
    """Допуск ±15 Гц от целевой частоты DTMF для компенсации jitter."""

    # --- Пороги энергии ---
    energy_threshold: float = 0.1
    """Порог RMS для отсечения тишины / фонового шума.
    Типичные микрофоны дают RMS 0.01–0.1 при разговоре.
    0.5 отсекает тишину и слабый фоновый шум."""

    max_energy: float = 500000.0
    """Максимальная допустимая энергия (перегрузка микрофона)."""

    # --- Twist detection (дБ) ---
    twist_min: float = -10.0
    """Минимальная разница между тонами (дБ)."""

    twist_max: float = 10.0
    """Максимальная разница между тонами (дБ)."""

    peak_ratio_db: float = 10.0
    """Минимальное превосходство победителя над вторым местом (дБ)."""

    # --- Дебаунсинг ---
    debounce_frames: int = 3
    """Количество последовательных чанков с детектированием для срабатывания."""

    cooldown_frames: int = 10
    """Количество чанков игнорирования после срабатывания (cooldown)."""

    # --- Визуализация ---
    history_length: int = 4096
    """Длина буфера истории для осциллограммы (сэмплы)."""

    fft_bins: int = 1024
    """Количество точек БПФ для спектрального графика."""

    # --- Логирование ---
    log_level: str = "INFO"
    """Уровень логирования."""

    def __post_init__(self) -> None:
        """Валидация параметров."""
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
        """
        Вычисляет индексы k для алгоритма Гёрцеля для всех 16 целевых частот.

        k = round(f_target * N / f_sample), где N = chunk_size.
        Кэшируется на весь срок жизни Config — не пересчитывается.
        """
        N: int = self.chunk_size
        fs: int = self.sample_rate
        all_freqs: List[int] = self.low_freqs + self.high_freqs
        return {str(f): round(f * N / fs) for f in all_freqs}

    @property
    def all_dtmf_freqs(self) -> List[int]:
        """Все 8 уникальных частот DTMF (4 низкие + 4 высокие)."""
        return sorted(set(self.low_freqs + self.high_freqs))
