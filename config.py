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

import numpy as np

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
    sample_rate: int = 44100
    """Частота дискретизации (Гц). Стандартные: 8000, 16000, 
    22050, 32000, 44100, 48000. Для DTMF минимум 8000 (Найквист 4000 > 1633)."""

    # --- Визуализация (RPi-friendly tunables) ---
    viz_update_ms: int = 16
    """Интервал между кадрами анимации, мс. Desktop: 50, RPi: 100."""

    viz_figsize: Tuple[float, float] = (8.0, 6.0)
    """Размер окна matplotlib в дюймах. RPi: (6, 4) или меньше."""

    viz_dpi: int = 100
    """DPI окна matplotlib. RPi: 80 и ниже."""

    chunk_size: int = 512   #1024
    """Размер аудио-чанка (сэмплов). Диапазон: 512–4096."""

    input_device: int = -1
    """
    Индекс аудио-устройства (-1 = устройство по умолчанию).
    Используйте --list-devices для просмотра доступных устройств.
    Индекс соответствует отображаемому номеру в списке (0, 1, 2, ...).
    """

    # --- Алгоритм ---
    algorithm: str = "fft"
    """Метод детектирования: 'goertzel' или 'fft'."""

    # --- Частоты DTMF ---
    low_freqs: List[int] = field(default_factory=lambda: list(DTMF_LOW_FREQS))
    high_freqs: List[int] = field(default_factory=lambda: list(DTMF_HIGH_FREQS))
    symbols: Dict[Tuple[int, int], str] = field(default_factory=lambda: dict(DTMF_SYMBOLS))

    # --- Допуск частоты (Гц) ---
    frequency_tolerance: int = 15
    """Допуск ±15 Гц от целевой частоты DTMF для компенсации jitter."""

    # --- Пороги энергии ---
    energy_threshold: float = 0.02
    """Порог RMS для отсечения тишины / фонового шума."""

    max_energy: float = 500000.0
    """Максимальная допустимая энергия (перегрузка микрофона)."""

    # --- Twist detection (дБ) ---
    twist_min: float = -10.0
    """Минимальная разница между тонами (дБ)."""

    twist_max: float = 10.0
    """Максимальная разница между тонами (дБ)."""

    peak_ratio_db: float = 8.0
    """Минимальное превосходство победителя над вторым местом (дБ)."""

    # --- Дебаунсинг ---
    debounce_frames: int = 2
    """Количество последовательных чанков с детектированием для срабатывания."""

    cooldown_frames: int = 4
    """Количество чанков игнорирования после срабатывания (cooldown)."""

    # --- Визуализация ---
    history_length: int = 4096
    """Длина буфера истории для осциллограммы (сэмплы)."""

    fft_bins: int = 1024
    """Количество точек БПФ для спектрального графика."""

    # --- Логирование ---
    log_level: str = "INFO"
    """Уровень логирования."""

    # --- Режим однократного захвата (--once) ---
    once_mode: bool = False
    """Режим однократного захвата первого DTMF-символа."""

    trigger: str = "dtmf"
    """Триггер захвата: 'dtmf' (первый DTMF), 'manual' (клавиша), 'level' (RMS > порога)."""

    capture_timeout: float = 30.0
    """Максимальное время прослушивания в режиме --once (секунды)."""

    context_seconds: float = 1.0
    """Длительность контекстного фрейма до и после триггера (секунды)."""

    save_report: bool = False
    """Сохранять отчёт (PNG + WAV + JSON) при --save-report."""

    report_dir: str = "reports"
    """Каталог для сохранения отчётов."""

    spectrum_db: bool = True
    """Показывать спектр в dB."""

    show_samples: bool = True
    """Отображать оцифрованные отсчёты на панели zoom."""

    show_two_sided: bool = True
    """Показывать двусторонний спектр (панель 4)."""

    clip_threshold: float = 0.99
    """Порог клиппинга для индикатора."""

    # --- Предвычисленные cos/sin-матрицы (float32) ---
    _cos_mat: np.ndarray = field(init=False, repr=False)
    _sin_mat: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Валидация параметров и предвычисление cos/sin-матриц."""
        _VALID_SAMPLE_RATES = (8000, 11025, 16000, 22050, 32000, 44100, 48000)
        if self.sample_rate not in _VALID_SAMPLE_RATES:
            raise ValueError(
                f"sample_rate must be one of {_VALID_SAMPLE_RATES}, "
                f"got {self.sample_rate}"
            )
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

        # Предвычисление cos/sin-матриц для алгоритма Гёрцеля (float32 для NEON SIMD)
        object.__setattr__(self, "_cos_mat", self._build_cos_sin_matrices()[0])
        object.__setattr__(self, "_sin_mat", self._build_cos_sin_matrices()[1])

    @staticmethod
    def _build_cos_sin_matrices() -> Tuple[np.ndarray, np.ndarray]:
        """
        Предвычислить cos/sin-матрицы для алгоритма Гёрцеля.

        Returns:
            Кортеж (cos_mat, sin_mat) типа float32, shape (F, N).
        """
        N: int = 1024  # chunk_size по умолчанию
        fs: int = 8000
        all_freqs: List[int] = DTMF_LOW_FREQS + DTMF_HIGH_FREQS
        k = np.round(
            np.array(all_freqs, dtype=np.float32) * N / fs
        ).astype(np.int64)
        n = np.arange(N, dtype=np.float32)
        angles = 2.0 * np.pi * np.outer(k, n) / N  # (F, N)
        cos_mat: np.ndarray = np.ascontiguousarray(np.cos(angles), dtype=np.float32)
        sin_mat: np.ndarray = np.ascontiguousarray(-np.sin(angles), dtype=np.float32)
        return cos_mat, sin_mat

    @property
    def cos_mat(self) -> np.ndarray:
        """Предвычисленная cos-матрица для Goertzel (float32, shape=(16, N))."""
        return self._cos_mat

    @property
    def sin_mat(self) -> np.ndarray:
        """Предвычисленная sin-матрица для Goertzel (float32, shape=(16, N))."""
        return self._sin_mat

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
