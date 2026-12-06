"""
Конфигурация DTMF-Analyzer. Все «магические числа» — в одном месте.
Зависимости: numpy + stdlib.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, List, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger: logging.Logger = logging.getLogger("dtmf.config")

DTMF_LOW_FREQS: List[int] = [697, 770, 852, 941]
DTMF_HIGH_FREQS: List[int] = [1209, 1336, 1477, 1633]

# ВАЖНО: без хвостовых пробелов — иначе ломается склейка последовательности
# и имена файлов отчётов.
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
    """Гц. Для DTMF минимум 8000 (Найквист 4000 > 1633)."""
    chunk_size: int = 1024
    """N аналитического кадра, обязательно 2^n (512..4096)."""
    input_device: int = -1
    """Display-индекс устройства (-1 = по умолчанию)."""

    # --- Алгоритм ---
    algorithm: str = "fft"
    """'goertzel' (sparse DFT) или 'fft' (БПФ)."""

    low_freqs: List[int] = field(default_factory=lambda: list(DTMF_LOW_FREQS))
    high_freqs: List[int] = field(default_factory=lambda: list(DTMF_HIGH_FREQS))
    symbols: Dict[Tuple[int, int], str] = field(default_factory=lambda: dict(DTMF_SYMBOLS))

    # --- Допуск частоты ---
    freq_tolerance_pct: float = 1.5
    """Норматив: приём при |df| <= 1.5 %, отказ при >= 3.5 % (CCITT Q.24)."""
    frequency_tolerance: int = 15
    """Legacy-допуск в Гц. Используется только если freq_tolerance_pct <= 0."""
    check_frequency: bool = True
    """Реально проверять частоту пика (раньше поле игнорировалось)."""
    peak_search_hz: float = 60.0
    """Окно поиска пика вокруг номинала, Гц."""

    # --- Пороги ---
    energy_threshold: float = 0.02
    """Порог RMS (после вычитания DC)."""
    noise_gate_factor: float = 3.0
    """Порог = max(energy_threshold, noise_floor * factor)."""
    max_energy: float = 4.0
    """Порог перегрузки в новой нормировке: энергия = A^2 (A=1 -> 1.0)."""
    max_clip_percent: float = 5.0
    """Максимальная доля отсчётов на полной шкале, %."""
    clip_threshold: float = 0.99
    """Порог клиппинга для индикатора."""

    # --- Twist / margin (дБ) ---
    twist_min: float = -10.0
    """Нижняя граница 20*log10(A_low/A_high). Норматив: reverse twist <= 4 дБ."""
    twist_max: float = 10.0
    """Верхняя граница. Норматив: normal twist <= 8 дБ."""
    peak_ratio_db: float = 8.0
    """Превосходство победителя над вторым местом в группе, дБ."""

    # --- Дебаунсинг ---
    debounce_frames: int = 2
    cooldown_frames: int = 4

    # --- Выбор аналитического кадра ---
    frame_select: str = "best"
    """'best' — искать кадр с максимумом энергии DTMF; 'last' — последний чанк."""
    frame_hop: int = 0
    """Шаг поиска кадра (0 -> N/8)."""
    dc_block: bool = True
    """Вычитать среднее перед анализом (DC микрофона)."""

    # --- Визуализация / отчёт ---
    viz_update_ms: int = 16
    viz_figsize: Tuple[float, float] = (8.0, 6.0)
    viz_dpi: int = 100
    history_length: int = 4096
    fft_bins: int = 1024
    spectrum_db: bool = True
    show_samples: bool = True
    show_two_sided: bool = True
    zoom_inset_ms: float = 10.0  # ← эта строка уже есть, можно оставить
    # ↓ ДОБАВИТЬ:
    window_figsize: Tuple[float, float] = (9.5, 5.5)
    """Размер КАЖДОГО отдельного окна отчёта, дюймы."""
    overview_ms: float = 300.0
    """Окно обзора вокруг кадра на 1-м графике, мс (кадр = 128 мс при N=1024/fs=8000)."""
    zoom_ms: float = 10.0
    """Сколько мс показывать крупным планом на 2-м графике (10 мс = 80 отсчётов)."""
    """Длина врезки на панели Zoom, мс (чтобы отсчёты читались глазами)."""
    report_figsize: Tuple[float, float] = (14.0, 10.0)
    report_dpi: int = 100

    # --- Однократный захват ---
    once_mode: bool = False
    trigger: str = "dtmf"
    capture_timeout: float = 30.0
    context_seconds: float = 1.0
    save_report: bool = False
    report_dir: str = "reports"

    log_level: str = "INFO"

    # --- Предвычисленные cos/sin-матрицы (legacy, для совместимости) ---
    _cos_mat: np.ndarray = field(init=False, repr=False)
    _sin_mat: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        valid_rates = (8000, 11025, 16000, 22050, 32000, 44100, 48000)
        if self.sample_rate not in valid_rates:
            raise ValueError(f"sample_rate must be one of {valid_rates}, got {self.sample_rate}")
        if not (512 <= self.chunk_size <= 4096):
            raise ValueError(f"chunk_size must be 512-4096, got {self.chunk_size}")
        if self.chunk_size & (self.chunk_size - 1):
            raise ValueError(f"chunk_size must be a power of two (2^n), got {self.chunk_size}")
        if self.algorithm not in ("goertzel", "fft"):
            raise ValueError(f"algorithm must be 'goertzel' or 'fft', got {self.algorithm}")
        if self.frame_select not in ("best", "last"):
            raise ValueError(f"frame_select must be 'best' or 'last', got {self.frame_select}")
        if self.frequency_tolerance < 0:
            raise ValueError("frequency_tolerance must be non-negative")
        if self.energy_threshold < 0:
            raise ValueError("energy_threshold must be non-negative")
        if self.max_energy <= 0:
            raise ValueError("max_energy must be positive")
        if self.sample_rate / 2 <= max(self.high_freqs):
            raise ValueError("Найквист fs/2 должен быть выше 1633 Гц")
        cos_mat, sin_mat = self._build_cos_sin_matrices()
        object.__setattr__(self, "_cos_mat", cos_mat)
        object.__setattr__(self, "_sin_mat", sin_mat)

    def _build_cos_sin_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """cos/sin-матрицы (F, N) для РЕАЛЬНЫХ chunk_size и sample_rate."""
        N, fs = self.chunk_size, self.sample_rate
        freqs = np.array(self.all_dtmf_freqs, dtype=np.float64)
        n = np.arange(N, dtype=np.float64)
        angles = 2.0 * np.pi * np.outer(freqs, n) / fs
        return (np.ascontiguousarray(np.cos(angles), dtype=np.float32),
                np.ascontiguousarray(-np.sin(angles), dtype=np.float32))

    @property
    def cos_mat(self) -> np.ndarray:
        return self._cos_mat

    @property
    def sin_mat(self) -> np.ndarray:
        return self._sin_mat

    @cached_property
    def goertzel_k(self) -> Dict[str, int]:
        """k = round(f*N/fs) для всех 8 частот."""
        N, fs = self.chunk_size, self.sample_rate
        return {str(f): int(round(f * N / fs)) for f in self.all_dtmf_freqs}

    @property
    def all_dtmf_freqs(self) -> List[int]:
        return sorted(set(self.low_freqs + self.high_freqs))

    @property
    def frame_ms(self) -> float:
        """Длительность кадра N*T, мс."""
        return 1000.0 * self.chunk_size / self.sample_rate

    @property
    def df(self) -> float:
        """Разрешение по частоте Δf = fs/N = 1/(N*T), Гц."""
        return self.sample_rate / self.chunk_size

    def tolerance_hz(self, f: float) -> float:
        """Допуск частоты в Гц для номинала f."""
        if self.freq_tolerance_pct > 0:
            return float(f) * self.freq_tolerance_pct / 100.0
        return float(self.frequency_tolerance)