"""
Ядро детектирования DTMF-сигналов.

Алгоритмы:
  1. Гёрцель — O(N×F), F=16. Numba JIT при наличии, иначе векторный NumPy.
  2. БПФ — O(N log N), np.fft.rfft + оконная функция Ханна.

Оптимизации для real-time:
  - Предвычисленные массивы коэффициентов (без словарей в горячем пути)
  - Минимум аллокаций: переиспользование буферов
  - Векторизованный fallback Гёрцеля
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from audio_capture import AudioCapture
from config import Config

logger: logging.Logger = logging.getLogger("dtmf.decoder")

# ---------------------------------------------------------------------------
# Numba JIT — параллельный Гёрцель
# ---------------------------------------------------------------------------
try:
    from numba import njit, prange
    _NUMBA_AVAILABLE: bool = True


    @njit(parallel=True, cache=True, fastmath=True)
    def _goertzel_parallel(
            data: np.ndarray,
            coeffs: np.ndarray,
    ) -> np.ndarray:
        n = len(data)
        f = len(coeffs)
        energies = np.empty(f, dtype=np.float64)
        for i in prange(f):
            s_prev2 = 0.0
            s_prev1 = 0.0
            coeff = coeffs[i]
            for j in range(n):
                s_curr = data[j] + coeff * s_prev1 - s_prev2
                s_prev2 = s_prev1
                s_prev1 = s_curr
            energies[i] = s_prev1 * s_prev1 + s_prev2 * s_prev2 - coeff * s_prev1 * s_prev2
        return energies

except ImportError:
    _NUMBA_AVAILABLE = False
    _goertzel_parallel = None


# ---------------------------------------------------------------------------
# Базовый класс декодера
# ---------------------------------------------------------------------------
class BaseDecoder(ABC):
    @abstractmethod
    def process_frame(self, data: np.ndarray) -> np.ndarray:
        """
        Обработать фрейм и вернуть энергии для 8 частот DTMF.

        Returns:
            Массив энергий (8,), порядок = config.all_dtmf_freqs.
        """


# ---------------------------------------------------------------------------
# Гёрцель
# ---------------------------------------------------------------------------
class GoertzelDecoder(BaseDecoder):
    """
    Декодер на алгоритме Гёрцеля.
    Numba JIT при наличии, иначе векторизованный NumPy fallback.
    """

    def __init__(self, config: Config) -> None:
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate
        self._all_freqs: List[int] = config.all_dtmf_freqs
        self._n_freqs: int = len(self._all_freqs)

        # Предвычисление коэффициентов
        self._coeffs_arr = np.zeros(self._n_freqs, dtype=np.float64)
        for i, freq in enumerate(self._all_freqs):
            k = round(freq * self._N / self._fs)
            omega = 2.0 * np.pi * k / self._N
            self._coeffs_arr[i] = 2.0 * np.cos(omega)

        self._use_numba: bool = _NUMBA_AVAILABLE and _goertzel_parallel is not None

        # Для векторизованного fallback: precompute
        if not self._use_numba:
            # Матрица (F, N) для векторного Гёрцеля
            self._cos_matrix = np.cos(
                2.0 * np.pi * np.outer(
                    np.array([round(f * self._N / self._fs) for f in self._all_freqs], dtype=np.float64),
                    np.arange(self._N, dtype=np.float64) / self._N,
                )
            )  # shape: (F, N)
            self._sin_matrix = np.sin(
                2.0 * np.pi * np.outer(
                    np.array([round(f * self._N / self._fs) for f in self._all_freqs], dtype=np.float64),
                    np.arange(self._N, dtype=np.float64) / self._N,
                )
            )

        mode = "Numba JIT" if self._use_numba else "vectorized NumPy"
        logger.info("GoertzelDecoder: %s", mode)

    def process_frame(self, data: np.ndarray) -> np.ndarray:
        data_f64 = np.ascontiguousarray(data, dtype=np.float64)

        if self._use_numba:
            return _goertzel_parallel(data_f64, self._coeffs_arr)

        # Векторизованный fallback через DFT-матрицу (один matmul)
        real_part = self._cos_matrix @ data_f64
        imag_part = self._sin_matrix @ data_f64
        return real_part ** 2 + imag_part ** 2


# ---------------------------------------------------------------------------
# БПФ
# ---------------------------------------------------------------------------
class FFTDecoder(BaseDecoder):
    """Декодер на БПФ с оконной функцией Ханна."""

    def __init__(self, config: Config) -> None:
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate

        # Оконная функция — предвычислена
        self._window: np.ndarray = np.hanning(self._N)
        self._window_energy: float = float(np.sum(self._window ** 2))

        # Индексы бинов для целевых частот
        freq_bins = np.fft.rfftfreq(self._N, d=1.0 / self._fs)
        target_freqs = np.array(config.all_dtmf_freqs, dtype=np.float64)
        self._freq_indices = np.array([
            int(np.argmin(np.abs(freq_bins - f))) for f in target_freqs
        ], dtype=np.intp)

        # Предвычисленный буфер (избегаем аллокаций)
        self._buffer = np.empty(self._N, dtype=np.float64)

        logger.info("FFTDecoder: precomputed %d freq indices", len(self._freq_indices))

    def process_frame(self, data: np.ndarray) -> np.ndarray:
        n = min(len(data), self._N)

        # Копируем в предвыделенный буфер
        np.copyto(self._buffer[:n], data[:n], casting="unsafe")
        if n < self._N:
            self._buffer[n:] = 0.0

        # Окно + БПФ
        windowed = self._buffer * self._window
        fft_result = np.fft.rfft(windowed)
        magnitudes = (np.abs(fft_result) ** 2) / self._window_energy

        return magnitudes[self._freq_indices].copy()


# ---------------------------------------------------------------------------
# Состояние дебаунсинга
# ---------------------------------------------------------------------------
class DebounceState(Enum):
    IDLE = "idle"
    DEBOUNCING = "debouncing"
    COOLDOWN = "cooldown"


# ---------------------------------------------------------------------------
# Детектор DTMF
# ---------------------------------------------------------------------------
class DTMFDetector:
    """
    Детектор нажатий DTMF-кнопок.

    Оптимизации:
      - last_energies — кэш для визуализации
      - Массивы вместо словарей в горячем пути
      - Предвычисленный маппинг (low_idx, high_idx) → symbol
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._decoder: BaseDecoder = self._create_decoder()
        self._state: DebounceState = DebounceState.IDLE
        self._debounce_count: int = 0
        self._cooldown_count: int = 0
        self._last_detected: Optional[str] = None
        self._last_energies: Dict[str, float] = {}
        self._last_rms: float = 0.0

        # Предвычисленные структуры для быстрого маппинга
        self._all_freqs = config.all_dtmf_freqs
        self._low_freqs = config.low_freqs
        self._high_freqs = config.high_freqs
        self._n_low = len(self._low_freqs)
        self._n_high = len(self._high_freqs)

        # Индексы низких/высоких частот в общем массиве
        self._low_indices = np.array(
            [self._all_freqs.index(f) for f in self._low_freqs], dtype=np.intp
        )
        self._high_indices = np.array(
            [self._all_freqs.index(f) for f in self._high_freqs], dtype=np.intp
        )

        # Маппинг (low_freq, high_freq) → symbol
        self._symbol_map = config.symbols

        self._callback = self._create_default_callback()

    def _create_decoder(self) -> BaseDecoder:
        if self._config.algorithm == "goertzel":
            decoder = GoertzelDecoder(self._config)
        else:
            decoder = FFTDecoder(self._config)
        return decoder

    @staticmethod
    def _create_default_callback():
        def default_callback(symbol: str) -> None:
            logger.info("DTMF detected: '%s'", symbol)

        return default_callback

    def set_callback(self, callback) -> None:
        self._callback = callback

    def detect(self, data: np.ndarray) -> Optional[str]:
        """
        Определить нажатую кнопку DTMF.

        Returns:
            Символ или None.
        """
        # 1. RMS — отсечение тишины
        rms = AudioCapture.compute_rms(data)
        self._last_rms = rms
        if rms < self._config.energy_threshold:
            self._reset_debounce()
            return None

        # 2. Декодирование → массив энергий (8,)
        energies_arr = self._decoder.process_frame(data)

        # Кэш для визуализации (словарь — только здесь, один раз за фрейм)
        self._last_energies = {
            str(f): float(energies_arr[i])
            for i, f in enumerate(self._all_freqs)
        }

        # 3. Проверка перегрузки
        max_energy_val = float(np.max(energies_arr))
        if max_energy_val > self._config.max_energy:
            self._reset_debounce()
            return None

        # 4. Поиск максимумов в группах (векторизованно)
        low_energies = energies_arr[self._low_indices]
        high_energies = energies_arr[self._high_indices]

        max_low_idx = int(np.argmax(low_energies))
        max_high_idx = int(np.argmax(high_energies))

        max_low_energy = float(low_energies[max_low_idx])
        max_high_energy = float(high_energies[max_high_idx])

        max_low_freq = self._low_freqs[max_low_idx]
        max_high_freq = self._high_freqs[max_high_idx]

        # 5. Вторые максимумы для проверки отношения пиков
        low_energies_copy = low_energies.copy()
        low_energies_copy[max_low_idx] = -1.0
        second_low_energy = float(np.max(low_energies_copy))

        high_energies_copy = high_energies.copy()
        high_energies_copy[max_high_idx] = -1.0
        second_high_energy = float(np.max(high_energies_copy))

        # 6. Twist detection
        if max_high_energy > 1e-10:
            twist_db = 10.0 * np.log10(max_low_energy / max_high_energy)
        else:
            twist_db = 0.0

        if twist_db < self._config.twist_min or twist_db > self._config.twist_max:
            self._reset_debounce()
            return None

        # 7. Отношение пиков
        if second_low_energy > 1e-10:
            low_peak_ratio = 10.0 * np.log10(max_low_energy / second_low_energy)
        else:
            low_peak_ratio = 999.0

        if second_high_energy > 1e-10:
            high_peak_ratio = 10.0 * np.log10(max_high_energy / second_high_energy)
        else:
            high_peak_ratio = 999.0

        if low_peak_ratio < self._config.peak_ratio_db or high_peak_ratio < self._config.peak_ratio_db:
            self._reset_debounce()
            return None

        # 8. Маппинг
        symbol = self._symbol_map.get((max_low_freq, max_high_freq))
        if symbol is None:
            self._reset_debounce()
            return None

        # 9. Debounce
        return self._process_debounce(symbol)

    def _process_debounce(self, symbol: str) -> Optional[str]:
        if self._state == DebounceState.IDLE:
            self._state = DebounceState.DEBOUNCING
            self._debounce_count = 1
            self._last_detected = symbol
            return None

        if self._state == DebounceState.DEBOUNCING:
            if symbol == self._last_detected:
                self._debounce_count += 1
                if self._debounce_count >= self._config.debounce_frames:
                    self._state = DebounceState.COOLDOWN
                    self._cooldown_count = 0
                    self._callback(symbol)
                    return symbol
            else:
                self._state = DebounceState.IDLE
                self._debounce_count = 0
                self._last_detected = symbol
            return None

        if self._state == DebounceState.COOLDOWN:
            self._cooldown_count += 1
            if self._cooldown_count >= self._config.cooldown_frames:
                self._state = DebounceState.IDLE
                self._debounce_count = 0
                self._cooldown_count = 0
        return None

    def _reset_debounce(self) -> None:
        self._state = DebounceState.IDLE
        self._debounce_count = 0
        self._cooldown_count = 0

    @property
    def state(self) -> DebounceState:
        return self._state

    @property
    def last_detected(self) -> Optional[str]:
        return self._last_detected

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def last_energies(self) -> Dict[str, float]:
        return self._last_energies


# ---------------------------------------------------------------------------
# Фабрика
# ---------------------------------------------------------------------------
def create_decoder(algorithm: str, config: Config) -> BaseDecoder:
    if algorithm == "goertzel":
        return GoertzelDecoder(config)
    elif algorithm == "fft":
        return FFTDecoder(config)
    raise ValueError(f"Unknown algorithm: {algorithm}")
