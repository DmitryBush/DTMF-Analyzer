"""
Ядро детектирования DTMF-сигналов.

Реализует два алгоритма:
1. Алгоритм Гёрцеля — вычислительно эффективный, O(N) для 16 частот.
   Оптимизирован с Numba JIT для C-скорости.
2. БПФ (numpy.fft) — более точный, O(N log N), с оконной функцией.
   Оптимизирован векторизацией через np.searchsorted.

Также содержит класс DTMFDetector для маппинга энергий в символы
с debounce и twist detection.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.decoder")

# ---------------------------------------------------------------------------
# Numba JIT — оптимизированный параллельный Гёрцель
# ---------------------------------------------------------------------------
try:
    from numba import njit, prange

    _NUMBA_AVAILABLE: bool = True


    @njit(parallel=True, cache=True)
    def _goertzel_parallel(
            data: np.ndarray,
            coeffs: np.ndarray,
    ) -> np.ndarray:
        """Параллельное вычисление энергий Гёрцеля для всех 16 частот.

        Args:
            data: Массив сэмплов (float64, shape=(N,)).
            coeffs: Коэффициенты Гёрцеля (float64, shape=(F,)), F=16.

        Returns:
            Массив энергий (float64, shape=(F,)).
        """
        n = len(data)
        f = len(coeffs)
        energies = np.empty(f, dtype=np.float32)
        for i in prange(f):  # ← параллельно по частотам
            s_prev2 = 0.0
            s_prev1 = 0.0
            coeff = coeffs[i]
            for j in range(n):  # ← C-скорость через JIT
                s = data[j]
                s_curr = s + coeff * s_prev1 - s_prev2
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
    """Абстрактный базовый класс для DTMF-декодеров."""

    @abstractmethod
    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        """
        Обработать аудио-фрейм и вернуть энергии для всех 16 частот DTMF.

        Args:
            data: Массив сэмплов (mono, float64).

        Returns:
            Словарь {частота_строка: энергия}.
        """


# ---------------------------------------------------------------------------
# Алгоритм Гёрцеля — Numba JIT
# ---------------------------------------------------------------------------
class GoertzelDecoder(BaseDecoder):
    """
    Декодер DTMF на основе точечного произведения (sparse DFT).

    Эквивалентен алгоритму Гёрцеля по результату: |X_k|² для каждой
    целевой частоты k. Реализован через предвычисленные cos/sin-матрицы
    и одно матричное умножение на кадр — BLAS на C-уровне.

    Не требует numba. Сложность: O(F × N) арифметики в BLAS,
    F=8, N=1024 → 8192 умножений-сложений на кадр.
    """

    def __init__(self, config: Config) -> None:
        self._config: Config = config
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate
        self._all_freqs: List[int] = config.all_dtmf_freqs
        self._n_freqs: int = len(self._all_freqs)
        self._freq_keys: List[str] = [str(f) for f in self._all_freqs]

        # Предвычисляем cos/sin-матрицы (F, N) один раз при старте.
        # X_k = sum(x[n] * exp(-j*2π*k*n/N))
        # real = sum(x[n]*cos(2π*k*n/N)),  imag = -sum(x[n]*sin(2π*k*n/N))
        freqs = np.array(self._all_freqs, dtype=np.float32)
        n = np.arange(self._N, dtype=np.float32)
        angles = 2.0 * np.pi * np.outer(freqs, n) / self._fs  # (F, N) — точные частоты

        # ascontiguousarray — обязательно для быстрого BLAS-пути
        self._cos_mat: np.ndarray = np.ascontiguousarray(np.cos(angles))
        self._sin_mat: np.ndarray = np.ascontiguousarray(-np.sin(angles))

        logger.info(
            "GoertzelDecoder: matrix-based (BLAS), F=%d, N=%d, "
            "mem=%.1f KB",
            self._n_freqs, self._N,
            (self._cos_mat.nbytes + self._sin_mat.nbytes) / 1024,
        )

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        # Приводим к float64 один раз (BLAS ждёт float64)
        if data.dtype != np.float32:
            data = data.astype(np.float32, copy=False)

        real = self._cos_mat @ data  # (F,)
        imag = self._sin_mat @ data  # (F,)
        energies = real * real + imag * imag

        return {key: float(energies[i]) for i, key in enumerate(self._freq_keys)}

    @staticmethod
    def _goertzel_numpy(
            data: np.ndarray,
            coeffs: np.ndarray,
    ) -> np.ndarray:
        """Fallback: vectorized Goertzel через NumPy convolution."""
        n = len(data)
        f = len(coeffs)
        energies = np.empty(f, dtype=np.float32)

        for i in range(f):
            coeff = coeffs[i]
            # Рекуррентная формула Гёрцеля, векторизованная через accumulate
            # s[n] = coeff * s[n-1] - s[n-2] + x[n]
            # Используем итеративный подход, но с NumPy массивами
            s_prev2 = 0.0
            s_prev1 = 0.0
            # Векторизуем через scan-подобный подход
            s = np.zeros(n + 2, dtype=np.float32)
            s[0] = 0.0
            s[1] = 0.0
            for j in range(n):
                s[j + 2] = coeff * s[j + 1] - s[j] + data[j]
            s_prev1 = s[n + 1]
            s_prev2 = s[n]
            energies[i] = s_prev1 * s_prev1 + s_prev2 * s_prev2 - coeff * s_prev1 * s_prev2

        return energies


# ---------------------------------------------------------------------------
# Алгоритм БПФ — векторизованный
# ---------------------------------------------------------------------------
class FFTDecoder(BaseDecoder):
    """
    Декодер DTMF на основе быстрого преобразования Фурье.

    Оптимизирован:
    - np.searchsorted вместо np.argmin для бинарного поиска (O(log N) вместо O(N))
    - Векторизованная квадратичная интерполяция на всех 8 частотах одновременно
    - Предвычисление self._freq_indices и self._freq_bins в __init__
    - np.hann вместо устаревшего np.hanning

    Пример:
        config = Config()
        decoder = FFTDecoder(config)
        spectrum = decoder.process_frame(audio_data)  # audio_data — np.ndarray
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate
        self._window: np.ndarray = np.hanning(self._N).astype(np.float32)

        # Предвычисление: индексы бинов для всех 8 частот DTMF
        self._freq_bins: np.ndarray = np.fft.rfftfreq(self._N, d=1.0 / self._fs)
        target_freqs: np.ndarray = np.array(config.all_dtmf_freqs, dtype=np.float32)
        # Находим ближайший бин для каждой целевой частоты
        # searchsorted даёт индекс вставки, корректируем на ближайший бин
        insert_idx = np.searchsorted(self._freq_bins, target_freqs)
        # Корректировка: если вставка в начало, берём 1; если в конец, берём N-2
        insert_idx = np.clip(insert_idx, 1, len(self._freq_bins) - 1)
        # Для каждой частоты выбираем ближайший из insert_idx и insert_idx-1
        # (searchsorted может вернуть индекс правого бина, а нужен ближайший)
        self._freq_indices: np.ndarray = np.zeros(len(target_freqs), dtype=np.intp)
        for i, tf in enumerate(target_freqs):
            idx_right = insert_idx[i]
            idx_left = idx_right - 1
            # Выбираем бин, ближайший к целевой частоте
            if idx_left >= 0 and abs(self._freq_bins[idx_left] - tf) < abs(self._freq_bins[idx_right] - tf):
                self._freq_indices[i] = idx_left
            else:
                self._freq_indices[i] = idx_right
        # Корректировка границ для интерполяции (нужны соседи)
        self._freq_indices = np.clip(self._freq_indices, 1, len(self._freq_bins) - 2)

        logger.info("FFTDecoder: precomputed %d freq indices", len(self._freq_indices))

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        """
        Вычислить амплитуды на целевых частотах DTMF через БПФ.

        Args:
            data: Массив сэмплов (mono).

        Returns:
            Словарь {frequency_str: energy}.
        """
        data_f64: np.ndarray = data.astype(np.float32)

        # Применяем оконную функцию Ханна
        # np.hann доступен в numpy >= 1.10, но в некоторых сборках только np.hanning
        window: np.ndarray = np.hanning(len(data_f64))
        windowed: np.ndarray = data_f64 * window

        # Вычисляем РПФ
        fft_result: np.ndarray = np.fft.rfft(windowed)
        # Нормализация: |X[k]|² / Σw²[n] — энергия, нормализованная по окну
        # Это даёт значения, сопоставимые с энергией Гёрцеля
        window_energy: float = np.sum(window ** 2)
        magnitudes: np.ndarray = (np.abs(fft_result) ** 2) / window_energy

        # Берём энергию ближайшего бина (интерполяция не нужна для DTMF)
        # Параллельная интерполяция ломается на асимметричных пиках
        idx = self._freq_indices
        energies_arr = magnitudes[idx].copy()

        # Маппинг в словарь
        energies: Dict[str, float] = {}
        for i, freq in enumerate(self._config.all_dtmf_freqs):
            energies[str(freq)] = float(energies_arr[i])

        return energies


# ---------------------------------------------------------------------------
# Состояние дебаунсинга
# ---------------------------------------------------------------------------
class DebounceState(Enum):
    """Состояния машины дебаунсинга."""

    IDLE = "idle"
    DEBOUNCING = "debouncing"
    COOLDOWN = "cooldown"


# ---------------------------------------------------------------------------
# Детектор DTMF
# ---------------------------------------------------------------------------
class DTMFDetector:
    """
    Детектор нажатий DTMF-кнопок.

    Комбинирует декодер (Гёрцель/БПФ) с:
    - Проверкой энергии сигнала (RMS threshold)
    - Twist detection (соотношение двух тонов)
    - Проверкой отношения пиков (≥10 дБ)
    - Timer-based debounce (защита от множественных срабатываний)

    Оптимизации:
    - last_energies — кэш последних энергий для визуализации (без пересчёта)
    - reverse_symbols — предвычисленный reverse-маппинг для speed
    - last_rms — последнее вычисленное RMS значение

    Пример:
        config = Config()
        detector = DTMFDetector(config)
        symbol = detector.detect(audio_chunk)   # audio_chunk — np.ndarray float64
        if symbol:
            print(f"Pressed: {symbol}")
        energies = detector.last_energies       # для визуализации
        rms = detector.last_rms
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._decoder: BaseDecoder = self._create_decoder()
        self._state: DebounceState = DebounceState.IDLE
        self._debounce_count: int = 0
        self._cooldown_count: int = 0
        self._last_detected: Optional[str] = None

        # Кэш последних энергий (чтобы не пересчитывать для визуализации)
        self._last_energies: Dict[str, float] = {}
        # Последнее вычисленное RMS (не нужно вычислять повторно)
        self._last_rms: float = 0.0
        # Метаданные последнего кадра для однократного захвата
        self._last_meta: Dict = {}

        # Предвычисленный reverse-маппинг: {symbol: (low_freq, high_freq)}
        self._reverse_symbols: Dict[str, Tuple[int, int]] = {}
        for (low, high), sym in config.symbols.items():
            self._reverse_symbols[sym] = (low, high)

        self._callback = self._create_default_callback()

    def _create_decoder(self) -> BaseDecoder:
        """Создать декодер в зависимости от конфигурации."""
        if self._config.algorithm == "goertzel":
            decoder: BaseDecoder = GoertzelDecoder(self._config)
            logger.info("Using Goertzel decoder")
        else:
            decoder = FFTDecoder(self._config)
            logger.info("Using FFT decoder")
        return decoder

    @staticmethod
    def _create_default_callback() -> "callable":
        """Создать callback по умолчанию для обнаруженных символов."""

        def default_callback(symbol: str) -> None:
            logger.info("DTMF detected: '%s'", symbol)

        return default_callback

    def set_callback(self, callback: "callable") -> None:
        """
        Установить callback-функцию для обнаруженных символов.

        Args:
            callback: Функция, вызываемая при обнаружении символа.
                      Принимает один аргумент — строку символа.
        """
        self._callback = callback

    def detect(self, data: np.ndarray) -> Optional[str]:
        """
        Определить нажатую кнопку DTMF в аудио-чанке.

        Алгоритм:
        1. Проверка энергии (отсечение тишины)
        2. Вызов декодера для получения энергий
        3. Twist detection (соотношение двух тонов)
        4. Проверка отношения пиков
        5. Debounce-машина состояний

        Args:
            data: Аудио-чанк (mono, float64).

        Returns:
            Символ нажатой кнопки или None.
            RMS сохраняется в свойство last_rms.
        """
        # 1. Проверка энергии (отсечение тишины) — ОДИН РАЗ
        data64 = data if data.dtype == np.float32 else data.astype(np.float32, copy=False)
        rms: float = float(np.sqrt(np.mean(data64 * data64)))
        self._last_rms = rms
        if rms < self._config.energy_threshold:
            self._reset_debounce()
            return None
        logger.debug("Frame RMS: %.4f, threshold: %.4f", rms, self._config.energy_threshold)

        # 2. Декодирование
        energies: Dict[str, float] = self._decoder.process_frame(data)
        # Сохраняем кэш для визуализации
        self._last_energies = energies

        # 3. Проверка на перегрузку микрофона
        max_energy_val: float = max(energies.values()) if energies else 0.0
        if max_energy_val > self._config.max_energy:
            self._reset_debounce()
            return None

        # 4. Поиск максимальных энергий в каждой группе
        low_freqs: List[int] = self._config.low_freqs
        high_freqs: List[int] = self._config.high_freqs

        max_low: int = 0
        max_low_energy: float = 0.0
        second_low_energy: float = 0.0
        for freq in low_freqs:
            key: str = str(freq)
            energy: float = energies.get(key, 0.0)
            if energy > max_low_energy:
                second_low_energy = max_low_energy
                max_low_energy = energy
                max_low = freq
            elif energy > second_low_energy:
                second_low_energy = energy

        max_high: int = 0
        max_high_energy: float = 0.0
        second_high_energy: float = 0.0
        for freq in high_freqs:
            key: str = str(freq)
            energy = energies.get(key, 0.0)
            if energy > max_high_energy:
                second_high_energy = max_high_energy
                max_high_energy = energy
                max_high = freq
            elif energy > second_high_energy:
                second_high_energy = energy

        # 5. Twist detection — соотношение энергий двух тонов
        twist_db: float = 10.0 * np.log10(max_low_energy / max_high_energy) if max_high_energy > 1e-10 else 0.0
        if twist_db < self._config.twist_min or twist_db > self._config.twist_max:
            self._reset_debounce()
            return None

        # 6. Проверка отношения пиков (победитель >> второе место)
        low_peak_ratio: float = 10.0 * np.log10(
            max_low_energy / second_low_energy) if second_low_energy > 1e-10 else 999.0
        high_peak_ratio: float = 10.0 * np.log10(
            max_high_energy / second_high_energy) if second_high_energy > 1e-10 else 999.0
        if low_peak_ratio < self._config.peak_ratio_db or high_peak_ratio < self._config.peak_ratio_db:
            self._reset_debounce()
            return None

        # 7. Маппинг в символ (используем предвычисленный reverse-маппинг)
        if (max_low, max_high) not in self._config.symbols:
            self._reset_debounce()
            return None

        symbol: str = self._config.symbols[(max_low, max_high)]

        # 8. Debounce-машина состояний
        result = self._process_debounce(symbol)

        # Заполняем метаданные последнего кадра
        self._last_meta = {
            "symbol": result,
            "rms": rms,
            "energies": energies,
            "low_freq": max_low,
            "high_freq": max_high,
            "twist_db": twist_db,
            "margin_db": min(low_peak_ratio, high_peak_ratio),
            "peak_bins": [max_low, max_high],
        }
        return result

    def _process_debounce(self, symbol: str) -> Optional[str]:
        """
        Обработка debounce-машины состояний.
        """
        if self._state == DebounceState.IDLE:
            self._state = DebounceState.DEBOUNCING
            self._debounce_count = 1
            self._last_detected = symbol
            if self._debounce_count >= self._config.debounce_frames:
                self._state = DebounceState.COOLDOWN
                self._cooldown_count = 0
                self._callback(symbol)
                return symbol
            return None

        if self._state == DebounceState.DEBOUNCING:
            if symbol == self._last_detected:
                self._debounce_count += 1
                if self._debounce_count >= self._config.debounce_frames:
                    # Срабатывание!
                    self._state = DebounceState.COOLDOWN
                    self._cooldown_count = 0
                    self._callback(symbol)
                    return symbol
            else:
                # Сигнал сменился на другой — сразу считаем его 1-м кадром (не теряем!)
                self._debounce_count = 1
                self._last_detected = symbol
            return None

        if self._state == DebounceState.COOLDOWN:
            if symbol == self._last_detected:
                # Тот же самый тон всё ещё звучит — продлеваем ожидание его конца
                self._cooldown_count = 0
                return None
            else:
                # Без паузы начался другой тон — сразу начинаем его дебаунс
                self._state = DebounceState.DEBOUNCING
                self._debounce_count = 1
                self._last_detected = symbol
                return None

        return None

    def _reset_debounce(self) -> None:
        """Сбросить debounce-машину при тишине или шуме."""
        if self._state == DebounceState.COOLDOWN:
            self._cooldown_count += 1
            if self._cooldown_count >= self._config.cooldown_frames:
                self._state = DebounceState.IDLE
                self._debounce_count = 0
                self._cooldown_count = 0
                self._last_detected = None
        else:
            self._state = DebounceState.IDLE
            self._debounce_count = 0
            self._cooldown_count = 0

    def _reset_debounce(self) -> None:
        """Сбросить debounce-машину в состояние IDLE."""
        self._state = DebounceState.IDLE
        self._debounce_count = 0
        self._cooldown_count = 0

    @property
    def state(self) -> DebounceState:
        """Текущее состояние debounce-машины."""
        return self._state

    @property
    def last_detected(self) -> Optional[str]:
        """Последний детектированный символ."""
        return self._last_detected

    @property
    def last_rms(self) -> float:
        """Последнее вычисленное RMS значение."""
        return self._last_rms

    @property
    def last_energies(self) -> Dict[str, float]:
        """Последние вычисленные энергии (кэш для визуализации)."""
        return self._last_energies

    @property
    def reverse_symbols(self) -> Dict[str, Tuple[int, int]]:
        """Предвычисленный reverse-маппинг: symbol → (low_freq, high_freq)."""
        return self._reverse_symbols

    @property
    def last_meta(self) -> Dict:
        """
        Метаданные последнего обработанного кадра.

        Содержит:
            symbol: обнаруженный символ или None
            rms: RMS значение кадра
            energies: энергии всех 16 частот
            low_freq: частота победителя низкой группы (Гц)
            high_freq: частота победителя высокой группы (Гц)
            twist_db: разница энергий двух тонов (дБ)
            margin_db: превышение победителя над вторым местом (дБ)
            peak_bins: индексы бинов победителей
        """
        return self._last_meta

    def get_spectrum(
            self, frame: np.ndarray
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Вычислить однополосный амплитудный спектр кадра.

        Использует РПФ (rfft) с оконной функцией Ханна и нормализацию
        в децибелах относительно единицы.

        Args:
            frame: Аудио-кадр (mono, float32/float64).

        Returns:
            Кортеж (freqs, mag_db), где:
                freqs — массив частот (Гц), len == N//2+1
                mag_db — спектр в дБ, len == N//2+1
        """
        N: int = len(frame)
        data: np.ndarray = frame.astype(np.float64, copy=False)
        window: np.ndarray = np.hanning(N)
        windowed: np.ndarray = data * window
        X: np.ndarray = np.fft.rfft(windowed)
        freqs: np.ndarray = np.fft.rfftfreq(N, d=1.0 / self._config.sample_rate)
        # Нормализация: |X|/(N/2), защита от log(0)
        mag: np.ndarray = np.abs(X) / (N / 2.0 + 1e-12)
        mag_db: np.ndarray = 20.0 * np.log10(mag + 1e-12)
        return freqs, mag_db


# ---------------------------------------------------------------------------
# Фабрика декодеров
# ---------------------------------------------------------------------------
def create_decoder(algorithm: str, config: Config) -> BaseDecoder:
    """
    Фабричная функция для создания декодера.

    Args:
        algorithm: 'goertzel' или 'fft'.
        config: Объект конфигурация.

    Returns:
        Экземпляр BaseDecoder.

    Raises:
        ValueError: Если алгоритм неизвестен.
    """
    if algorithm == "goertzel":
        return GoertzelDecoder(config)
    elif algorithm == "fft":
        return FFTDecoder(config)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Use 'goertzel' or 'fft'.")
