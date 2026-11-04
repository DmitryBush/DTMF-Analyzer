"""
Ядро детектирования DTMF-сигналов.

Реализует два алгоритма:
1. Алгоритм Гёрцеля — вычислительно эффективный, O(N) для 16 частот.
2. БПФ (numpy.fft) — более точный, O(N log N), с оконной функцией.

Также содержит класс DTMFDetector для маппинга энергий в символы
с debounce и twist detection.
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
# Алгоритм Гёрцеля
# ---------------------------------------------------------------------------
class GoertzelDecoder(BaseDecoder):
    """
    Декодер DTMF на основе алгоритма Гёрцеля.

    Алгоритм Гёрцеля вычисляет отдельные бины ДПФ для заданных частот.
    Эффективен когда нужно проверить лишь несколько частот (16 для DTMF).
    Сложность: O(N × F), где F=16 — количество целевых частот.

    Пример:
        >>> config = Config()
        >>> decoder = GoertzelDecoder(config)
        >>> energies = decoder.process_frame(audio_data)
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate
        # Предвычисляем коэффициенты для всех 16 частот
        self._coeffs: Dict[str, float] = {}
        self._k_values: Dict[str, int] = {}
        for freq in config.all_dtmf_freqs:
            key: str = str(freq)
            k: int = round(freq * self._N / self._fs)
            omega: float = 2.0 * np.pi * k / self._N
            self._coeffs[key] = 2.0 * np.cos(omega)
            self._k_values[key] = k

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        """
        Вычислить энергию Гёрцеля для всех 16 частот DTMF.

        Args:
            data: Массив сэмплов (mono).

        Returns:
            Словарь {frequency_str: energy}.
        """
        energies: Dict[str, float] = {}
        data_f64: np.ndarray = data.astype(np.float64)

        for freq_str, coeff in self._coeffs.items():
            # Инициализация двух предыдущих отсчётов
            s_prev2: float = 0.0
            s_prev1: float = 0.0

            # Рекуррентное вычисление
            for s in data_f64:
                s_curr: float = s + coeff * s_prev1 - s_prev2
                s_prev2 = s_prev1
                s_prev1 = s_curr

            # Энергия = s_prev1^2 + s_prev2^2 - coeff * s_prev1 * s_prev2
            energy: float = s_prev1 ** 2 + s_prev2 ** 2 - coeff * s_prev1 * s_prev2
            energies[freq_str] = energy

        return energies


# ---------------------------------------------------------------------------
# Векторизованный алгоритм Гёрцеля (для multiprocessing)
# ---------------------------------------------------------------------------
class GoertzelDecoderVectorized(BaseDecoder):
    """
    Векторизованный декодер DTMF на основе алгоритма Гёрцеля.

    Оптимизирован для работы в отдельном процессе (multiprocessing):
    - Все коэффициенты предвычислены как numpy array
    - Рекуррентные вычисления выполняются векторно (16 частот за один шаг)
    - Нет Python-циклов по частотам — только цикл по сэмплам

    Ускорение: ~10-20x по сравнению с GoertzelDecoder
    (512 итерации × векторные операции numpy вместо 512×16 итераций Python)

    Пример:
        >>> config = Config()
        >>> decoder = GoertzelDecoderVectorized(config)
        >>> energies = decoder.process_frame(audio_data)
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate

        # Предвычисляем ВСЕ коэффициенты как numpy array
        freqs: List[int] = config.all_dtmf_freqs
        k_values: np.ndarray = np.array(
            [round(f * self._N / self._fs) for f in freqs], dtype=np.float64
        )
        # coeffs[i] = 2 * cos(2π * k_i / N) — для каждой из 16 частот
        self._coeffs: np.ndarray = 2.0 * np.cos(2.0 * np.pi * k_values / self._N)
        # Ключи для результирующего словаря
        self._freq_keys: List[str] = [str(f) for f in freqs]
        # Количество частот
        self._num_freqs: int = len(freqs)

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        """
        Вычислить энергию Гёрцеля для всех 16 частот DTMF.

        Векторизованная версия: рекуррентное соотношение
            s[n] = coeff * s[n-1] - s[n-2] + x[n]
        выполняется одновременно для всех 16 частот.

        Args:
            data: Массив сэмплов (mono).

        Returns:
            Словарь {frequency_str: energy}.
        """
        data_f64: np.ndarray = data.astype(np.float64)
        N: int = self._N

        # Векторы состояния для всех 16 частот
        s_prev1: np.ndarray = np.zeros(self._num_freqs, dtype=np.float64)
        s_prev2: np.ndarray = np.zeros(self._num_freqs, dtype=np.float64)

        # Основной цикл: итерация по сэмплам, векторные операции по частотам
        for sample in data_f64:
            # s_curr = sample + coeffs * s_prev1 - s_prev2
            # Это векторная операция: 16 частот за один проход
            s_curr: np.ndarray = sample + self._coeffs * s_prev1 - s_prev2
            s_prev2 = s_prev1
            s_prev1 = s_curr

        # Энергия: E = s_prev1² + s_prev2² - coeff * s_prev1 * s_prev2
        energies: np.ndarray = (
                s_prev1 ** 2 + s_prev2 ** 2 - self._coeffs * s_prev1 * s_prev2
        )

        return dict(zip(self._freq_keys, energies))


# ---------------------------------------------------------------------------
# Алгоритм БПФ
# ---------------------------------------------------------------------------
class FFTDecoder(BaseDecoder):
    """
    Декодер DTMF на основе быстрого преобразования Фурье.

    Применяет оконную функцию (Hann) для уменьшения спектральной утечки,
    затем вычисляет РПФ и интерполирует амплитуды на целевых частотах.

    Пример:
        >>> config = Config()
        >>> decoder = FFTDecoder(config)
        >>> spectrum = decoder.process_frame(audio_data)
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        """
        Вычислить амплитуды на целевых частотах DTMF через БПФ.

        Args:
            data: Массив сэмплов (mono).

        Returns:
            Словарь {frequency_str: amplitude}.
        """
        data_f64: np.ndarray = data.astype(np.float64)

        # Применяем оконную функцию Ханна
        window: np.ndarray = np.hanning(len(data_f64))
        windowed: np.ndarray = data_f64 * window

        # Вычисляем РПФ
        fft_result: np.ndarray = np.fft.rfft(windowed)
        magnitudes: np.ndarray = np.abs(fft_result) * 2.0 / len(windowed)

        # Частотные бины
        freqs: np.ndarray = np.fft.rfftfreq(len(windowed), d=1.0 / self._fs)

        energies: Dict[str, float] = {}
        for freq in self._config.all_dtmf_freqs:
            freq_str: str = str(freq)
            # Интерполируем амплитуду на целевой частоте
            amp: float = self._interpolate_magnitude(freqs, magnitudes, freq)
            energies[freq_str] = amp ** 2  # Возвращаем энергию

        return energies

    @staticmethod
    def _interpolate_magnitude(
            freqs: np.ndarray, magnitudes: np.ndarray, target_freq: float
    ) -> float:
        """
        Интерполировать амплитуду на целевой частоте с учётом ближайших бинов.

        Использует квадратичную интерполялизацию для повышения точности
        при «дрожании» частоты микрофона.

        Args:
            freqs: Массив частот бинов БПФ.
            magnitudes: Массив амплитуд бинов.
            target_freq: Целевая частота (например, 697 Гц).

        Returns:
            Интерполированная амплитуда.
        """
        # Находим индекс ближайшего бина
        idx: int = np.argmin(np.abs(freqs - target_freq))

        # Берём три ближайших бина для интерполяции
        if idx == 0:
            idx = 1
        if idx >= len(magnitudes) - 1:
            idx = len(magnitudes) - 2

        m_left: float = magnitudes[idx - 1]
        m_curr: float = magnitudes[idx]
        m_right: float = magnitudes[idx + 1]

        # Квадратичная интерполяция (parabolic)
        # Корректируем позицию пика относительно текущего бина
        alpha: float = 0.5 * (m_left + m_right - m_curr)
        if abs(alpha) < 1e-10:
            return m_curr

        delta: float = 0.5 * (m_right - m_left) / alpha
        amplitude: float = m_curr - 0.25 * (m_left - m_right) * delta

        return max(amplitude, 0.0)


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

    Пример:
        >>> config = Config()
        >>> detector = DTMFDetector(config)
        >>> decoder = GoertzelDecoder(config)
        >>> symbol = detector.detect(decoder, audio_chunk)
        >>> if symbol:
        ...     print(f"Pressed: {symbol}")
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
        self._callback = self._create_default_callback()

    def _create_decoder(self) -> BaseDecoder:
        """Создать декодер в зависимости от конфигурации."""
        if self._config.algorithm == "goertzel":
            decoder: BaseDecoder = GoertzelDecoder(self._config)
            logger.info("Using Goertzel decoder")
        elif self._config.algorithm == "goertzel_vec":
            decoder: BaseDecoder = GoertzelDecoderVectorized(self._config)
            logger.info("Using Goertzel vectorized decoder")
        else:
            decoder = FFTDecoder(self._config)
            logger.info("Using FFT decoder")
        return decoder

    @staticmethod
    def _create_default_callback() -> callable:
        """Создать callback по умолчанию для обнаруженных символов."""

        def default_callback(symbol: str) -> None:
            logger.info("DTMF detected: '%s'", symbol)

        return default_callback

    def set_callback(self, callback: callable) -> None:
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
        """
        # 1. Проверка энергии (отсечение тишины)
        rms: float = AudioCapture.compute_rms(data)
        if rms < self._config.energy_threshold:
            self._reset_debounce()
            return None
        logger.debug("Frame RMS: %.4f, threshold: %.4f", rms, self._config.energy_threshold)

        # 2. Декодирование
        energies: Dict[str, float] = self._decoder.process_frame(data)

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

        # 7. Маппинг в символ
        if (max_low, max_high) not in self._config.symbols:
            self._reset_debounce()
            return None

        symbol: str = self._config.symbols[(max_low, max_high)]

        # 8. Debounce-машина состояний
        return self._process_debounce(symbol)

    def _process_debounce(self, symbol: str) -> Optional[str]:
        """
        Обработка debounce-машины состояний.

        States:
            IDLE → DEBOUNCING (при обнаружении сигнала)
            DEBOUNCING → COOLDOWN (если сигнал N кадров подряд)
            COOLDOWN → IDLE (по таймеру)

        Args:
            symbol: Символ, детектированный в текущем чанке.

        Returns:
            Символ если произошло срабатывание, иначе None.
        """
        if self._state == DebounceState.IDLE:
            # Начинаем отсчёт
            self._state = DebounceState.DEBOUNCING
            self._debounce_count = 1
            self._last_detected = symbol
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
                # Сигнал изменился — сброс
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


# ---------------------------------------------------------------------------
# Фабрика декодеров
# ---------------------------------------------------------------------------
def create_decoder(algorithm: str, config: Config) -> BaseDecoder:
    """
    Фабричная функция для создания декодера.

    Args:
        algorithm: 'goertzel', 'goertzel_vec' или 'fft'.
        config: Объект конфигурации.

    Returns:
        Экземпляр BaseDecoder.

    Raises:
        ValueError: Если алгоритм неизвестен.
    """
    if algorithm == "goertzel":
        return GoertzelDecoder(config)
    elif algorithm == "goertzel_vec":
        return GoertzelDecoderVectorized(config)
    elif algorithm == "fft":
        return FFTDecoder(config)
    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. "
            "Use 'goertzel', 'goertzel_vec' or 'fft'."
        )
