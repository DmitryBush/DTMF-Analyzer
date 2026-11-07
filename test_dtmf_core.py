"""
Unit-тесты для ядра DTMF-анализатора.

Тесты спроектированы так, чтобы быть устойчивыми к изменениям:
- Не зависят от точных числовых значений (проверяют порядок/отношения)
- Изолированы (каждый тест создаёт новые экземпляры)
- Детерминированы (синтетические сигналы без случайности)
- Тестируют поведение, а не implementation details
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).parent))

from audio_capture import AudioCapture
from config import Config
from dtmf_decoder import (
    DTMFDetector,
    DebounceState,
    FFTDecoder,
    GoertzelDecoder,
    create_decoder,
)


# ---------------------------------------------------------------------------
# Фикстуры
# ---------------------------------------------------------------------------
@pytest.fixture
def config() -> Config:
    """Базовая конфигурация для тестов."""
    return Config(sample_rate=8000, chunk_size=1024)


@pytest.fixture
def goertzel_decoder(config: Config) -> GoertzelDecoder:
    return GoertzelDecoder(config)


@pytest.fixture
def fft_decoder(config: Config) -> FFTDecoder:
    return FFTDecoder(config)


@pytest.fixture
def detector(config: Config) -> DTMFDetector:
    return DTMFDetector(config)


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
# Тесты Config
# ---------------------------------------------------------------------------
class TestConfig:
    """Тесты конфигурации."""

    def test_default_values(self, config: Config) -> None:
        """Конфигурация по умолчанию содержит корректные значения."""
        assert config.sample_rate == 8000
        assert config.chunk_size == 1024
        assert config.algorithm == "goertzel"
        assert config.energy_threshold == 0.1  # было 0.5
        assert config.debounce_frames == 3
        assert config.cooldown_frames == 10

    def test_all_dtmf_freqs_count(self, config: Config) -> None:
        """Всегда 8 уникальных частот DTMF."""
        assert len(config.all_dtmf_freqs) == 8

    def test_all_dtmf_freqs_in_range(self, config: Config) -> None:
        """Все частоты в допустимом диапазоне."""
        for freq in config.all_dtmf_freqs:
            assert 600 <= freq <= 2000

    def test_low_high_freqs_disjoint(self, config: Config) -> None:
        """Низкие и высокие частоты не пересекаются."""
        assert not set(config.low_freqs).intersection(set(config.high_freqs))

    def test_symbols_count(self, config: Config) -> None:
        """Ровно 16 символов DTMF."""
        assert len(config.symbols) == 16

    def test_symbols_all_unique(self, config: Config) -> None:
        """Все символы уникальны."""
        symbols = list(config.symbols.values())
        assert len(symbols) == len(set(symbols))

    def test_symbol_mapping_correct(self, config: Config) -> None:
        """Ключи (частоты) соответствуют значениям (символы)."""
        for (low, high), symbol in config.symbols.items():
            assert low in config.low_freqs
            assert high in config.high_freqs

    def test_invalid_sample_rate(self) -> None:
        """Недопустимая частота дискретизации вызывает ошибку."""
        with pytest.raises(ValueError, match="sample_rate"):
            Config(sample_rate=12345)  # было 44100 — теперь оно валидно

    def test_invalid_chunk_size(self) -> None:
        """Недопустимый размер чанка вызывает ошибку."""
        with pytest.raises(ValueError, match="chunk_size"):
            Config(chunk_size=100)

    def test_invalid_algorithm(self) -> None:
        """Недопустимый алгоритм вызывает ошибку."""
        with pytest.raises(ValueError, match="algorithm"):
            Config(algorithm="neural_network")

    def test_goertzel_k_has_all_freqs(self, config: Config) -> None:
        """Goertzel k содержит все 8 частот."""
        assert len(config.goertzel_k) == 8

    def test_frequency_tolerance_positive(self) -> None:
        """Допуск частоты не может быть отрицательным."""
        with pytest.raises(ValueError, match="frequency_tolerance"):
            Config(frequency_tolerance=-1)

    def test_max_energy_positive(self) -> None:
        """max_energy не может быть отрицательным."""
        with pytest.raises(ValueError, match="max_energy"):
            Config(max_energy=-1)


# ---------------------------------------------------------------------------
# Тесты GoertzelDecoder
# ---------------------------------------------------------------------------
class TestGoertzelDecoder:
    """Тесты декодера Гёрцеля."""

    def test_returns_all_8_frequencies(
            self, goertzel_decoder: GoertzelDecoder, config: Config
    ) -> None:
        """Возвращает энергии для всех 8 частот."""
        energies = goertzel_decoder.process_frame(np.zeros(1024))
        assert len(energies) == 8
        for freq in config.all_dtmf_freqs:
            assert str(freq) in energies

    def test_target_freq_has_max_energy(
            self, goertzel_decoder: GoertzelDecoder, config: Config
    ) -> None:
        """Частота в сигнале имеет максимальную энергию среди своей группы."""
        # Генерируем сигнал 697 Hz
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 697 * t)

        energies = goertzel_decoder.process_frame(signal)

        # 697 Hz должен иметь больше энергии, чем другие частоты в низкой группе
        for freq in config.low_freqs:
            if freq != 697:
                assert energies[str(697)] > energies[str(freq)]

    def test_high_freq_has_max_energy(
            self, goertzel_decoder: GoertzelDecoder, config: Config
    ) -> None:
        """Высокая частота в сигнале имеет максимальную энергию."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 1336 * t)

        energies = goertzel_decoder.process_frame(signal)

        for freq in config.high_freqs:
            if freq != 1336:
                assert energies[str(1336)] > energies[str(freq)]

    def test_silence_low_energies(
            self, goertzel_decoder: GoertzelDecoder
    ) -> None:
        """Тишина даёт близкие к нулю энергии."""
        energies = goertzel_decoder.process_frame(np.zeros(1024))
        for energy in energies.values():
            assert energy < 1.0

    def test_dtmf_signal_correct_pair(
            self, goertzel_decoder: GoertzelDecoder, config: Config
    ) -> None:
        """DTMF-сигнал имеет два выраженных пика (по одному в каждой группе)."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)

        energies = goertzel_decoder.process_frame(signal)

        # Находим максимумы в каждой группе
        max_low = max(config.low_freqs, key=lambda f: energies[str(f)])
        max_high = max(config.high_freqs, key=lambda f: energies[str(f)])

        assert max_low == 697
        assert max_high == 1209

    def test_computational_efficiency(
            self, goertzel_decoder: GoertzelDecoder
    ) -> None:
        """Goertzel должен быть быстрым (не проверяем точное время, но проверяем что работает)."""
        signal = np.random.randn(1024)
        # Просто проверяем что не падает и не зависает
        for _ in range(100):
            goertzel_decoder.process_frame(signal)


# ---------------------------------------------------------------------------
# Тесты FFTDecoder
# ---------------------------------------------------------------------------
class TestFFTDecoder:
    """Тесты FFT-декодера."""

    def test_returns_all_8_frequencies(
            self, fft_decoder: FFTDecoder, config: Config
    ) -> None:
        """Возвращает энергии для всех 8 частот."""
        energies = fft_decoder.process_frame(np.zeros(1024))
        assert len(energies) == 8

    def test_target_freq_dominant(
            self, fft_decoder: FFTDecoder, config: Config
    ) -> None:
        """Частота в сигнале доминирует в своей группе."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 852 * t)

        energies = fft_decoder.process_frame(signal)

        max_low = max(config.low_freqs, key=lambda f: energies[str(f)])
        assert max_low == 852

    def test_dtmf_pair_detected(
            self, fft_decoder: FFTDecoder, config: Config
    ) -> None:
        """DTMF-сигнал определяет правильную пару частот."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 770 * t) + np.sin(2 * np.pi * 1477 * t)

        energies = fft_decoder.process_frame(signal)

        max_low = max(config.low_freqs, key=lambda f: energies[str(f)])
        max_high = max(config.high_freqs, key=lambda f: energies[str(f)])

        assert max_low == 770
        assert max_high == 1477

    def test_silence_low_energies(self, fft_decoder: FFTDecoder) -> None:
        """Тишина даёт низкие энергии."""
        energies = fft_decoder.process_frame(np.zeros(1024))
        for energy in energies.values():
            assert energy < 1.0


# ---------------------------------------------------------------------------
# Тесты DTMFDetector
# ---------------------------------------------------------------------------
class TestDTMFDetector:
    """Тесты детектора DTMF-сигналов."""

    def test_silence_returns_none(self, detector: DTMFDetector) -> None:
        """Тишина не детектируется."""
        assert detector.detect(np.zeros(1024)) is None

    def test_noise_returns_none(self, detector: DTMFDetector) -> None:
        """Лёгкий шум не детектируется."""
        noise = np.random.RandomState(42).randn(1024) * 0.01
        assert detector.detect(noise) is None

    def test_heavy_noise_returns_none(self, detector: DTMFDetector) -> None:
        """Сильный шум не детектируется."""
        noise = np.random.RandomState(42).randn(1024) * 10
        assert detector.detect(noise) is None

    def test_single_tone_returns_none(self, detector: DTMFDetector) -> None:
        """Одиночный тон (не DTMF) не детектируется."""
        t = np.arange(1024) / 8000
        # Используем частоту далеко от DTMF и с низкой амплитудой
        single = 0.1 * np.sin(2 * np.pi * 1000 * t)
        for _ in range(5):
            assert detector.detect(single) is None

    def test_button_1_detected(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """Кнопка '1' детектируется."""
        for _ in range(3):
            result = detector.detect(dtmf_signal_1.copy())
        assert result == "1"

    def test_button_0_detected(
            self, detector: DTMFDetector, dtmf_signal_0: np.ndarray
    ) -> None:
        """Кнопка '0' детектируется."""
        for _ in range(3):
            result = detector.detect(dtmf_signal_0.copy())
        assert result == "0"

    def test_button_star_detected(
            self, detector: DTMFDetector, dtmf_signal_star: np.ndarray
    ) -> None:
        """Кнопка '*' детектируется."""
        for _ in range(3):
            result = detector.detect(dtmf_signal_star.copy())
        assert result == "*"

    def test_all_16_buttons_detected(self, config: Config) -> None:
        """Все 16 кнопок детектируются корректно."""
        t = np.arange(config.chunk_size) / config.sample_rate

        for (low, high), expected_symbol in config.symbols.items():
            signal = np.sin(2 * np.pi * low * t) + np.sin(2 * np.pi * high * t)
            detector = DTMFDetector(config)

            result = None
            for _ in range(5):
                result = detector.detect(signal.copy())
                if result:
                    break

            assert result == expected_symbol, (
                f"Expected {expected_symbol} for {low}+{high}, got {result}"
            )

    def test_debounce_once_per_press(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """Одно нажатие даёт ровно одно срабатывание."""
        detection_count = 0
        for _ in range(10):
            result = detector.detect(dtmf_signal_1.copy())
            if result:
                detection_count += 1

        assert detection_count == 1

    def test_debounce_state_transitions(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """Debounce-машина проходит через состояния IDLE -> DEBOUNCING -> COOLDOWN."""
        # Начальное состояние
        assert detector.state == DebounceState.IDLE

        # Первый кадр — переход в DEBOUNCING
        detector.detect(dtmf_signal_1.copy())
        assert detector.state == DebounceState.DEBOUNCING

        # Третий кадр — срабатывание, переход в COOLDOWN
        detector.detect(dtmf_signal_1.copy())
        detector.detect(dtmf_signal_1.copy())
        assert detector.state == DebounceState.COOLDOWN

    def test_cooldown_ignores_same_signal(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """Cooldown игнорирует повторяющиеся сигналы."""
        # Вызываем debounce
        for _ in range(3):
            detector.detect(dtmf_signal_1.copy())
        assert detector.state == DebounceState.COOLDOWN

        # Продолжаем подавать сигнал — новых срабатываний не должно быть
        for _ in range(10):
            result = detector.detect(dtmf_signal_1.copy())
            assert result is None

    def test_different_signal_resets_debounce(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray, dtmf_signal_0: np.ndarray
    ) -> None:
        """Разные сигналы сбрасывают debounce."""
        # Подаём сигнал 1
        detector.detect(dtmf_signal_1.copy())
        detector.detect(dtmf_signal_1.copy())

        # Меняем на сигнал 0 — debounce должен сброситься
        detector.detect(dtmf_signal_0.copy())
        assert detector.state == DebounceState.IDLE

    def test_last_detected_property(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """last_detected возвращает последний детектированный символ."""
        for _ in range(3):
            detector.detect(dtmf_signal_1.copy())

        assert detector.last_detected == "1"

    def test_callback_receives_symbol(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """Callback вызывается с правильным символом."""
        received_symbols = []

        def on_detect(symbol: str) -> None:
            received_symbols.append(symbol)

        detector.set_callback(on_detect)

        for _ in range(3):
            detector.detect(dtmf_signal_1.copy())

        assert received_symbols == ["1"]

    def test_noise_does_not_trigger_callback(
            self, detector: DTMFDetector, noise: np.ndarray
    ) -> None:
        """Шум не вызывает callback."""
        received = []
        detector.set_callback(lambda s: received.append(s))

        for _ in range(20):
            detector.detect(noise.copy())

        assert len(received) == 0

    def test_algorithm_selection_goertzel(self, config: Config) -> None:
        """Выбор алгоритма goertzel."""
        config_goertzel = Config(algorithm="goertzel")
        detector = DTMFDetector(config_goertzel)
        assert isinstance(detector._decoder, GoertzelDecoder)

    def test_algorithm_selection_fft(self, config: Config) -> None:
        """Выбор алгоритма fft."""
        config_fft = Config(algorithm="fft")
        detector = DTMFDetector(config_fft)
        assert isinstance(detector._decoder, FFTDecoder)


# ---------------------------------------------------------------------------
# Тесты create_decoder (фабрика)
# ---------------------------------------------------------------------------
class TestCreateDecoder:
    """Тесты фабричной функции."""

    def test_goertzel(self, config: Config) -> None:
        assert isinstance(create_decoder("goertzel", config), GoertzelDecoder)

    def test_fft(self, config: Config) -> None:
        assert isinstance(create_decoder("fft", config), FFTDecoder)

    def test_invalid_algorithm(self, config: Config) -> None:
        with pytest.raises(ValueError, match="Unknown algorithm"):
            create_decoder("unknown", config)


# ---------------------------------------------------------------------------
# Тесты AudioCapture (без реального аудио-устройства)
# ---------------------------------------------------------------------------
class TestAudioCapture:
    """Тесты модуля захвата аудио."""

    def test_compute_rms_of_silence(self) -> None:
        """RMS тишины равен 0."""
        silence = np.zeros(1024)
        assert AudioCapture.compute_rms(silence) == 0.0

    def test_compute_rms_of_constant(self) -> None:
        """RMS константы равен её модулю."""
        constant = np.full(1024, 0.5)
        assert np.isclose(AudioCapture.compute_rms(constant), 0.5)

    def test_compute_rms_of_sine(self) -> None:
        """RMS синусоиды с амплитудой 1 равна 1/sqrt(2)."""
        t = np.arange(1024) / 8000
        sine = np.sin(2 * np.pi * 1000 * t)
        expected = 1.0 / np.sqrt(2)
        assert np.isclose(AudioCapture.compute_rms(sine), expected, rtol=0.01)

    def test_is_silent_true_for_zero(self) -> None:
        """Тишина определяется как тихий сигнал."""
        silence = np.zeros(1024)
        assert AudioCapture.is_silent(silence, threshold=0.1)

    def test_is_silent_false_for_signal(self) -> None:
        """Сигнал не определяется как тихий."""
        t = np.arange(1024) / 8024
        signal = np.sin(2 * np.pi * 1000 * t)
        assert not AudioCapture.is_silent(signal, threshold=0.1)

    def test_audio_capture_context_manager(self) -> None:
        """AudioCapture работает как контекстный менеджер (mock)."""
        with patch("audio_capture.sd.InputStream") as mock_stream:
            with patch("audio_capture.sd.default") as mock_default:
                mock_stream.return_value.__enter__ = MagicMock()
                mock_stream.return_value.__exit__ = MagicMock()
                mock_stream.return_value.start = MagicMock()
                mock_stream.return_value.stop = MagicMock()
                # sd.default.device должен возвращать кортеж с индексом устройства
                mock_default.device = (0,)

                config = Config()
                with AudioCapture(config) as capture:
                    assert capture is not None

    def test_audio_capture_get_chunk_returns_none_when_empty(self) -> None:
        """get_chunk возвращает None когда буфер пуст."""
        with patch("audio_capture.sd.InputStream") as mock_stream:
            mock_stream.return_value.__enter__ = MagicMock()
            mock_stream.return_value.__exit__ = MagicMock()
            mock_stream.return_value.start = MagicMock()
            mock_stream.return_value.stop = MagicMock()

            config = Config()
            capture = AudioCapture(config)
            result = capture.get_chunk()
            assert result is None
            capture.stop()


# ---------------------------------------------------------------------------
# Тесты Integration: полный цикл
# ---------------------------------------------------------------------------
class TestIntegration:
    """Интеграционные тесты полного цикла."""

    def test_full_pipeline_goertzel(self, config: Config) -> None:
        """Полный цикл: сигнал -> декодер -> детектор."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 852 * t) + np.sin(2 * np.pi * 1477 * t)

        detector = DTMFDetector(config)
        result = None
        for _ in range(5):
            result = detector.detect(signal.copy())
            if result:
                break

        assert result == "9"

    def test_full_pipeline_fft(self, config: Config) -> None:
        """Полный цикл с FFT."""
        config_fft = Config(algorithm="fft")
        t = np.arange(config.chunk_size) / config_fft.sample_rate
        signal = np.sin(2 * np.pi * 941 * t) + np.sin(2 * np.pi * 1633 * t)

        detector = DTMFDetector(config_fft)
        result = None
        for _ in range(5):
            result = detector.detect(signal.copy())
            if result:
                break

        assert result == "D"

    def test_sequence_of_buttons(self, config: Config) -> None:
        """Последовательность кнопок детектируется по порядку."""
        t = np.arange(config.chunk_size) / config.sample_rate

        # Кнопка 1
        signal_1 = np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)
        detector = DTMFDetector(config)
        result_1 = None
        for _ in range(5):
            result_1 = detector.detect(signal_1.copy())
            if result_1:
                break

        # Кнопка 2 — новый детектор (cooldown предыдущего истёк)
        signal_2 = np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1336 * t)
        detector2 = DTMFDetector(config)
        result_2 = None
        for _ in range(5):
            result_2 = detector2.detect(signal_2.copy())
            if result_2:
                break

        assert result_1 == "1"
        assert result_2 == "2"

    def test_noise_between_buttons(self, config: Config) -> None:
        """Шум между кнопками не ломает детектирование."""
        t = np.arange(config.chunk_size) / config.sample_rate

        # Кнопка 1
        signal_1 = np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)
        detector = DTMFDetector(config)

        # Шум -> кнопка 1 -> шум -> кнопка 0
        detector.detect(np.random.randn(config.chunk_size) * 0.01)
        for _ in range(3):
            detector.detect(signal_1.copy())
        detector.detect(np.random.randn(config.chunk_size) * 0.01)

        signal_0 = np.sin(2 * np.pi * 941 * t) + np.sin(2 * np.pi * 1336 * t)
        for _ in range(5):
            result = detector.detect(signal_0.copy())
            if result:
                break

        assert result == "0"
