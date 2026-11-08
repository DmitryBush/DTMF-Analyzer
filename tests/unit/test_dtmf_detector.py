"""
Unit-тесты для DTMFDetector.
"""

import numpy as np

from config import Config
from dtmf_decoder import DTMFDetector, DebounceState, FFTDecoder, GoertzelDecoder


class TestDTMFDetector:
    """Тесты детектора DTMF-сигналов."""

    def test_silence_returns_none(self, detector: DTMFDetector) -> None:
        """Тишина не детектируется."""
        assert detector.detect(np.zeros(1024)) is None

    def test_noise_returns_none(self, detector: DTMFDetector, noise: np.ndarray) -> None:
        """Лёгкий шум не детектируется."""
        assert detector.detect(noise) is None

    def test_heavy_noise_returns_none(self, detector: DTMFDetector) -> None:
        """Сильный шум не детектируется."""
        noise = np.random.RandomState(42).randn(1024) * 10
        assert detector.detect(noise) is None

    def test_single_tone_returns_none(self, detector: DTMFDetector) -> None:
        """Одиночный тон (не DTMF) не детектируется."""
        t = np.arange(1024) / 8000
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
        assert detector.state == DebounceState.IDLE

        detector.detect(dtmf_signal_1.copy())
        assert detector.state == DebounceState.DEBOUNCING

        detector.detect(dtmf_signal_1.copy())
        detector.detect(dtmf_signal_1.copy())
        assert detector.state == DebounceState.COOLDOWN

    def test_cooldown_ignores_same_signal(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray
    ) -> None:
        """Cooldown игнорирует повторяющиеся сигналы."""
        for _ in range(3):
            detector.detect(dtmf_signal_1.copy())
        assert detector.state == DebounceState.COOLDOWN

        for _ in range(10):
            result = detector.detect(dtmf_signal_1.copy())
            assert result is None

    def test_different_signal_resets_debounce(
            self, detector: DTMFDetector, dtmf_signal_1: np.ndarray, dtmf_signal_0: np.ndarray
    ) -> None:
        """Разные сигналы сбрасывают debounce."""
        detector.detect(dtmf_signal_1.copy())
        detector.detect(dtmf_signal_1.copy())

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
