"""
Интеграционные тесты полного цикла DTMF-анализатора.
"""

import numpy as np

from config import Config
from dtmf_decoder import DTMFDetector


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
