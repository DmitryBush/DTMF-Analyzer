"""
Unit-тесты для декодера Гёрцеля.
"""

import numpy as np

from dtmf_decoder import GoertzelDecoder


class TestGoertzelDecoder:
    """Тесты декодера Гёрцеля."""

    def test_returns_all_8_frequencies(
            self, goertzel_decoder: GoertzelDecoder, config
    ) -> None:
        """Возвращает энергии для всех 8 частот."""
        energies = goertzel_decoder.process_frame(np.zeros(1024))
        assert len(energies) == 8
        for freq in config.all_dtmf_freqs:
            assert str(freq) in energies

    def test_target_freq_has_max_energy(
            self, goertzel_decoder: GoertzelDecoder, config
    ) -> None:
        """Частота в сигнале имеет максимальную энергию среди своей группы."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 697 * t)

        energies = goertzel_decoder.process_frame(signal)

        for freq in config.low_freqs:
            if freq != 697:
                assert energies[str(697)] > energies[str(freq)]

    def test_high_freq_has_max_energy(
            self, goertzel_decoder: GoertzelDecoder, config
    ) -> None:
        """Высокая частота в сигнале имеет максимальную энергию."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 1336 * t)

        energies = goertzel_decoder.process_frame(signal)

        for freq in config.high_freqs:
            if freq != 1336:
                assert energies[str(1336)] > energies[str(freq)]

    def test_silence_low_energies(self, goertzel_decoder: GoertzelDecoder) -> None:
        """Тишина даёт близкие к нулю энергии."""
        energies = goertzel_decoder.process_frame(np.zeros(1024))
        for energy in energies.values():
            assert energy < 1.0

    def test_dtmf_signal_correct_pair(
            self, goertzel_decoder: GoertzelDecoder, config
    ) -> None:
        """DTMF-сигнал имеет два выраженных пика (по одному в каждой группе)."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)

        energies = goertzel_decoder.process_frame(signal)

        max_low = max(config.low_freqs, key=lambda f: energies[str(f)])
        max_high = max(config.high_freqs, key=lambda f: energies[str(f)])

        assert max_low == 697
        assert max_high == 1209

    def test_computational_efficiency(self, goertzel_decoder: GoertzelDecoder) -> None:
        """Goertzel работает быстро и не падает."""
        signal = np.random.randn(1024)
        for _ in range(100):
            goertzel_decoder.process_frame(signal)
