"""
Unit-тесты для FFT-декодера.
"""

import numpy as np

from dtmf_decoder import FFTDecoder


class TestFFTDecoder:
    """Тесты FFT-декодера."""

    def test_returns_all_8_frequencies(
            self, fft_decoder: FFTDecoder, config
    ) -> None:
        """Возвращает энергии для всех 8 частот."""
        energies = fft_decoder.process_frame(np.zeros(1024))
        assert len(energies) == 8

    def test_target_freq_dominant(
            self, fft_decoder: FFTDecoder, config
    ) -> None:
        """Частота в сигнале доминирует в своей группе."""
        t = np.arange(config.chunk_size) / config.sample_rate
        signal = np.sin(2 * np.pi * 852 * t)

        energies = fft_decoder.process_frame(signal)

        max_low = max(config.low_freqs, key=lambda f: energies[str(f)])
        assert max_low == 852

    def test_dtmf_pair_detected(
            self, fft_decoder: FFTDecoder, config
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
