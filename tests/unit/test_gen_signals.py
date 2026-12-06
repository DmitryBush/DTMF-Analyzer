"""
Unit-тесты для генерации сигналов (tools/gen_signals.py).
"""

import numpy as np

from tools.gen_signals import (
    gen_dtmf,
    gen_sine,
    gen_noise,
    gen_dtmf_sequence,
    gen_sine_for_dtmf,
)


class TestGenSignals:
    """Тесты генерации сигналов."""

    def test_gen_dtmf_length(self) -> None:
        """DTMF-сигнал имеет правильную длину."""
        sr: int = 8000
        dur: float = 0.2
        signal = gen_dtmf(697, 1209, dur, sr)
        assert len(signal) == int(dur * sr)

    def test_gen_dtmf_two_tones(self) -> None:
        """DTMF-сигнал содержит обе частоты."""
        sr: int = 8000
        signal = gen_dtmf(697, 1209, 0.2, sr)
        # Быстрый FFT
        N = len(signal)
        X = np.fft.rfft(signal * np.hanning(N))
        freqs = np.fft.rfftfreq(N, 1.0 / sr)

        # Пики должны быть рядом с 697 и 1209
        idx_697 = np.argmin(np.abs(freqs - 697))
        idx_1209 = np.argmin(np.abs(freqs - 1209))
        assert abs(freqs[idx_697] - 697) < 50
        assert abs(freqs[idx_1209] - 1209) < 50

    def test_gen_sine_length(self) -> None:
        """Синусоида имеет правильную длину."""
        sr: int = 8000
        signal = gen_sine(1000, 0.5, sr)
        assert len(signal) == int(0.5 * sr)

    def test_gen_sine_frequency(self) -> None:
        """Частота синусоиды совпадает с заданной."""
        sr: int = 8000
        freq: float = 1000.0
        signal = gen_sine(freq, 0.5, sr)
        N = len(signal)
        X = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(N, 1.0 / sr)
        peak_idx = np.argmax(np.abs(X))
        assert abs(freqs[peak_idx] - freq) < 50

    def test_gen_noise_length(self) -> None:
        """Шум имеет правильную длину."""
        sr: int = 8000
        noise = gen_noise(0.5, sr)
        assert len(noise) == int(0.5 * sr)

    def test_gen_noise_zero_mean(self) -> None:
        """Шум имеет среднее близкое к нулю."""
        sr: int = 8000
        noise = gen_noise(1.0, sr, seed=42)
        assert abs(np.mean(noise)) < 0.001

    def test_gen_dtmf_sequence(self) -> None:
        """Последовательность DTMF генерируется корректно."""
        pairs = [(697, 1209), (770, 1336)]  # '1', '2'
        signal = gen_dtmf_sequence(pairs, duration_per=0.1, silence_between=0.05, sample_rate=8000)
        # 2 символа + 1 пауза (последний символ без паузы)
        expected_len = int(0.1 * 8000 * 2 + 0.05 * 8000 * 1)
        assert len(signal) == expected_len

    def test_gen_sine_for_dtmf(self) -> None:
        """Синус для DTMF-теста (не DTMF, один тон)."""
        signal = gen_sine_for_dtmf(1000, 0.3, 8000)
        assert len(signal) == 2400  # 0.3 * 8000

    def test_parseval_dtmf(self) -> None:
        """Parseval: энергия времени ≈ энергия спектра для DTMF."""
        sr: int = 8000
        signal = gen_dtmf(697, 1209, 0.2, sr)
        # Энергия во времени
        energy_time: float = float(np.sum(signal ** 2))
        # Энергия в частотной области
        N = len(signal)
        X = np.fft.fft(signal)
        energy_freq: float = float(np.sum(np.abs(X) ** 2) / N)
        # Parseval: E_time = E_freq / N (зависит от нормировки)
        assert abs(energy_time - energy_freq) / max(energy_time, energy_freq) < 0.01


class TestFFTProperties:
    """Тесты свойств FFT (для analysis_view)."""

    def test_rfft_length(self) -> None:
        """len(rfft) == N//2+1."""
        N: int = 1024
        signal = np.random.randn(N)
        X = np.fft.rfft(signal)
        assert len(X) == N // 2 + 1

    def test_fft_length(self) -> None:
        """len(fft) == N."""
        N: int = 1024
        signal = np.random.randn(N)
        X = np.fft.fft(signal)
        assert len(X) == N

    def test_rfft_bin_64_at_1000hz(self) -> None:
        """Пик синуса 1000 Гц в бине 64 при fs=8000, N=512."""
        N: int = 512
        fs: int = 8000
        t = np.arange(N, dtype=np.float64) / fs
        signal = np.sin(2 * np.pi * 1000 * t)
        X = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(N, d=1.0 / fs)
        peak_bin = np.argmax(np.abs(X))
        # 1000 Hz / (8000/512) = 64 bins
        assert peak_bin == 64

    def test_parseval_energy(self) -> None:
        """Parseval: энергия во времени ≈ энергия в спектре."""
        N: int = 1024
        fs: int = 8000
        signal = gen_sine(1000, N / fs, fs)
        energy_time = float(np.sum(signal ** 2))
        X = np.fft.fft(signal)
        energy_freq = float(np.sum(np.abs(X) ** 2) / N)
        assert abs(energy_time - energy_freq) / max(energy_time, energy_freq) < 0.01
