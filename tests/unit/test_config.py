"""
Unit-тесты для класса Config.
"""

import pytest

from config import Config


class TestConfig:
    """Тесты конфигурации."""

    def test_default_values(self, config: Config) -> None:
        """Конфигурация по умолчанию содержит корректные значения."""
        assert config.sample_rate == 8000
        assert config.chunk_size == 1024
        assert config.algorithm == "goertzel"
        assert config.energy_threshold == 0.1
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
            Config(sample_rate=12345)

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
