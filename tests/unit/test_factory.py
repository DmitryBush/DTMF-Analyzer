"""
Unit-тесты для фабричной функции create_decoder.
"""

import pytest

from config import Config
from dtmf_decoder import FFTDecoder, GoertzelDecoder, create_decoder


class TestCreateDecoder:
    """Тесты фабричной функции."""

    def test_goertzel(self, config: Config) -> None:
        assert isinstance(create_decoder("goertzel", config), GoertzelDecoder)

    def test_fft(self, config: Config) -> None:
        assert isinstance(create_decoder("fft", config), FFTDecoder)

    def test_invalid_algorithm(self, config: Config) -> None:
        with pytest.raises(ValueError, match="Unknown algorithm"):
            create_decoder("unknown", config)
