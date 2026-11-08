"""
Unit-тесты для AudioCapture (без реального аудио-устройства).
"""

from unittest.mock import MagicMock, patch

import numpy as np

from audio_capture import AudioCapture
from config import Config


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
