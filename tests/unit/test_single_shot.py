"""
Unit-тесты для однократного захвата (single_shot.py).
"""

from unittest.mock import MagicMock, patch

import numpy as np

from config import Config
from single_shot import SingleShotController, ShotState


def _make_dtmf_signal(sr: int = 8000) -> np.ndarray:
    """Создать DTMF-сигнал кнопки '1'."""
    t = np.arange(1024, dtype=np.float64) / sr
    return np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)


class TestSingleShotState:
    """Тесты машины состояний однократного захвата."""

    def test_initial_state(self) -> None:
        """Начальное состояние — INIT."""
        # Создаём мок-зависимости
        source = MagicMock()
        detector = MagicMock()
        ctrl = SingleShotController(Config(), source, detector)
        assert ctrl.state == ShotState.INIT

    def test_state_transitions(self) -> None:
        """Правильная последовательность состояний."""
        source = MagicMock()
        detector = MagicMock()
        ctrl = SingleShotController(Config(), source, detector)

        # INIT
        assert ctrl.state == ShotState.INIT

        # После запуска listening_loop → LISTENING
        ctrl._state = ShotState.LISTENING
        assert ctrl.state == ShotState.LISTENING

        # После захвата → CAPTURED → FROZEN
        ctrl._state = ShotState.CAPTURED
        assert ctrl.state == ShotState.CAPTURED
        ctrl._state = ShotState.FROZEN
        assert ctrl.state == ShotState.FROZEN


class TestSingleShotCapture:
    """Тесты логики захвата."""

    def test_dtmf_trigger_stops_loop(self) -> None:
        """DTMF-триггер останавливает цикл LISTENING."""
        source = MagicMock()
        detector = MagicMock()

        dtmf_signal = _make_dtmf_signal()
        noise_chunk = np.random.randn(1024) * 0.001
        source.get_chunk.side_effect = [
            noise_chunk, noise_chunk, noise_chunk, noise_chunk,  # шум для пола
            dtmf_signal.copy(),  # DTMF → триггер
        ]
        source.get_history.return_value = np.random.randn(8000)
        detector.last_meta = {
            "symbol": "1", "rms": 0.3, "energies": {},
            "low_freq": 697, "high_freq": 1209,
            "twist_db": 0.0, "margin_db": 10.0,
            "peak_bins": [697, 1209],
        }

        cfg = Config()
        object.__setattr__(cfg, "trigger", "dtmf")
        object.__setattr__(cfg, "capture_timeout", 5.0)

        ctrl = SingleShotController(cfg, source, detector)
        ctrl._noise_floor = 0.001

        # Моким _init_noise_floor, чтобы не ждать 0.5с
        with patch.object(ctrl, '_init_noise_floor'):
            symbol = ctrl.run()
        assert symbol == "1"
        assert ctrl.state == ShotState.FROZEN

    def test_noise_does_not_trigger_capture(self) -> None:
        """Шумовой кадр не вызывает захват."""
        source = MagicMock()
        detector = MagicMock()

        noise_chunk = np.random.randn(1024) * 0.001
        # После 3 чанков возвращаем None (нет данных) — цикл завершится по таймауту
        counter = [0]

        def get_chunk_iter():
            counter[0] += 1
            if counter[0] <= 3:
                return noise_chunk
            return None

        source.get_chunk.side_effect = get_chunk_iter
        detector.detect.return_value = None
        detector.last_meta = {}

        cfg = Config()
        object.__setattr__(cfg, "trigger", "dtmf")
        object.__setattr__(cfg, "capture_timeout", 0.1)

        ctrl = SingleShotController(cfg, source, detector)
        ctrl._noise_floor = 0.0

        with patch.object(ctrl, '_init_noise_floor'):
            symbol = ctrl.run()
        assert symbol is None

    def test_level_trigger_captures(self) -> None:
        """Триггер level захватывает кадр при RMS > порога."""
        source = MagicMock()
        detector = MagicMock()

        noise_chunk = np.random.randn(1024) * 0.001
        high_rms_chunk = np.sin(2 * np.pi * 1000 * np.arange(1024, dtype=np.float64) / 8000) * 0.5
        source.get_chunk.side_effect = [
            noise_chunk, noise_chunk, noise_chunk, noise_chunk,  # шум для пола
            high_rms_chunk,  # высокий RMS → триггер
        ]
        source.get_history.return_value = np.random.randn(8000)
        detector.last_meta = {}

        cfg = Config()
        object.__setattr__(cfg, "trigger", "level")
        object.__setattr__(cfg, "energy_threshold", 0.1)
        object.__setattr__(cfg, "capture_timeout", 5.0)

        ctrl = SingleShotController(cfg, source, detector)
        ctrl._noise_floor = 0.001

        with patch.object(ctrl, '_init_noise_floor'):
            symbol = ctrl.run()
        assert symbol is None  # level не возвращает символ, но захватывает
        assert ctrl.state == ShotState.FROZEN

    def test_rearm_resets_state(self) -> None:
        """rearm() сбрасывает состояние в LISTENING."""
        source = MagicMock()
        detector = MagicMock()
        detector._reset_debounce = MagicMock()

        ctrl = SingleShotController(Config(), source, detector)
        ctrl._state = ShotState.FROZEN
        ctrl._capture_event.set()

        ctrl.rearm()
        assert ctrl.state == ShotState.LISTENING
        assert not ctrl._capture_event.is_set()
        detector._reset_debounce.assert_called_once()

    def test_captured_frame_available(self) -> None:
        """Захваченный фрейм доступен после захвата."""
        source = MagicMock()
        detector = MagicMock()

        noise_chunk = np.random.randn(1024) * 0.001
        dtmf_signal = _make_dtmf_signal()
        source.get_chunk.side_effect = [
            noise_chunk, noise_chunk, noise_chunk, noise_chunk,  # шум для пола
            dtmf_signal,  # DTMF → триггер
        ]
        source.get_history.return_value = np.random.randn(8000)
        detector.last_meta = {
            "symbol": "1", "rms": 0.3, "energies": {},
            "low_freq": 697, "high_freq": 1209,
            "twist_db": 0.0, "margin_db": 10.0,
            "peak_bins": [697, 1209],
        }

        cfg = Config()
        object.__setattr__(cfg, "trigger", "dtmf")
        object.__setattr__(cfg, "capture_timeout", 5.0)

        ctrl = SingleShotController(cfg, source, detector)
        ctrl._noise_floor = 0.001

        with patch.object(ctrl, '_init_noise_floor'):
            ctrl.run()
        assert ctrl.captured_frame is not None
        assert ctrl.captured_meta is not None
        assert ctrl.captured_meta.get("symbol") == "1"
