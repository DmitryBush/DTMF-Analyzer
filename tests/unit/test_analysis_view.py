"""
Unit-тесты для AnalysisView (analysis_view.py).
"""

import json
import os
import tempfile

# Agg backend для тестов (без GUI)
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from config import Config
from analysis_view import AnalysisView


class TestAnalysisView:
    """Тесты отчёта анализа DTMF."""

    @pytest.fixture
    def sample_data(self) -> tuple:
        """Создать тестовые данные для AnalysisView."""
        cfg = Config(sample_rate=8000, chunk_size=1024)
        fs = cfg.sample_rate
        N = cfg.chunk_size

        # Контекст: 1 секунда (8000 сэмплов)
        context = np.sin(2 * np.pi * 697 * np.arange(8000, dtype=np.float64) / fs)

        # Фрейм: 1 чанк (1024 сэмпла)
        t = np.arange(N, dtype=np.float64) / fs
        frame = np.sin(2 * np.pi * 697 * t) + np.sin(2 * np.pi * 1209 * t)

        # Метаданные
        meta = {
            "symbol": "1",
            "rms": 0.35,
            "energies": {"697": 100.0, "1209": 95.0},
            "low_freq": 697,
            "high_freq": 1209,
            "twist_db": 0.5,
            "margin_db": 10.0,
            "peak_bins": [697, 1209],
        }

        return cfg, context, frame, meta

    def test_create_figure(self, sample_data: tuple) -> None:
        """AnalysisView создаёт фигуру без ошибок."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        assert view._fig is not None
        assert len(view._axes) == 4

    def test_draw_overview(self, sample_data: tuple) -> None:
        """Панель 1: обзор создаётся без ошибок."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        view._draw_overview(view._axes[0])
        assert len(view._axes[0].lines) > 0

    def test_draw_zoom(self, sample_data: tuple) -> None:
        """Панель 2: zoom создаётся без ошибок."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        view._draw_zoom(view._axes[1])
        assert len(view._axes[1].lines) > 0
        assert len(view._axes[1].collections) > 0  # scatter points

    def test_draw_spectrum(self, sample_data: tuple) -> None:
        """Панель 3: спектр создаётся без ошибок."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        view._draw_spectrum(view._axes[2])
        # stem-диаграмма создаёт Line2D и MarkerLine2D
        assert len(view._axes[2].lines) > 0

    def test_draw_educational(self, sample_data: tuple) -> None:
        """Панель 4: учебный спектр создаётся без ошибок."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        view._draw_educational(view._axes[3])
        assert len(view._axes[3].lines) > 0

    def test_spectrum_db_values(self, sample_data: tuple) -> None:
        """Спектр в dB: значения конечны."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        view._draw_spectrum(view._axes[2])
        # Проверяем, что нет NaN/Inf в данных
        ax = view._axes[2]
        for line in ax.lines:
            data = line.get_ydata()
            assert np.all(np.isfinite(data))

    def test_save_report_creates_files(self, sample_data: tuple) -> None:
        """save_report создаёт PNG, WAV и JSON."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()

        with tempfile.TemporaryDirectory() as tmpdir:
            png_path = view.save_report(tmpdir)
            assert os.path.exists(png_path)
            assert png_path.endswith(".png")

            # Проверяем WAV и JSON
            files = os.listdir(tmpdir)
            wav_files = [f for f in files if f.endswith(".wav")]
            json_files = [f for f in files if f.endswith(".json")]
            assert len(wav_files) == 1
            assert len(json_files) == 1

            # Проверяем JSON
            json_path = os.path.join(tmpdir, json_files[0])
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert data["symbol"] == "1"
            assert data["low_freq"] == 697
            assert data["high_freq"] == 1209
            assert isinstance(data["rms"], float)

    def test_save_report_wav_format(self, sample_data: tuple) -> None:
        """WAV-файл имеет правильную частоту дискретизации."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()

        with tempfile.TemporaryDirectory() as tmpdir:
            view.save_report(tmpdir)
            files = os.listdir(tmpdir)
            wav_path = os.path.join(tmpdir, [f for f in files if f.endswith(".wav")][0])

            import wave
            with wave.open(wav_path, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2  # 16-bit
                assert wf.getframerate() == cfg.sample_rate

    def test_info_panel(self, sample_data: tuple) -> None:
        """Инфоблок добавляется к фигуре."""
        cfg, context, frame, meta = sample_data
        view = AnalysisView(cfg, context, frame, meta)
        view._create_figure()
        view._add_info_panel()
        # Текст должен быть добавлен через fig.text()
        # matplotlib сохраняет текстовые объекты в отдельной коллекции
        assert len(view._fig.texts) > 0
        assert any('Символ: 1' in t.get_text() for t in view._fig.texts)
