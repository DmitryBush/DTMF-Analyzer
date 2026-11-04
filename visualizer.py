"""
Оптимизированная визуализация DTMF-сигналов в реальном времени.

Основные оптимизации:
- уменьшен объём рисуемых данных: осциллограмма декомируется, спектр ограничен
  диапазоном примерно до 2000 Гц;
- используется float32 вместо float64 там, где это допустимо;
- set_ydata() вместо set_data() для линий с фиксированной осью X;
- blit включаетсся только если возвращаем реальные обновляемые artist'ы;
- текст обновляется не каждый кадр;
- частоты DTMF заранее маппятся на индексы спектра;
- fixed layout вместо дорогих автоматических пересчётов.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

# Желательно использовать быстрый интерактивный backend.
# QtAgg/Qt5Agg обычно быстрее TkAgg.
_BACKENDS = ("QtAgg", "Qt5Agg", "TkAgg", "WXAgg", "macosx", "Agg")
for _backend in _BACKENDS:
    try:
        matplotlib.use(_backend, force=True)
        break
    except Exception:
        continue

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.visualizer")

# Небольшие глобальные настройки ускорения отрисовки линий.
matplotlib.rcParams.update({
    "path.simplify": True,
    "path.simplify_threshold": 1.0,
    "lines.antialiased": False,   # быстрее, но линии чуть более "лесенкой"
    "figure.autolayout": False,
})


class DTMFVisualizer:
    """
    Визуализация DTMF-анализа в реальном времени.

    Опциональные настройки можно задать в Config:
        config.viz_fps = 25
        config.viz_use_blit = True
        config.viz_max_osc_points = 2048
        config.viz_max_spec_hz = 2000.0
        config.viz_spec_ylim = 1.0
        config.viz_text_update_frames = 3
    """

    def __init__(self, config: Config) -> None:
        self._config: Config = config

        # ------------------------------------------------------------------
        # Настраиваемые параметры
        # ------------------------------------------------------------------
        self._fps: int = max(5, int(getattr(config, "viz_fps", 25)))
        self._interval_ms: int = max(20, int(1000 / self._fps))

        self._sample_rate: float = float(config.sample_rate)

        # Сколько максимум точек осциллограммы рисовать.
        self._max_osc_points: int = max(
            256,
            int(getattr(config, "viz_max_osc_points", 2048))
        )

        # Спектр выше этой частоты для DTMF обычно не нужен.
        self._max_spec_hz: float = float(
            getattr(
                config,
                "viz_max_spec_hz",
                min(self._sample_rate / 2.0, 2000.0),
            )
        )

        # Фиксированный предел энергии спектра.
        # Если энергии могут быть больше 1.0, задайте подходящий масштаб
        # через config.viz_spec_ylim.
        self._spec_ylim: float = max(
            1e-9,
            float(getattr(config, "viz_spec_ylim", 1.0))
        )

        # Обновлять RMS/state текст раз в N кадров.
        self._text_update_frames: int = max(
            1,
            int(getattr(config, "viz_text_update_frames", 3))
        )

        # Для TkAgg blit иногда ведёт себя нестабильно.
        backend: str = matplotlib.get_backend().lower()
        default_blit: bool = "tk" not in backend
        self._use_blit: bool = bool(getattr(config, "viz_use_blit", default_blit))

        # ------------------------------------------------------------------
        # Matplotlib objects
        # ------------------------------------------------------------------
        self._fig = None
        self._ax_osc = None
        self._ax_spec = None

        self._line_osc = None
        self._line_spec = None

        self._marker_low = None
        self._marker_high = None

        self._text_symbol = None
        self._text_rms = None

        self._dynamic_artists: List = []
        self._animation: Optional[FuncAnimation] = None

        self._lock: threading.Lock = threading.Lock()

        # ------------------------------------------------------------------
        # Предвычисления для данных
        # ------------------------------------------------------------------
        self._chunk_size: int = int(config.chunk_size)

        self._n_fft: int = int(
            min(getattr(config, "fft_bins", self._chunk_size), self._chunk_size)
        )
        if self._n_fft <= 0:
            self._n_fft = max(1, self._chunk_size)
        self._n_fft = max(1, self._n_fft)

        # Декомация осциллограммы, чтобы не рисовать слишком много точек.
        self._osc_decim: int = max(
            1,
            int(math.ceil(self._chunk_size / self._max_osc_points))
        )
        self._osc_n: int = max(
            1,
            int(math.ceil(self._chunk_size / self._osc_decim))
        )

        self._osc_x: np.ndarray = np.arange(
            -self._osc_n,
            0,
            dtype=np.float32,
        )
        self._time_data: np.ndarray = np.zeros(self._osc_n, dtype=np.float32)

        # Ось спектра ограничиваем нужным диапазоном частот.
        freq_full: np.ndarray = np.fft.rfftfreq(
            self._n_fft,
            d=1.0 / self._sample_rate,
        )
        max_freq: float = min(self._sample_rate / 2.0, self._max_spec_hz)

        self._spec_len: int = max(
            1,
            int(np.searchsorted(freq_full, max_freq, side="right"))
        )
        self._freq_axis: np.ndarray = freq_full[:self._spec_len].astype(
            np.float32,
            copy=False,
        )
        self._spec_array: np.ndarray = np.zeros(self._spec_len, dtype=np.float32)

        # Symbol -> (low_freq, high_freq)
        self._symbol_freqs: Dict[str, Tuple[float, float]] = {}
        for (low, high), sym in config.symbols.items():
            self._symbol_freqs[sym] = (float(low), float(high))

        # Быстрый маппинг ключей энергии -> индекс бина спектра.
        self._spec_index_map: Dict[object, int] = {}
        self._spec_index_cache: Dict[object, int] = {}
        self._freq_to_index: Dict[float, int] = {}

        for f in config.all_dtmf_freqs:
            ff: float = float(f)
            idx: int = int(round(ff * self._n_fft / self._sample_rate))

            if 0 <= idx < self._spec_len:
                self._freq_to_index[ff] = idx
                self._spec_index_map[ff] = idx

                if ff.is_integer():
                    self._spec_index_map[int(ff)] = idx

                # Возможные строковые варианты ключей.
                for key in {
                    str(ff),
                    f"{ff:g}",
                    f"{ff:.0f}",
                    f"{ff:.1f}",
                }:
                    self._spec_index_map[key] = idx

        # Для маркеров обнаруженного символа.
        self._symbol_info: Dict[str, Tuple[float, Optional[int], float, Optional[int]]] = {}
        for sym, (low, high) in self._symbol_freqs.items():
            self._symbol_info[sym] = (
                low,
                self._freq_to_index.get(low),
                high,
                self._freq_to_index.get(high),
            )

        # Текущее состояние.
        self._detected_symbol: Optional[str] = None
        self._detected_info: Optional[Tuple[float, Optional[int], float, Optional[int]]] = None
        self._state_label: str = "IDLE"
        self._rms_value: float = 0.0

        # Служебное для троттлинга текста.
        self._frame_count: int = 0
        self._last_symbol_text: str = ""
        self._last_symbol_active: bool = False
        self._last_state_label: str = ""

    # ------------------------------------------------------------------
    # Создание фигуры
    # ------------------------------------------------------------------
    def _create_figure(self) -> None:
        """Создать фигуру и все artist'ы."""
        self._fig = plt.figure(
            figsize=(8.0, 5.4),
            dpi=90,
            num="DTMF Analyzer",
        )

        # Фиксированные отступы быстрее, чем динамический layout.
        self._fig.subplots_adjust(
            left=0.09,
            right=0.97,
            top=0.90,
            bottom=0.13,
            hspace=0.55,
        )

        self._ax_osc = self._fig.add_subplot(2, 1, 1)
        self._ax_spec = self._fig.add_subplot(2, 1, 2)

        self._fig.suptitle(
            "DTMF Analyzer — Real-time Signal Analysis",
            fontsize=13,
            fontweight="bold",
        )

        # --- Осциллограмма ---
        self._ax_osc.set_title("Oscilloscope (Time Domain)")
        self._ax_osc.set_xlabel("Time (samples)")
        self._ax_osc.set_ylabel("Amplitude")
        self._ax_osc.grid(True, alpha=0.25)

        self._line_osc, = self._ax_osc.plot(
            self._osc_x,
            self._time_data,
            color="#1f77b4",
            linewidth=0.8,
            alpha=0.9,
        )

        self._ax_osc.set_xlim(-self._osc_n, 0)
        self._ax_osc.set_ylim(-1.1, 1.1)

        # --- Спектр ---
        self._ax_spec.set_title("Spectrum (Frequency Domain) — DTMF Detection")
        self._ax_spec.set_xlabel("Frequency (Hz)")
        self._ax_spec.set_ylabel("Energy")
        self._ax_spec.grid(True, alpha=0.25)

        self._line_spec, = self._ax_spec.plot(
            self._freq_axis,
            self._spec_array,
            color="#d62728",
            linewidth=1.0,
        )

        upper_hz: float = float(self._freq_axis[-1]) if self._freq_axis.size else 0.0
        self._ax_spec.set_xlim(0.0, max(upper_hz, 1.0))
        self._ax_spec.set_ylim(0.0, self._spec_ylim)

        # Вертикальные линии целевых DTMF-частот.
        colors: List[str] = [
            "#2ca02c",
            "#ff7f0e",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]

        for i, f in enumerate(self._config.all_dtmf_freqs):
            ff = float(f)
            if ff <= self._max_spec_hz:
                self._ax_spec.axvline(
                    x=ff,
                    color=colors[i % len(colors)],
                    linestyle="--",
                    alpha=0.25,
                    linewidth=0.8,
                )

        # Маркеры обнаруженных частот.
        self._marker_low, = self._ax_spec.plot(
            [],
            [],
            "o",
            color="gold",
            markersize=10,
            zorder=10,
            label="Low freq",
        )
        self._marker_high, = self._ax_spec.plot(
            [],
            [],
            "o",
            color="cyan",
            markersize=10,
            zorder=10,
            label="High freq",
        )

        self._ax_spec.legend(loc="upper right", fontsize=7)

        # ------------------------------------------------------------------
        # Текстовые блоки
        # ------------------------------------------------------------------
        # ВАЖНО:
        # Для корректной работы blit=True текстовые объекты должны быть
        # привязаны к Axes, то есть созданы через ax.text(), а не fig.text().
        # ------------------------------------------------------------------

        self._text_symbol = self._ax_spec.text(
            0.5, 0.99,
            "Symbol: —",
            transform=self._ax_spec.transAxes,
            ha="center",
            va="top",
            fontsize=14,
            fontweight="bold",
            color="darkred",
            clip_on=False,
        )

        self._text_rms = self._ax_osc.text(
            0.005, 0.98,
            "RMS: 0.000\nState: IDLE",
            transform=self._ax_osc.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            family="monospace",
            clip_on=False,
        )

        # Все объекты, которые меняются во времени.
        self._dynamic_artists = [
            self._line_osc,
            self._line_spec,
            self._marker_low,
            self._marker_high,
            self._text_symbol,
            self._text_rms,
        ]

        if self._use_blit:
            for artist in self._dynamic_artists:
                artist.set_animated(True)

    # ------------------------------------------------------------------
    # Обновление данных из внешнего потока
    # ------------------------------------------------------------------
    def update(
        self,
        audio_data: np.ndarray,
        energies: Dict[str, float],
        detected_symbol: Optional[str],
        state_label: str = "IDLE",
    ) -> None:
        """
        Обновить данные визуализации.

        Вызывается из рабочего потока анализа.
        """
        display: Optional[np.ndarray] = None
        rms: float = self._rms_value

        if audio_data is not None:
            data = np.asarray(audio_data, dtype=np.float32)

            # Если вдруг пришёл стерео-массив, усредняем каналы.
            if data.ndim > 1:
                data = data.mean(axis=1, dtype=np.float32)

            flat = data.ravel()

            if flat.size:
                # Быстрый RMS через dot.
                # Для нормированного аудио этого обычно достаточно.
                rms_value = float(np.dot(flat, flat)) / flat.size

                if rms_value > 0.0 and math.isfinite(rms_value):
                    rms = math.sqrt(rms_value)
                else:
                    rms = 0.0

                if self._osc_decim > 1:
                    display = flat[::self._osc_decim]
                else:
                    display = flat

                # Копия обязательна: внешний буфер может переиспользоваться.
                display = np.array(display, dtype=np.float32, copy=True)

        # Создаём новый массив спектра, чтобы не гоняться за потоками
        # и не менять массив, который уже может рисовать GUI.
        spec = np.zeros(self._spec_len, dtype=np.float32)

        if energies:
            self._fill_spectrum(spec, energies)

        with self._lock:
            if display is not None:
                self._time_data = display

            self._spec_array = spec
            self._rms_value = rms
            self._detected_symbol = detected_symbol
            self._state_label = state_label

            if detected_symbol:
                self._detected_info = self._symbol_info.get(detected_symbol)
            else:
                self._detected_info = None

    def _fill_spectrum(
        self,
        spec: np.ndarray,
        energies: Dict[str, float],
    ) -> None:
        """
        Заполнить массив спектра по словарю энергий.

        Использует предвычисленный маппинг частота/ключ -> индекс бина.
        """
        mapping = self._spec_index_map
        cache = self._spec_index_cache
        n_fft = self._n_fft
        fs = self._sample_rate
        spec_len = self._spec_len

        for key, energy in energies.items():
            idx = mapping.get(key)

            if idx is None:
                idx = cache.get(key)

                if idx is None:
                    try:
                        f = float(key)
                    except (TypeError, ValueError):
                        continue

                    idx = int(round(f * n_fft / fs))
                    cache[key] = idx

            if 0 <= idx < spec_len:
                try:
                    spec[idx] = energy
                except (TypeError, ValueError):
                    try:
                        spec[idx] = float(energy)
                    except (TypeError, ValueError):
                        pass

    # ------------------------------------------------------------------
    # Animation callback
    # ------------------------------------------------------------------
    def _animate(self, frame: int):
        """
        Callback FuncAnimation.

        Важно: при blit=True возвращаем все изменяемые artist'ы.
        """
        if (
            self._line_osc is None
            or self._line_spec is None
            or self._marker_low is None
            or self._marker_high is None
            or self._text_symbol is None
            or self._text_rms is None
        ):
            return ()

        # Берём текущие данные под блокировкой.
        with self._lock:
            time_data = self._time_data
            spec_array = self._spec_array
            info = self._detected_info
            symbol = self._detected_symbol
            state = self._state_label
            rms = self._rms_value

        # --- Осциллограмма ---
        if time_data.size:
            n = time_data.size

            if n != self._line_osc.get_xdata().size:
                # Редкий случай: длина чанка изменилась.
                x = np.arange(-n, 0, dtype=np.float32)
                self._line_osc.set_xdata(x)
                self._ax_osc.set_xlim(-n, 0)

            self._line_osc.set_ydata(time_data)

        # --- Спектр ---
        if spec_array.size == self._freq_axis.size:
            self._line_spec.set_ydata(spec_array)
        else:
            # Защита от рассинхрона размеров.
            x = self._freq_axis[:spec_array.size]
            y = spec_array[:self._freq_axis.size]
            self._line_spec.set_data(x, y)

        # --- Маркеры обнаруженных частот ---
        if info is not None:
            low_f, low_i, high_f, high_i = info

            if low_i is not None and 0 <= low_i < spec_array.size:
                self._marker_low.set_data([low_f], [float(spec_array[low_i])])
            else:
                self._marker_low.set_data([low_f], [0.0])

            if high_i is not None and 0 <= high_i < spec_array.size:
                self._marker_high.set_data([high_f], [float(spec_array[high_i])])
            else:
                self._marker_high.set_data([high_f], [0.0])
        else:
            self._marker_low.set_data([], [])
            self._marker_high.set_data([], [])

        # --- Текст ---
        self._frame_count += 1

        active = bool(symbol)
        symbol_text = f"Symbol: {symbol}" if active else "Symbol: —"

        if symbol_text != self._last_symbol_text or active != self._last_symbol_active:
            self._text_symbol.set_text(symbol_text)
            self._text_symbol.set_color("darkgreen" if active else "darkred")
            self._last_symbol_text = symbol_text
            self._last_symbol_active = active

        # RMS обновляем не каждый кадр, чтобы меньше нагружать текст.
        if (
            self._frame_count % self._text_update_frames == 0
            or state != self._last_state_label
        ):
            self._text_rms.set_text(f"RMS: {rms:.3f}\nState: {state}")
            self._last_state_label = state

        return tuple(self._dynamic_artists)

    def _init_anim(self):
        """
        init_func для FuncAnimation.

        Нужно для корректного старта blitting.
        """
        if self._dynamic_artists:
            return tuple(self._dynamic_artists)
        return ()

    # ------------------------------------------------------------------
    # Управление жизненным циклом
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Запустить визуализацию."""
        logger.info("Starting visualizer")

        self._create_figure()

        fig = self._fig
        if fig is None:
            logger.error("Figure was not created")
            return

        if matplotlib.get_backend().lower() != "agg":
            plt.ion()
            try:
                fig.show()
            except Exception as exc:
                logger.warning("fig.show() failed: %s", exc)

        # Проверка: все ли анимируемые объекты привязаны к Axes.
        # Для Figure-текста artist.axes == None, и blit может падать.
        if self._use_blit:
            bad_artists = [
                type(artist).__name__
                for artist in self._dynamic_artists
                if getattr(artist, "axes", None) is None
            ]

            if bad_artists:
                logger.warning(
                    "Blit disabled because artists are not attached to Axes: %s",
                    bad_artists,
                )
                self._use_blit = False

        if self._use_blit:
            for artist in self._dynamic_artists:
                artist.set_animated(True)

            try:
                fig.canvas.draw()
            except Exception as exc:
                logger.warning("Initial blit draw failed: %s", exc)
                self._use_blit = False

                for artist in self._dynamic_artists:
                    artist.set_animated(False)

        # Если blit пришлось отключить, снимаем animated-флаг,
        # чтобы объекты нормально рисовались обычным способом.
        if not self._use_blit:
            for artist in self._dynamic_artists:
                artist.set_animated(False)

        self._animation = FuncAnimation(
            fig,
            self._animate,
            init_func=self._init_anim,
            interval=self._interval_ms,
            blit=self._use_blit,
            cache_frame_data=False,
            save_count=0,
        )

        logger.info(
            "Visualizer started: backend=%s, blit=%s, fps=%s",
            matplotlib.get_backend(),
            self._use_blit,
            self._fps,
        )

    def stop(self) -> None:
        """Остановить визуализацию и закрыть окно."""
        logger.info("Stopping visualizer")

        if self._animation is not None:
            try:
                if self._animation.event_source is not None:
                    self._animation.event_source.stop()
            except Exception as exc:
                logger.debug("Error stopping animation: %s", exc)

            self._animation = None

        if self._fig is not None:
            try:
                plt.close(self._fig)
            except Exception as exc:
                logger.error("Error closing figure: %s", exc)

            self._fig = None

        logger.info("Visualizer stopped")

    def __enter__(self) -> "DTMFVisualizer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()