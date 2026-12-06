"""
Ядро детектирования DTMF.

Два алгоритма с ЕДИНОЙ нормировкой (энергия = A^2, A — амплитуда синуса):
  * GoertzelDecoder — точечный DFT на точных частотах (sparse DFT, BLAS);
  * FFTDecoder      — БПФ (rfft) + параболическая интерполяция пика.
Оба применяют окно Ханна и вычитают DC, поэтому цифры в отчёте совпадают
с тем, что нарисовано на спектре.

Проверки: RMS-порог (адаптивный от шумового пола), клиппинг, допуск частоты
(±1.5 %), twist, margin, debounce.

Зависимости: numpy + stdlib; numba — опционально (как и раньше).
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from config import Config
from dsp_utils import (DB_EPS, amplitude_spectrum, bin_index, clip_percent,
                       hann, measure_peak, remove_dc, rms)

logger: logging.Logger = logging.getLogger("dtmf.decoder")

# --- Опциональный Numba-путь (резервный, в основном тракте не используется) ---
try:
    from numba import njit, prange
    _NUMBA_AVAILABLE: bool = True

    @njit(parallel=True, cache=True)
    def _goertzel_parallel(data: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        """Классический Гёрцель без окна: |X_k|^2 для F частот, O(F*N)."""
        n = len(data)
        f = len(coeffs)
        energies = np.empty(f, dtype=np.float64)
        for i in prange(f):
            s_prev2 = 0.0
            s_prev1 = 0.0
            coeff = coeffs[i]
            for j in range(n):
                s_curr = data[j] + coeff * s_prev1 - s_prev2
                s_prev2 = s_prev1
                s_prev1 = s_curr
            energies[i] = s_prev1 * s_prev1 + s_prev2 * s_prev2 - coeff * s_prev1 * s_prev2
        return energies
except ImportError:
    _NUMBA_AVAILABLE = False
    _goertzel_parallel = None


class BaseDecoder(ABC):
    """Базовый класс: общая подготовка кадра и хранилище измерений."""

    def __init__(self, config: Config) -> None:
        self._config: Config = config
        self._N: int = config.chunk_size
        self._fs: int = config.sample_rate
        self._all_freqs: List[int] = config.all_dtmf_freqs
        self._freq_keys: List[str] = [str(f) for f in self._all_freqs]
        self.measurements: Dict[str, Dict[str, float]] = {}

    def _prepare(self, data: np.ndarray) -> NDArray[np.float64]:
        x = np.asarray(data, dtype=np.float64).ravel()
        return remove_dc(x) if self._config.dc_block else x

    @abstractmethod
    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        """Вернуть {частота_строка: энергия A^2} и заполнить self.measurements."""

    def _store(self, freqs: List[int], amps: np.ndarray, meas: List[Dict]) -> Dict[str, float]:
        energies: Dict[str, float] = {}
        for i, f in enumerate(freqs):
            key = str(f)
            energies[key] = float(amps[i] ** 2)
            self.measurements[key] = meas[i]
        return energies


class GoertzelDecoder(BaseDecoder):
    """
    Sparse DFT на ТОЧНЫХ частотах DTMF (не только на бинах).
    Шаг 1: 8 скалярных произведений (BLAS) -> энергии на номиналах.
    Шаг 2: для двух победителей — мелкая сетка вокруг номинала с шагом Δf,
           по трём точкам параболическая интерполяция -> точная частота.
    Окно Ханна зашито в матрицы, поэтому нормировка та же, что у БПФ.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._build(self._N)
        logger.info("GoertzelDecoder: matrix DFT, F=%d, N=%d, df=%.2f Hz, mem=%.1f KB",
                    len(self._all_freqs), self._N, self._fs / self._N,
                    (self._cos_mat.nbytes + self._sin_mat.nbytes) / 1024)

    def _build(self, N: int) -> None:
        self._N = N
        w = hann(N)
        self._gain = float(w.sum()) / 2.0            # когерентное усиление окна
        self._df = self._fs / N
        self._n = np.arange(N, dtype=np.float64)
        self._w = w
        f0 = np.array(self._all_freqs, dtype=np.float64)
        angles = 2.0 * np.pi * np.outer(f0, self._n) / self._fs
        self._cos_mat = np.ascontiguousarray(np.cos(angles) * w)   # (F, N)
        self._sin_mat = np.ascontiguousarray(-np.sin(angles) * w)
        self._fine_cache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _fine_grid(self, f: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Мелкая сетка вокруг номинала с шагом Δf (для уточнения частоты)."""
        hit = self._fine_cache.get(f)
        if hit is None:
            span = max(self._config.peak_search_hz, 0.04 * f)
            m = int(np.ceil(span / self._df))
            grid = f + np.arange(-m, m + 1, dtype=np.float64) * self._df
            ang = 2.0 * np.pi * np.outer(grid, self._n) / self._fs
            hit = (grid,
                   np.ascontiguousarray(np.cos(ang) * self._w),
                   np.ascontiguousarray(-np.sin(ang) * self._w))
            self._fine_cache[f] = hit
        return hit

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        x = self._prepare(data)
        if len(x) != self._N:
            self._build(len(x))
        gain = max(self._gain, DB_EPS)
        real = self._cos_mat @ x
        imag = self._sin_mat @ x
        amps = np.sqrt(real * real + imag * imag) / gain
        winners = set()
        for group in (self._config.low_freqs, self._config.high_freqs):
            keys = [str(f) for f in group]
            winners.add(max(keys, key=lambda k: amps[self._freq_keys.index(k)]))
        meas: List[Dict[str, float]] = []
        for i, f in enumerate(self._all_freqs):
            level = float(20.0 * np.log10(amps[i] + DB_EPS))
            k_nom = bin_index(f, self._N, self._fs)
            if str(f) in winners:
                grid, cm, sm = self._fine_grid(f)
                re, im = cm @ x, sm @ x
                m_db = 20.0 * np.log10(np.sqrt(re * re + im * im) / gain + DB_EPS)
                j = int(np.clip(int(np.argmax(m_db)), 1, len(m_db) - 2))
                a, b, c = float(m_db[j - 1]), float(m_db[j]), float(m_db[j + 1])
                den = a - 2.0 * b + c
                d = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
                d = float(np.clip(d, -0.5, 0.5))
                f_hat = float(grid[j] + d * self._df)
                level = float(b - 0.25 * (a - c) * d)
                k_hat = bin_index(f_hat, self._N, self._fs)
            else:
                f_hat, k_hat = float(f), k_nom
            meas.append({
                "k": k_hat, "f_bin": float(k_nom * self._df), "f_hat": f_hat,
                "level_db": level, "err_hz": f_hat - f, "err_pct": 100.0 * (f_hat - f) / f,
            })
        return self._store(self._all_freqs, amps, meas)


class FFTDecoder(BaseDecoder):
    """
    БПФ: rfft с окном Ханна.
    Энергии берутся строго на НОМИНАЛЬНЫХ бинах (иначе склон чужого пика
    попадает во «второе место» и ломает margin), а частота уточняется
    параболической интерполяцией по dB только для победителей групп.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._build(self._N)
        logger.info("FFTDecoder: N=%d, df=%.3f Hz, бинов=%d",
                    self._N, self._fs / self._N, self._N // 2 + 1)

    def _build(self, N: int) -> None:
        self._N = N
        self._window = hann(N)
        self._gain = float(self._window.sum()) / 2.0
        self._freq_bins = np.fft.rfftfreq(N, d=1.0 / self._fs)
        targets = np.array(self._all_freqs, dtype=np.float64)
        idx = np.array([int(np.argmin(np.abs(self._freq_bins - f))) for f in targets], dtype=np.intp)
        self._freq_indices = np.clip(idx, 1, len(self._freq_bins) - 2)

    def process_frame(self, data: np.ndarray) -> Dict[str, float]:
        x = self._prepare(data)
        if len(x) != self._N:
            self._build(len(x))
        mag = np.abs(np.fft.rfft(x * self._window)) / max(self._gain, DB_EPS)
        mag_db = 20.0 * np.log10(mag + DB_EPS)
        df = self._fs / self._N
        idx = self._freq_indices
        amps = mag[idx].copy()
        winners = set()
        for group in (self._config.low_freqs, self._config.high_freqs):
            keys = [str(f) for f in group]
            winners.add(max(keys, key=lambda k: amps[self._freq_keys.index(k)]))
        meas: List[Dict[str, float]] = []
        for i, f in enumerate(self._all_freqs):
            k = int(idx[i])
            level = float(mag_db[k])
            f_hat = float(self._freq_bins[k])
            if str(f) in winners:
                span = max(2, int(round(max(self._config.peak_search_hz, 0.04 * f) / df)))
                lo, hi = max(1, k - span), min(len(mag_db) - 2, k + span)
                k = lo + int(np.argmax(mag_db[lo:hi + 1]))
                a, b, c = float(mag_db[k - 1]), float(mag_db[k]), float(mag_db[k + 1])
                den = a - 2.0 * b + c
                d = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
                d = float(np.clip(d, -0.5, 0.5))
                f_hat = float(self._freq_bins[k] + d * df)
                level = float(b - 0.25 * (a - c) * d)
            meas.append({
                "k": k, "f_bin": float(self._freq_bins[int(idx[i])]), "f_hat": f_hat,
                "level_db": level, "err_hz": f_hat - f, "err_pct": 100.0 * (f_hat - f) / f,
            })
        return self._store(self._all_freqs, amps, meas)


class DebounceState(Enum):
    IDLE = "idle"
    DEBOUNCING = "debouncing"
    COOLDOWN = "cooldown"


class DTMFDetector:
    """
    Детектор нажатий: декодер + проверки + debounce.
    last_meta заполняется ВСЕГДА, даже при отказе: там reject_reason,
    измеренные частоты, уровни, twist, margin, CLIP%.
    """

    def __init__(self, config: Config) -> None:
        self._config: Config = config
        self._decoder: BaseDecoder = self._create_decoder()
        self._state: DebounceState = DebounceState.IDLE
        self._debounce_count: int = 0
        self._cooldown_count: int = 0
        self._last_detected: Optional[str] = None
        self._last_energies: Dict[str, float] = {}
        self._last_rms: float = 0.0
        self._last_meta: Dict = {}
        self._noise_floor: float = 0.0
        self._reverse_symbols: Dict[str, Tuple[int, int]] = {
            sym: pair for pair, sym in config.symbols.items()
        }
        self._callback = self._create_default_callback()

    def _create_decoder(self) -> BaseDecoder:
        if self._config.algorithm == "goertzel":
            logger.info("Using Goertzel decoder")
            return GoertzelDecoder(self._config)
        logger.info("Using FFT decoder")
        return FFTDecoder(self._config)

    @staticmethod
    def _create_default_callback():
        def default_callback(symbol: str) -> None:
            logger.info("DTMF detected: '%s'", symbol)
        return default_callback

    def set_callback(self, callback) -> None:
        self._callback = callback

    def set_noise_floor(self, value: float) -> None:
        """Адаптивный порог: RMS-гейт = max(energy_threshold, floor*factor)."""
        self._noise_floor = max(0.0, float(value))

    @property
    def threshold(self) -> float:
        return max(self._config.energy_threshold,
                   self._noise_floor * self._config.noise_gate_factor)

    # ---------------- измерение кадра без изменения состояния ----------------
    def measure(self, data: np.ndarray) -> Dict:
        x = np.asarray(data, dtype=np.float64).ravel()
        if self._config.dc_block:
            x = remove_dc(x)
        N = len(x)
        fs = self._config.sample_rate
        r = rms(x)
        meta: Dict = {
            "symbol": None, "rms": r, "threshold": self.threshold,
            "noise_floor": self._noise_floor,
            "clip_percent": clip_percent(x, self._config.clip_threshold),
            "energies": {}, "amplitudes_db": {}, "measurements": {},
            "low_freq": 0, "high_freq": 0, "low_meas": {}, "high_meas": {},
            "twist_db": 0.0, "margin_db": 0.0, "peak_bins": [], "peak_freqs": [],
            "reject_reason": "", "algorithm": self._config.algorithm,
            "N": N, "fs": fs, "df": fs / N if N else 0.0,
            "frame_ms": 1000.0 * N / fs, "state": self._state.value,
        }
        if N == 0:
            meta["reject_reason"] = "empty_frame"
            return meta
        if r < self.threshold:
            meta["reject_reason"] = "silence"
            return meta
        if meta["clip_percent"] > self._config.max_clip_percent:
            meta["reject_reason"] = "clipping"
            return meta

        energies = self._decoder.process_frame(x)
        meas = dict(self._decoder.measurements)
        meta["energies"] = energies
        meta["measurements"] = meas
        meta["amplitudes_db"] = {k: float(meas[k]["level_db"]) for k in energies if k in meas}

        max_e = max(energies.values()) if energies else 0.0
        if max_e > self._config.max_energy:
            meta["reject_reason"] = "overload"
            return meta

        def winner(freqs: List[int]) -> Tuple[int, float, float]:
            best_f, best_e, second = 0, 0.0, 0.0
            for f in freqs:
                e = energies.get(str(f), 0.0)
                if e > best_e:
                    second, best_e, best_f = best_e, e, f
                elif e > second:
                    second = e
            return best_f, best_e, second

        low_f, low_e, low_2 = winner(self._config.low_freqs)
        high_f, high_e, high_2 = winner(self._config.high_freqs)
        lm = meas.get(str(low_f), {})
        hm = meas.get(str(high_f), {})
        a_low = 10.0 ** (lm.get("level_db", -999.0) / 20.0)
        a_high = 10.0 ** (hm.get("level_db", -999.0) / 20.0)
        twist = 20.0 * np.log10(a_low / a_high) if a_high > 1e-12 else 0.0
        low_ratio = 10.0 * np.log10(low_e / low_2) if low_2 > 1e-12 else 999.0
        high_ratio = 10.0 * np.log10(high_e / high_2) if high_2 > 1e-12 else 999.0
        meta.update({
            "low_freq": low_f, "high_freq": high_f, "low_meas": lm, "high_meas": hm,
            "twist_db": float(twist), "margin_db": float(min(low_ratio, high_ratio)),
            "peak_freqs": [float(lm.get("f_hat", low_f)), float(hm.get("f_hat", high_f))],
            "peak_bins": [int(lm.get("k", 0)), int(hm.get("k", 0))],
        })

        if self._config.check_frequency:
            for f, m in ((low_f, lm), (high_f, hm)):
                if not m or abs(m["err_hz"]) > self._config.tolerance_hz(f):
                    meta["reject_reason"] = "freq_tolerance"
                    return meta
        if twist < self._config.twist_min or twist > self._config.twist_max:
            meta["reject_reason"] = "twist"
            return meta
        if meta["margin_db"] < self._config.peak_ratio_db:
            meta["reject_reason"] = "margin"
            return meta
        if (low_f, high_f) not in self._config.symbols:
            meta["reject_reason"] = "not_dtmf"
            return meta
        meta["symbol"] = self._config.symbols[(low_f, high_f)]
        return meta

    # ---------------- детект с debounce ----------------
    def detect(self, data: np.ndarray) -> Optional[str]:
        meta = self.measure(data)
        self._last_rms = float(meta["rms"])
        self._last_energies = meta["energies"]
        meta["state"] = self._state.value
        self._last_meta = meta
        if meta["reject_reason"]:
            logger.debug("Frame rejected: %s (RMS=%.4f)", meta["reject_reason"], self._last_rms)
            self._reset_debounce()
            return None
        result = self._process_debounce(meta["symbol"])
        meta["symbol"] = result
        meta["candidate"] = self._last_detected
        meta["state"] = self._state.value
        return result

    def _process_debounce(self, symbol: str) -> Optional[str]:
        if self._state == DebounceState.IDLE:
            self._state = DebounceState.DEBOUNCING
            self._debounce_count = 1
            self._last_detected = symbol
            if self._debounce_count >= self._config.debounce_frames:
                self._state = DebounceState.COOLDOWN
                self._cooldown_count = 0
                self._callback(symbol)
                return symbol
            return None
        if self._state == DebounceState.DEBOUNCING:
            if symbol == self._last_detected:
                self._debounce_count += 1
                if self._debounce_count >= self._config.debounce_frames:
                    self._state = DebounceState.COOLDOWN
                    self._cooldown_count = 0
                    self._callback(symbol)
                    return symbol
            else:
                self._debounce_count = 1
                self._last_detected = symbol
            return None
        if self._state == DebounceState.COOLDOWN:
            if symbol == self._last_detected:
                self._cooldown_count = 0
            else:
                self._state = DebounceState.DEBOUNCING
                self._debounce_count = 1
                self._last_detected = symbol
            return None
        return None

    def _reset_debounce(self) -> None:
        """Единственная версия (раньше их было две, вторая убивала cooldown)."""
        if self._state == DebounceState.COOLDOWN:
            self._cooldown_count += 1
            if self._cooldown_count >= self._config.cooldown_frames:
                self._state = DebounceState.IDLE
                self._debounce_count = 0
                self._cooldown_count = 0
                self._last_detected = None
        else:
            self._state = DebounceState.IDLE
            self._debounce_count = 0
            self._cooldown_count = 0

    def reset(self) -> None:
        """Полный сброс (используется при rearm)."""
        self._state = DebounceState.IDLE
        self._debounce_count = 0
        self._cooldown_count = 0
        self._last_detected = None
        self._last_meta = {}

    # --- свойства для совместимости ---
    @property
    def state(self) -> DebounceState:
        return self._state

    @property
    def last_detected(self) -> Optional[str]:
        return self._last_detected

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def last_energies(self) -> Dict[str, float]:
        return self._last_energies

    @property
    def reverse_symbols(self) -> Dict[str, Tuple[int, int]]:
        return self._reverse_symbols

    @property
    def last_meta(self) -> Dict:
        return self._last_meta

    def get_spectrum(self, frame: np.ndarray) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Односторонний спектр в dB (0 dB = синус амплитуды 1.0)."""
        freqs, mag_db, _ = amplitude_spectrum(frame, self._config.sample_rate)
        return freqs, mag_db


def create_decoder(algorithm: str, config: Config) -> BaseDecoder:
    if algorithm == "goertzel":
        return GoertzelDecoder(config)
    if algorithm == "fft":
        return FFTDecoder(config)
    raise ValueError(f"Unknown algorithm: {algorithm}. Use 'goertzel' or 'fft'.")