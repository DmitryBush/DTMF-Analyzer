"""
Программный КОДЕР DTMF (пункт 3 задания) + генератор тестовых сигналов.

s(t) = A_low*sin(2*pi*f_low*t) + A_high*sin(2*pi*f_high*t)

Особенности:
  * амплитуда задаётся НА ТОН (по умолчанию 0.25 => суммарный пик 0.5, -6 dBFS);
  * фронт/спад 5 мс (полуприподнятый косинус) — убирает широкополосный щелчок;
  * twist_db позволяет имитировать неравномерность тракта.

Зависимости: numpy + stdlib (wave). sounddevice нужен только для --play.

Примеры:
    python dtmf_encoder.py --sine 1000 --dur 0.5 --out sine_1000.wav
    python dtmf_encoder.py --seq "1234567890*#ABCD" --out dtmf_all.wav
    python dtmf_encoder.py --all --out-dir signals
    python dtmf_encoder.py --seq "1A2" --play
"""
from __future__ import annotations

import argparse
import logging
import os
import wave
from typing import Dict, List, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from config import Config, DTMF_SYMBOLS

logger: logging.Logger = logging.getLogger("dtmf.encoder")

SYMBOL_TO_FREQS: Dict[str, tuple] = {sym: pair for pair, sym in DTMF_SYMBOLS.items()}


def _envelope(n: int, fs: int, ramp_ms: float) -> NDArray[np.float64]:
    """Огибающая с плавными фронтами (полуприподнятый косинус)."""
    env = np.ones(n, dtype=np.float64)
    r = int(round(ramp_ms * fs / 1000.0))
    if r > 0 and 2 * r < n:
        fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(r) / r))
        env[:r] = fade
        env[-r:] = fade[::-1]
    return env


def sine(freq: float, dur: float = 0.5, amp: float = 0.5,
         fs: int = 8000, ramp_ms: float = 5.0) -> NDArray[np.float64]:
    """Одиночная синусоида — эталон для калибровки тракта до DTMF."""
    n = int(round(dur * fs))
    t = np.arange(n, dtype=np.float64) / fs
    return amp * np.sin(2.0 * np.pi * freq * t) * _envelope(n, fs, ramp_ms)


def tone(symbol: str, dur: float = 0.3, amp: float = 0.25, fs: int = 8000,
         ramp_ms: float = 5.0, twist_db: float = 0.0) -> NDArray[np.float64]:
    """
    Пара тонов DTMF. twist_db = 20*log10(A_low/A_high):
    >0 — низкая группа громче (normal twist), <0 — reverse twist.
    """
    key = symbol.upper()
    if key not in SYMBOL_TO_FREQS:
        raise ValueError(f"Неизвестный символ DTMF: {symbol!r}")
    f_low, f_high = SYMBOL_TO_FREQS[key]
    a_low = amp * 10.0 ** (twist_db / 40.0)
    a_high = amp * 10.0 ** (-twist_db / 40.0)
    n = int(round(dur * fs))
    t = np.arange(n, dtype=np.float64) / fs
    x = a_low * np.sin(2.0 * np.pi * f_low * t) + a_high * np.sin(2.0 * np.pi * f_high * t)
    return x * _envelope(n, fs, ramp_ms)


def sequence(symbols: Sequence[str], tone_ms: float = 300.0, pause_ms: float = 200.0,
             amp: float = 0.25, fs: int = 8000, ramp_ms: float = 5.0,
             twist_db: float = 0.0, lead_ms: float = 200.0) -> NDArray[np.float64]:
    """
    Последовательность тонов с паузами.
    По умолчанию тон 300 мс: при N=1024/fs=8000 кадр = 128 мс, а подтверждение
    debounce приходит через 2 кадра (256 мс) — тон обязан быть длиннее.
    """
    parts: List[NDArray[np.float64]] = [np.zeros(int(round(lead_ms * fs / 1000.0)))]
    pause = np.zeros(int(round(pause_ms * fs / 1000.0)))
    for s in symbols:
        parts.append(tone(s, dur=tone_ms / 1000.0, amp=amp, fs=fs,
                          ramp_ms=ramp_ms, twist_db=twist_db))
        parts.append(pause)
    return np.concatenate(parts) if parts else np.zeros(0)


def write_wav(path: str, x: NDArray, fs: int = 8000) -> str:
    """Записать mono 16-bit PCM WAV (только stdlib wave)."""
    x = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        logger.warning("Клиппинг при записи: peak=%.3f (>1.0), сигнал будет обрезан", peak)
    data = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(data.tobytes())
    logger.info("WAV: %s (%.2f s, %d Hz, peak %.3f)", path, len(x) / fs, fs, peak)
    return path


def play(x: NDArray, fs: int = 8000, device: Optional[int] = None) -> None:
    """Воспроизвести через динамик (акустический канал). Нужен sounddevice."""
    import sounddevice as sd
    sd.play(np.asarray(x, dtype=np.float32), samplerate=fs, device=device)
    sd.wait()


def build_test_set(out_dir: str = "signals", fs: int = 8000, tone_ms: float = 300.0,
                   pause_ms: float = 200.0, amp: float = 0.25) -> List[str]:
    """
    Полный набор для курсовой:
      sine_1000.wav  — синус ровно в бине k=128 (нулевая утечка, эталон),
      sine_697.wav   — синус между бинами (видно растекание окна Ханна),
      tone_<sym>.wav — 16 одиночных DTMF-тонов,
      dtmf_all.wav   — вся последовательность 1234567890*#ABCD.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = [
        write_wav(os.path.join(out_dir, "sine_1000.wav"), sine(1000, 0.5, 0.5, fs), fs),
        write_wav(os.path.join(out_dir, "sine_697.wav"), sine(697, 0.5, 0.5, fs), fs),
    ]
    order = "1234567890*#ABCD"
    for sym in order:
        name = {"*": "star", "#": "hash"}.get(sym, sym)
        paths.append(write_wav(os.path.join(out_dir, f"tone_{name}.wav"),
                               tone(sym, tone_ms / 1000.0, amp, fs), fs))
    paths.append(write_wav(os.path.join(out_dir, "dtmf_all.wav"),
                           sequence(list(order), tone_ms, pause_ms, amp, fs), fs))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description="DTMF encoder / test-signal generator",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seq", type=str, default=None, help="Строка символов, напр. '123A'")
    p.add_argument("--sine", type=float, default=None, help="Сгенерировать синус, Гц")
    p.add_argument("--dur", type=float, default=0.5, help="Длительность синуса, с")
    p.add_argument("--all", action="store_true", help="Полный набор тестовых файлов")
    p.add_argument("--tone-ms", type=float, default=300.0)
    p.add_argument("--pause-ms", type=float, default=200.0)
    p.add_argument("--amp", type=float, default=0.25, help="Амплитуда КАЖДОГО тона")
    p.add_argument("--twist-db", type=float, default=0.0)
    p.add_argument("--sample-rate", type=int, default=8000)
    p.add_argument("--out", type=str, default=None, help="Имя WAV (одиночный режим)")
    p.add_argument("--out-dir", type=str, default="signals")
    p.add_argument("--play", action="store_true", help="Проиграть в динамик")
    p.add_argument("--output-device", type=int, default=None)
    args = p.parse_args()

    fs = args.sample_rate
    if args.all:
        build_test_set(args.out_dir, fs, args.tone_ms, args.pause_ms, args.amp)
        return
    if args.sine is not None:
        x = sine(args.sine, args.dur, max(args.amp, 0.5), fs)
        path = args.out or os.path.join(args.out_dir, f"sine_{int(args.sine)}.wav")
    elif args.seq:
        x = sequence(list(args.seq), args.tone_ms, args.pause_ms, args.amp, fs,
                     twist_db=args.twist_db)
        path = args.out or os.path.join(args.out_dir, "dtmf_seq.wav")
    else:
        p.error("Укажите --seq, --sine или --all")
        return
    write_wav(path, x, fs)
    print(f"Saved: {path}  ({len(x)/fs:.2f} s, peak {np.max(np.abs(x)):.3f})")
    if args.play:
        play(x, fs, args.output_device)


if __name__ == "__main__":
    main()