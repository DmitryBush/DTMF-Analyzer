"""
Тест: анализ DTMF без GUI (только аудио + логирование).
"""

import logging
import time

from audio_capture import AudioCapture
from config import Config
from dtmf_decoder import DTMFDetector

logging.basicConfig(level=logging.INFO)


def main():
    print("=" * 60)
    print("DTMF Analysis Test (no GUI)")
    print("=" * 60)

    config = Config(input_device=0)
    ac = AudioCapture(config)
    detector = DTMFDetector(config)

    print(f"\nStarting capture on device {config.input_device}...")
    print("Speak into the microphone now!\n")

    ac.start()

    # Захватываем 20 секунд
    start = time.time()
    detected = 0
    last_stats = time.time()

    try:
        while time.time() - start < 20:
            chunk = ac.get_chunk()
            if chunk is not None:
                symbol = detector.detect(chunk)
                if symbol:
                    detected += 1
                    print(f"  DTMF detected: {symbol} (total: {detected})")

            now = time.time()
            if now - last_stats >= 5.0:
                stats = ac.get_stats()
                print(
                    f"Time: {now - start:6.1f}s | Frames: {stats['frames']:5d} | "
                    f"FPS: {stats['fps']:6.1f} | Xruns: {stats['xruns']:3d} | "
                    f"Running: {ac._running} | Detected: {detected}"
                )
                last_stats = now

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    ac.stop()

    # Финальная статистика
    stats = ac.get_stats()
    print("\n" + "=" * 60)
    print("FINAL STATISTICS:")
    print(f"  Duration: {stats['elapsed_seconds']:.1f} seconds")
    print(f"  Frames processed: {stats['frames']}")
    print(f"  Average FPS: {stats['fps']:.1f}")
    print(f"  Xruns: {stats['xruns']}")
    print(f"  DTMF symbols detected: {detected}")
    print("=" * 60)


if __name__ == "__main__":
    main()
