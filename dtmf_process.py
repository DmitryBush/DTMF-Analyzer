"""
Worker process для DTMF-анализа в отдельном процессе.

Используем multiprocessing для обхода GIL и вынесения CPU-bound
анализа DTMF в отдельный процесс.

Архитектура:
    AudioCapture (main process) → SharedMemoryRingBuffer → DTMFWorker (worker process)
    
    Worker process:
    - GoertzelDecoderVectorized (numpy-векторизованный)
    - DTMFDetector (twist detection, peak ratio, debounce)
    - Отправка результатов через multiprocessing.Queue
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import signal
import threading
import time
from typing import Optional

import numpy as np

# shared_memory import fix for Windows
try:
    from multiprocessing import shared_memory
except ImportError:
    import multiprocessing.shared_memory as shared_memory

from config import Config
from dtmf_decoder import GoertzelDecoderVectorized, DTMFDetector

logger: logging.Logger = logging.getLogger("dtmf.worker")


class DTMFWorker:
    """
    Worker process для DTMF-анализа.

    Запускается как отдельный процесс (multiprocessing.Process).
    Получает аудио-чанки из SharedMemoryRingBuffer,
    анализирует через векторизованный Goertzel и отправляет
    результаты через multiprocessing.Queue.

    Пример:
        >>> config = Config()
        >>> shared_buf = SharedMemoryRingBuffer(chunk_size=512, num_slots=4)
        >>> result_q = mp.Queue(maxsize=2)
        >>> worker = DTMFWorker(config, shared_buf, result_q)
        >>> process = mp.Process(target=worker.run, daemon=True)
        >>> process.start()
    """

    def __init__(
            self,
            config: Config,
            shared_buf: SharedMemoryRingBuffer,
            result_q: mp.Queue,
    ) -> None:
        """
        Args:
            config: Объект конфигурации.
            shared_buf: SharedMemoryRingBuffer для получения аудио-чанков.
            result_q: multiprocessing.Queue для отправки результатов.
        """
        self._config: Config = config
        self._shared_buf: SharedMemoryRingBuffer = shared_buf
        self._result_q: mp.Queue = result_q
        self._decoder: GoertzelDecoderVectorized = GoertzelDecoderVectorized(config)
        self._detector: DTMFDetector = DTMFDetector(config)
        self._running: bool = True
        self._frame_count: int = 0
        self._last_stats: float = time.perf_counter()

    def run(self) -> None:
        """
        Бесконечный цикл анализа DTMF.

        Цикл:
        1. Ждём сигнал от semaphore (blocking, не тратит CPU)
        2. Читаем чанк из shared memory
        3. Анализируем через векторизованный Goertzel
        4. Отправляем (chunk, energies, symbol) в result_q
        """
        logger.info(
            "DTMFWorker started: process_id=%d, algorithm=%s",
            mp.current_process().pid,
            self._config.algorithm,
        )

        # Обработка SIGTERM для graceful shutdown
        def _signal_handler(signum: int, frame) -> None:
            logger.info("Worker received signal %d, shutting down...", signum)
            self._running = False

        try:
            signal.signal(signal.SIGTERM, _signal_handler)
        except (ValueError, OSError):
            # Windows может не поддерживать signal.signal в non-main thread
            pass

        while self._running:
            try:
                # Пробуем прочитать кадр (timeout=5ms, не блокируем)
                chunk = self._shared_buf.read(timeout=0.005)
                if chunk is None:
                    # Нет данных — короткая пауза чтобы не грузить CPU
                    time.sleep(0.002)
                    continue

                # Проверяем валидность данных (пропускаем нули/шум)
                rms = float(np.sqrt(np.mean(np.square(chunk.astype(np.float64)))))
                if rms < 0.01:  # Пропускаем тишину/нули
                    continue

                # Анализируем (в этом процессе нет GIL!)
                energies = self._decoder.process_frame(chunk)
                symbol = self._detector.detect(chunk)

                # Логирование для диагностики
                self._frame_count += 1
                if self._frame_count <= 5 or symbol:
                    logger.info(
                        "Frame %d: rms=%.4f, symbol=%s, energies={%.0f, %.0f}"
                        % (self._frame_count, rms, symbol,
                           max(energies.values()) if energies else 0,
                           sorted(energies.values(), reverse=True)[1] if len(energies) > 1 else 0,
                           ),
                    )
                if symbol:
                    logger.info(
                        ">>> DTMF DETECTED: '%s' (rms=%.4f)"
                        % (symbol, rms),
                    )

                # Отправляем результат в main process
                # Увеличен timeout до 0.5s для предотвращения блокировки
                try:
                    self._result_q.put(
                        (chunk.copy(), dict(energies), symbol),
                        timeout=0.5,
                    )
                    if self._frame_count <= 3:
                        logger.debug("Result sent: symbol=%s", symbol)
                except Exception:
                    # Queue full или ошибка — пропускаем кадр (не критично)
                    logger.warning("Failed to send result for frame %d", self._frame_count)
                    continue

                self._frame_count += 1

                # Статистика каждые 5 секунд
                now = time.perf_counter()
                if now - self._last_stats >= 5.0:
                    elapsed = now - self._last_stats if hasattr(self, '_last_stats') else 0
                    fps = self._frame_count / max(elapsed, 0.001)
                    logger.info(
                        "Worker: %d frames, %.1f fps, process_id=%d",
                        self._frame_count,
                        fps,
                        mp.current_process().pid,
                    )
                    self._last_stats = now

            except Exception as exc:
                logger.error("Error in worker loop: %s", exc, exc_info=True)
                time.sleep(0.01)  # Защита от spin-loop при ошибке

        logger.info("DTMFWorker stopped: total frames=%d", self._frame_count)


# ===========================================================================
# SharedMemoryRingBuffer — разделяемая память для передачи аудио между процессами
# ===========================================================================

class SharedMemoryRingBuffer:
    """
    Кольцевой буфер на разделяемой памяти (multiprocessing.shared_memory).

    Обеспечивает zero-copy передачу аудио-чанков между процессами
    с минимальной задержкой (<1ms).

    Структура:
        [slot_0] [slot_1] ... [slot_N-1]
        Каждый слот: chunk_size float32 сэмплов

    Синхронизация (cross-process):
        - mp.Value для счётчика записанных чанков (атомарная операция)
        - mp.Event для быстрого сигнала о готовности данных

    Пример (cross-process):
        >>> data_event = mp.Event()
        >>> buf = SharedMemoryRingBuffer(chunk_size=512, num_slots=8,
        ...                              data_event=data_event)
        >>> buf.write(audio_data)  # audio callback
        >>> chunk = buf.read()     # worker process
    """

    def __init__(
            self,
            chunk_size: int,
            num_slots: int = 8,  # Увеличено с 4 до 8 для буферизации
            data_event: Optional[mp.Event] = None,
            done_event: Optional[mp.Event] = None,
    ) -> None:
        """
        Args:
            chunk_size: Размер чанка в сэмплах.
            num_slots: Количество слотов в кольцевом буфере (по умолч. 8).
            data_event: mp.Event для сигнала "данные готовы" (cross-process).
            done_event: mp.Event для сигнала "чтение завершено" (cross-process).
        """
        self._chunk_size: int = chunk_size
        self._num_slots: int = num_slots
        self._slot_size: int = chunk_size * np.float32(0).nbytes  # 4 bytes/sample
        self._data_event = data_event
        self._done_event = done_event
        self._is_cross_process = data_event is not None and done_event is not None

        # Создаём разделяемую память
        total_size: int = num_slots * self._slot_size
        self._shm = shared_memory.SharedMemory(
            create=True,
            size=total_size,
        )
        self._shm_name: str = self._shm.name  # Сохраняем имя для передачи worker'у

        if self._is_cross_process:
            # Cross-process mode: mp.Value для атомарного счётчика + Event для сигнала
            self._write_counter = mp.Value('i', 0)  # атомарный счётчик записей
            self._read_counter = mp.Value('i', 0)  # атомарный счётчик чтений
            self._lock = mp.Lock()
        else:
            # Same-process mode: используем threading.Semaphore
            self._write_sem = threading.Semaphore(num_slots)
            self._read_sem = threading.Semaphore(0)
            self._lock = threading.Lock()

        self._write_idx: int = 0
        self._read_idx: int = 0

    def _get_buffer(self) -> np.ndarray:
        """Получить numpy-массив для доступа к shared memory."""
        return np.frombuffer(self._shm.buf, dtype=np.float32).reshape(
            self._num_slots, self._chunk_size
        )

    def write(self, data: np.ndarray) -> None:
        """
        Записать чанк в следующий свободный слот.

        Вызывается из audio callback (основной процесс).
        КРИТИЧНО: этот метод вызывается из аудио-потока, должен быть максимально быстрым.

        Args:
            data: Аудио-чанк (numpy array, float64 или float32).
        """
        if self._is_cross_process:
            # Cross-process mode: неблокирующая запись + атомарный инкремент счётчика
            with self._lock:
                buf = self._get_buffer()
                buf[self._write_idx][:len(data)] = data.astype(np.float32)[:self._chunk_size]
                self._write_idx = (self._write_idx + 1) % self._num_slots
                # Атомарно увеличиваем счётчик записей
                with self._write_counter.get_lock():
                    self._write_counter.value += 1
            # Сигналим worker через event (быстрый сигнал)
            if self._data_event:
                self._data_event.set()
        else:
            # Same-process mode: semaphore-based
            self._write_sem.acquire()
            with self._lock:
                buf = self._get_buffer()
                buf[self._write_idx][:len(data)] = data.astype(np.float32)[:self._chunk_size]
                self._write_idx = (self._write_idx + 1) % self._num_slots
            self._read_sem.release()

    def read(self, timeout: float = 0.01) -> Optional[np.ndarray]:
        """
        Прочитать чанк из следующего занятого слота.

        Вызывается из worker process.

        Args:
            timeout: Максимальное время ожидания в секундах (по умолч. 10ms).

        Returns:
            Копия чанка (numpy array, float64) или None.
        """
        if self._is_cross_process:
            # Быстрый путь: проверяем счётчик без ожидания event
            with self._write_counter.get_lock():
                write_count = self._write_counter.value
            with self._read_counter.get_lock():
                read_count = self._read_counter.value

            if write_count == read_count:
                # Нет новых данных — ждём сигнал
                if not self._data_event.wait(timeout=timeout):
                    return None
                # Event сработал — проверяем ещё раз
                with self._write_counter.get_lock():
                    write_count = self._write_counter.value
                if write_count == read_count:
                    return None

            # Читаем данные
            with self._lock:
                buf = self._get_buffer()
                data = buf[self._read_idx].copy()
                self._read_idx = (self._read_idx + 1) % self._num_slots
                # Атомарно увеличиваем счётчик чтений
                with self._read_counter.get_lock():
                    self._read_counter.value += 1
            self._data_event.clear()  # Сбрасываем сигнал
            return data.astype(np.float64)
        else:
            # Same-process mode: semaphore-based
            self._read_sem.acquire()
            with self._lock:
                buf = self._get_buffer()
                data = buf[self._read_idx].copy()
                self._read_idx = (self._read_idx + 1) % self._num_slots
            self._write_sem.release()
            return data.astype(np.float64)

    @property
    def shm_name(self) -> str:
        """Имя разделяемой памяти (для передачи worker process)."""
        return self._shm_name

    @property
    def chunk_size(self) -> int:
        """Размер чанка в сэмплах."""
        return self._chunk_size

    @property
    def num_slots(self) -> int:
        """Количество слотов."""
        return self._num_slots

    def close(self) -> None:
        """Освободить разделяемую память."""
        try:
            # Удаляем все ссылки на numpy-массив перед закрытием
            if hasattr(self, '_buffer_ref') and self._buffer_ref is not None:
                del self._buffer_ref
            self._shm.close()
        except Exception as exc:
            logger.warning("Error closing shared memory: %s", exc)

    def unlink(self) -> None:
        """Удалить разделяемую память из системы."""
        try:
            self._shm.unlink()
        except Exception as exc:
            logger.warning("Error unlinking shared memory: %s", exc)

    def __del__(self) -> None:
        """Деструктор — гарантированная очистка."""
        try:
            self.close()
            self.unlink()
        except Exception:
            pass


# ===========================================================================
# Функция-обёртка для запуска worker в отдельном процессе
# ===========================================================================

def _worker_entry(
        config_dict: dict,
        audio_q: mp.Queue,
        result_q: mp.Queue,
) -> None:
    """
    Точка входа для worker process.

    Worker получает аудио через multiprocessing.Queue
    и отправляет результаты через result_q.

    Args:
        config_dict: Сериализованная конфигурация.
        audio_q: Queue для получения аудио от main process.
        result_q: Queue для отправки результатов.
    """
    # Восстанавливаем config из словаря
    config = Config(**config_dict)

    # Создаём простой ring buffer для worker (same-process mode)
    shared_buf = SharedMemoryRingBuffer(
        chunk_size=config.chunk_size,
        num_slots=8,
    )

    # Запускаем worker с audio queue
    worker = DTMFWorkerWithAudioQueue(config, shared_buf, result_q)
    worker.run_with_audio_queue(audio_q)


class DTMFWorkerWithAudioQueue:
    """Worker process, который получает аудио через Queue."""

    def __init__(
            self,
            config: Config,
            shared_buf: SharedMemoryRingBuffer,
            result_q: mp.Queue,
    ) -> None:
        self._config: Config = config
        self._shared_buf: SharedMemoryRingBuffer = shared_buf
        self._result_q: mp.Queue = result_q
        self._decoder: GoertzelDecoderVectorized = GoertzelDecoderVectorized(config)
        self._detector: DTMFDetector = DTMFDetector(config)
        self._running: bool = True
        self._frame_count: int = 0
        self._last_stats: float = time.perf_counter()

    def run_with_audio_queue(self, audio_q: mp.Queue) -> None:
        """Запуск worker с получением аудио через Queue."""
        logger.info(
            "DTMFWorker started: process_id=%d, algorithm=%s",
            mp.current_process().pid,
            self._config.algorithm,
        )

        def _signal_handler(signum: int, frame) -> None:
            logger.info("Worker received signal %d, shutting down...", signum)
            self._running = False

        try:
            signal.signal(signal.SIGTERM, _signal_handler)
        except (ValueError, OSError):
            pass

        while self._running:
            try:
                # Получаем аудио из Queue (timeout=10ms)
                try:
                    chunk = audio_q.get(timeout=0.01)
                except Exception:
                    # Queue empty — нормальное состояние, ждём следующие данные
                    continue

                if chunk is None:
                    continue

                # Анализируем (в этом процессе нет GIL!)
                energies = self._decoder.process_frame(chunk)
                symbol = self._detector.detect(chunk)

                # Логирование для диагностики
                rms = float(np.sqrt(np.mean(np.square(chunk.astype(np.float64)))))
                self._frame_count += 1
                if self._frame_count <= 5 or symbol:
                    logger.info(
                        "Frame %d: rms=%.4f, symbol=%s, energies={%.0f, %.0f}"
                        % (self._frame_count, rms, symbol,
                           max(energies.values()) if energies else 0,
                           sorted(energies.values(), reverse=True)[1] if len(energies) > 1 else 0,
                           ),
                    )
                if symbol:
                    logger.info(
                        ">>> DTMF DETECTED: '%s' (rms=%.4f)"
                        % (symbol, rms),
                    )

                # Отправляем результат в main process
                try:
                    self._result_q.put(
                        (chunk.copy(), dict(energies), symbol),
                        timeout=0.5,
                    )
                    if self._frame_count <= 3:
                        logger.debug("Result sent: symbol=%s", symbol)
                except Exception:
                    logger.warning("Failed to send result for frame %d", self._frame_count)
                    continue

                # Статистика каждые 5 секунд
                now = time.perf_counter()
                if now - self._last_stats >= 5.0:
                    elapsed = now - self._last_stats
                    fps = self._frame_count / max(elapsed, 0.001)
                    logger.info(
                        "Worker: %d frames, %.1f fps, process_id=%d",
                        self._frame_count, fps, mp.current_process().pid,
                    )
                    self._last_stats = now

            except KeyboardInterrupt:
                # Worker process получил SIGINT — выходим
                logger.info("Worker received KeyboardInterrupt, shutting down...")
                break
            except Exception as exc:
                logger.error("Error in worker loop: %s", exc, exc_info=True)
                time.sleep(0.01)

        logger.info("DTMFWorker stopped: total frames=%d", self._frame_count)
