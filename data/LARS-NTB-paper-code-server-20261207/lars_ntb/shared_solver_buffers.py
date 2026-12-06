"""Reusable read-only worker views of parent-owned float64 solve buffers."""
import atexit
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile
import threading
import numpy as np


class SharedBuffers:
    def __init__(self):
        parent = '/dev/shm' if Path('/dev/shm').is_dir() else None
        self.directory = tempfile.TemporaryDirectory(prefix=f'lars-solve-{os.getpid()}-', dir=parent)
        self.buffers = {}
        self.lock = threading.RLock()
        atexit.register(self.close)

    def _copy(self, name, values):
        size = values.size
        entry = self.buffers.get(name)
        if entry is None or len(entry[0]) < size:
            capacity = 1 << max(0, size - 1).bit_length()
            path = Path(self.directory.name) / f'{name}-{capacity}.bin'
            writer = np.memmap(path, dtype=np.float64, mode='w+', shape=(capacity,))
            reader = np.memmap(path, dtype=np.float64, mode='r', shape=(capacity,))
            entry = self.buffers[name] = (writer, reader)
        writer, reader = entry
        np.copyto(writer[:size], values.reshape(-1))
        return reader[:size].reshape(values.shape)

    @contextmanager
    def stage(self, correlations, gram):
        # A stage returns only after all workers have finished reading its views.
        with self.lock:
            yield self._copy('correlations', correlations), self._copy('gram', gram)

    def close(self):
        self.buffers.clear()
        self.directory.cleanup()


_buffers = None
_creation_lock = threading.Lock()


def shared_buffers():
    global _buffers
    with _creation_lock:
        if _buffers is None:
            _buffers = SharedBuffers()
    return _buffers
