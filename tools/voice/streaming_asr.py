"""Resident Zipformer ASR for mono 16 kHz signed little-endian PCM16."""

import ctypes as ct
import math
import os
import threading


class StreamingAsr:
    def __init__(self, config):
        paths = [os.fsencode(config['zipformer_' + key])
                 for key in ('encoder', 'decoder', 'joiner', 'tokens')]
        for path in paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(os.fsdecode(path))
        threads = config.get('zipformer_threads', 2)
        if type(threads) is not int or not 1 <= threads <= 2147483647:
            raise ValueError('zipformer_threads must be a positive 32-bit integer')
        seconds = ct.c_float(float(config.get('zipformer_endpoint_s', 1.2))).value
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('zipformer_endpoint_s must be finite and positive')

        self._lib = lib = ct.CDLL(config['zipformer_bridge'])
        lib.zipformer_open.argtypes = [ct.c_char_p] * 4 + [ct.c_int, ct.c_float]
        lib.zipformer_open.restype = ct.c_void_p
        lib.zipformer_start.argtypes = [ct.c_void_p]
        lib.zipformer_start.restype = ct.c_int
        lib.zipformer_update.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t,
                                         ct.c_int, ct.POINTER(ct.c_int)]
        lib.zipformer_update.restype = ct.c_char_p
        lib.zipformer_end.argtypes = lib.zipformer_close.argtypes = [ct.c_void_p]
        lib.zipformer_end.restype = lib.zipformer_close.restype = None
        self._active = False
        self._endpoint = False
        self._text = ''
        self._lock = threading.Lock()
        self._ptr = lib.zipformer_open(*paths, threads, seconds)
        if not self._ptr:
            raise RuntimeError('could not create Zipformer recognizer')

    def start(self):
        """Start a fresh utterance, discarding any unfinished stream."""
        with self._lock:
            if not self._ptr:
                raise RuntimeError('recognizer is closed')
            self._active = self._lib.zipformer_start(self._ptr) == 0
            if not self._active:
                raise RuntimeError('could not create Zipformer stream')
            self._endpoint = False
            self._text = ''

    def _update(self, pcm, finish):
        endpoint = ct.c_int()
        text = self._lib.zipformer_update(self._ptr, pcm, len(pcm), finish, ct.byref(endpoint))
        if text is None:
            raise RuntimeError('could not obtain Zipformer result')
        if text or not (finish or endpoint.value):
            self._text = text.decode('utf-8')
        self._endpoint = bool(endpoint.value)

    def accept(self, pcm_bytes):
        """Return cumulative text and whether this utterance has ended."""
        with self._lock:
            if not self._active:
                raise RuntimeError('no active Zipformer stream')
            if not isinstance(pcm_bytes, bytes):
                raise TypeError('PCM input must be bytes')
            if len(pcm_bytes) % 2:
                raise ValueError('incomplete PCM16 sample')
            if not self._endpoint:
                self._update(pcm_bytes, False)
            return self._text, self._endpoint

    def finish(self):
        with self._lock:
            if not self._active:
                raise RuntimeError('no active Zipformer stream')
            try:
                if not self._endpoint:
                    self._update(b'', True)
                return self._text
            finally:
                self._lib.zipformer_end(self._ptr)
                self._active = False

    def cancel(self):
        """Release this utterance while keeping the recognizer resident."""
        with self._lock:
            if self._active:
                self._lib.zipformer_end(self._ptr)
                self._active = False

    def close(self):
        with self._lock:
            if self._ptr:
                self._lib.zipformer_close(self._ptr)
                self._ptr = None
                self._active = False
