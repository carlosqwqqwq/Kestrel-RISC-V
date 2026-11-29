"""Private SOCK_SEQPACKET worker started by the authenticated admin backend."""
import json
import os
import re
import secrets
import select
import signal
import socket
import subprocess
import sys
import time

from streaming_asr import StreamingAsr

CAPTURE_SECONDS = 30
RESULT_SECONDS = 30


class Capture:
    def __init__(self, model):
        self.model = model
        self.proc = None
        self.id = None
        self.text = ''
        self.tail = b''
        self.results = {}

    def release(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait(timeout=2)
            self.proc.stdout.close()
            self.proc = None
        self.model.cancel()

    def end(self, error=None, cancel=False):
        try:
            if not error and not cancel:
                self.text = self.model.finish()
        except RuntimeError:
            error = 'Zipformer finalization failed'
        finally:
            self.release()
        result = (503, {'error': error}) if error else (200, {'text': self.text, 'final': True})
        self.results[self.id] = (time.monotonic() + RESULT_SECONDS, result)
        if cancel:
            del self.results[self.id]
        self.id = None
        self.text = ''
        return result

    def audio(self):
        pcm = os.read(self.proc.stdout.fileno(), 3200)
        if not pcm:
            rc = self.proc.wait(timeout=2)
            return self.end('ALSA capture interrupted' if rc else None)
        if self.accept(pcm):
            return self.end()
        return None

    def accept(self, pcm):
        pcm = self.tail + pcm
        n = len(pcm) & ~1
        self.tail = pcm[n:]
        if not n:
            return False
        self.text, endpoint = self.model.accept(pcm[:n])
        return endpoint

    def start(self, device):
        if not re.fullmatch(r'plughw:[0-9]+,[0-9]+', device):
            return 400, {'error': 'invalid capture device'}
        if self.id:
            return 409, {'error': 'Zipformer capture in use'}
        self.model.start()
        try:
            self.proc = subprocess.Popen(['/usr/bin/arecord', '-q', '-D', device, '-t', 'raw', '-f',
                                          'S16_LE', '-r', '16000', '-c', '1', '-d', str(CAPTURE_SECONDS)],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0)
            if not select.select([self.proc.stdout], [], [], 2)[0]:
                raise OSError('ALSA produced no samples')
            pcm = os.read(self.proc.stdout.fileno(), 3200)
            if len(pcm) < 2:
                raise OSError('ALSA device unavailable')
            self.tail = b''
            endpoint = self.accept(pcm)
        except (OSError, RuntimeError):
            self.release()
            return 503, {'error': 'cannot start ALSA/Zipformer capture'}
        self.deadline = time.monotonic() + CAPTURE_SECONDS
        self.id = token = secrets.token_hex(16)
        if endpoint:
            self.end()
        return 200, {'id': token}

    def command(self, action, value):
        if action == 'start':
            return self.start(value)
        if value in self.results:
            if action == 'cancel':
                del self.results[value]
                return 200, {}
            return self.results[value][1]
        if value != self.id:
            return 404, {'error': 'unknown or expired Zipformer session'}
        if action == 'cancel':
            self.end(cancel=True)
            return 200, {}
        if action == 'stop':
            # Stop acquisition, then decode PCM already in the pipe before flushing.
            self.proc.kill()
            self.proc.wait(timeout=2)
            while True:
                pcm = os.read(self.proc.stdout.fileno(), 3200)
                if not pcm or self.accept(pcm):
                    break
            return self.end()
        return 200, {'text': self.text, 'final': False}


def serve(control, model):
    cap = Capture(model)
    try:
        while True:
            now = time.monotonic()
            cap.results = {k: v for k, v in cap.results.items() if v[0] > now}
            if cap.id and now >= cap.deadline:
                signal.alarm(15)
                cap.end()
                signal.alarm(0)
            readers = [control]
            if cap.proc:
                readers.append(cap.proc.stdout)
            ready = select.select(readers, [], [], 0.25)[0]
            # Bound a native decode even if no further client request arrives.
            signal.alarm(15)
            if cap.proc and cap.proc.stdout in ready:
                try:
                    cap.audio()
                except (OSError, RuntimeError):
                    cap.end('Zipformer capture failed')
            if control in ready:
                packet = control.recv(256)
                if not packet:
                    break
                action, value = packet.decode('ascii').split(' ', 1)
                status, body = cap.command(action, value)
                control.sendall(bytes(str(status) + ' ', 'ascii') + json.dumps(body, ensure_ascii=False).encode())
            signal.alarm(0)
    finally:
        cap.release()
        model.close()


if __name__ == '__main__':
    signal.alarm(60)
    with open(sys.argv[1], encoding='utf8') as config, socket.socket(fileno=0) as control:
        settings = json.load(config)
        settings.update({key[4:]: value for key, value in settings.items()
                         if key.startswith('asr_zipformer_') and value not in ('', None)})
        model = StreamingAsr(settings)
        signal.alarm(0)
        serve(control, model)
