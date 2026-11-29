#!/usr/bin/env python3
"""Serve a V4L2 camera as a JPEG snapshot and an HTTP MJPEG stream."""

import argparse
import signal
import subprocess
import sys
import threading
from http.client import parse_headers
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Capture:
    def __init__(self):
        self.condition = threading.Condition()
        self.sequence = 0
        self.frame = None
        self.finished = False

    def read(self, pipe):
        try:
            for line in pipe:
                if line == b'\r\n':
                    continue
                if line != b'--ffmpeg\r\n':
                    raise ValueError('invalid ffmpeg multipart boundary')
                headers = parse_headers(pipe)
                if not headers:  # ffmpeg leaves a final boundary at EOF.
                    break
                size = int(headers['Content-Length'])
                if size <= 0:
                    raise ValueError('invalid ffmpeg frame length')
                frame = pipe.read(size)
                if len(frame) != size:
                    break
                with self.condition:
                    self.sequence += 1
                    self.frame = frame
                    self.condition.notify_all()
        finally:
            with self.condition:
                self.finished = True
                self.condition.notify_all()

    def next_frame(self, after):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.sequence > after or self.finished, timeout=10)
            if not ready or self.finished:
                return self.sequence, None
            return self.sequence, self.frame


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/frame.jpg', '/stream.mjpg'):
            self.send_error(404)
            return
        capture = self.server.capture
        sequence, frame = capture.next_frame(0)
        if frame is None:
            self.send_error(503, 'Camera unavailable')
            return
        self.connection.settimeout(10)
        try:
            self.send_response(200)
            self.send_header('Cache-Control', 'no-store')
            if self.path == '/frame.jpg':
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
                return
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while frame is not None:
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(frame))
                self.wfile.write(frame)
                self.wfile.write(b'\r\n')
                sequence, frame = capture.next_frame(sequence)
        except (ConnectionError, TimeoutError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='/dev/video20')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18081)
    args = parser.parse_args()
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.capture = Capture()
        server.timeout = 0.25
        command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                   '-f', 'video4linux2', '-i', args.device, '-an', '-c:v', 'mjpeg',
                   '-threads', '1', '-f', 'mpjpeg', '-boundary_tag', 'ffmpeg',
                   '-flush_packets', '1', 'pipe:1']
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            reader = threading.Thread(target=server.capture.read, args=(process.stdout,))
            reader.start()
            try:
                while not stopping.is_set() and reader.is_alive():
                    server.handle_request()
            finally:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                reader.join()
    if not stopping.is_set():
        sys.exit('Camera capture ended')


if __name__ == '__main__':
    main()
