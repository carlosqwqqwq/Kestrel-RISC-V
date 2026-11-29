"""Exercise the two authorized streaming endpoints and verify replayed PCM."""
import hashlib
import http.client
import struct
import sys
import time
from urllib.parse import urlsplit


def request(url, text, board=False, cancel=False):
    target = urlsplit(url)
    conn = http.client.HTTPConnection(target.netloc, timeout=185)
    start = time.monotonic()
    path = '/admin/api/asr/test/tts/stream' + ('/play' if board else '')
    try:
        conn.request('POST', path, text.encode(), {'Origin': url, 'Referer': url + '/admin/asr'})
        response = conn.getresponse()
        assert response.status == 200, (response.status, response.read(512))
        pcm = bytearray()
        first = None
        while True:
            kind, size = struct.unpack('<cI', response.read(5))
            assert size <= 4096
            data = response.read(size)
            assert len(data) == size
            if kind == b'R':
                rate, = struct.unpack('<I', data)
            elif kind == b'F':
                worker, hit = struct.unpack('<IB', data)
                if board:
                    first = round((time.monotonic() - start) * 1000)
                    if cancel:
                        return hit
            elif kind == b'P':
                assert not board and data and not len(data) % 2
                if first is None:
                    first = round((time.monotonic() - start) * 1000)
                    if cancel:
                        return hit
                pcm.extend(data)
            elif kind == b'E':
                raise RuntimeError(data.decode())
            elif kind == b'D':
                break
        assert first is not None and 8000 <= rate <= 48000
        if not board:
            assert max(abs(x[0]) for x in struct.iter_unpack('<h', pcm)) > 100
        digest = hashlib.sha256(pcm).hexdigest() if pcm else '-'
        print(text, 'board' if board else 'browser', 'hit', hit, 'worker_ms', worker,
              'client_ms', first, 'Hz', rate, 'bytes', len(pcm), 'audio_s', len(pcm)/(2*rate) if pcm else '-',
              'total_s', round(time.monotonic()-start, 3), digest, flush=True)
        return hit, rate, digest
    finally:
        conn.close()


if __name__ == '__main__':
    url = sys.argv[1].rstrip('/')
    for text in ('当前温度是23度。', '系统已就绪，请说出指令。', 'Ready. Please speak.'):
        initial = request(url, text)
        assert request(url, text) == (1, *initial[1:])
        assert request(url, text, board=True)[0] == 1
    text = '设备检查，Audio check ' + str(time.time_ns())[-5:] + '。请稍候。正在检查连接。'
    assert request(url, text, cancel=True) == 0
    time.sleep(1)
    initial = request(url, text)
    assert initial[0] == 0
    assert request(url, text, board=True, cancel=True) == 1
    time.sleep(1)
    assert request(url, text) == (1, *initial[1:])
    print('Cancellation and cross-process replay passed.', flush=True)
