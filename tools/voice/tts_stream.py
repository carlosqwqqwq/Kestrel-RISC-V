"""Private stdin/stdout worker for K1 admin TTS. All integers are little-endian."""
import audioop
import concurrent.futures
import ctypes as ct
from array import array
import unicodedata
import hashlib
import json
from pathlib import Path
import sqlite3
import os
import importlib.util
from contextlib import closing
import re
import struct
import subprocess
import sys
import time

ROOT = Path('/mnt/ssd/kestrel/voice/tts')
U32 = struct.Struct('<I')
MAX_BYTES = 4 * 1024 * 1024


def phrases(text):
    start = 0
    for mark in re.finditer(r'''(?:[。！？!?；;，]+|,(?!\d)|\.+(?=[”’"')\s]|$))[”’"')]*''', text):
        if mark[0].startswith('.') and re.search(
                r'(?i)\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|[A-Za-z])$', text[:mark.start()]):
            continue
        if text[start:mark.start()].strip():
            yield text[start:mark.end()]
            start = mark.end()
    if text[start:].strip():
        yield text[start:]


def read_exact(pipe, n):
    data = pipe.read(n)
    if len(data) != n:
        raise OSError('short model response')
    return data


def send(kind, data=b''):
    out = sys.stdout.buffer
    out.write(kind + U32.pack(len(data)) + data)
    out.flush()


MODEL = ROOT / 'vits-icefall-zh-aishell3'
ESPEAK = Path('/usr/lib/riscv64-linux-gnu/libespeak-ng.so.1')
DATA = ESPEAK.parent / 'espeak-ng-data'
RATE = 8000
ENGLISH = re.compile(r"(?:[0-9]+(?:[.,][0-9]+)*\s+)?[A-Za-z][A-Za-z0-9]*(?:[.'’/+&-][A-Za-z0-9]+)*(?:\s+(?:[A-Za-z0-9]+(?:[.'’/+&,-][A-Za-z0-9]+)*))*")


def sano_settings():
    path = os.getenv('KESTREL_TTS_CONFIG')
    try:
        settings = json.loads(Path(path).read_text(encoding='utf-8')) if path else {}
    except FileNotFoundError:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError('KESTREL_TTS_CONFIG must contain a JSON object')
    if 'sano_tts_enabled' in settings:
        enabled = settings['sano_tts_enabled']
        if type(enabled) is not bool:
            raise ValueError('sano_tts_enabled must be a boolean')
    else:
        directory = ROOT / 'sano'
        enabled = bool(os.getenv('KESTREL_SANO_NATIVE')) or (
            all((directory / name).is_file() for name in
                ('sano_native', 'model.vqf', 'piper-phoneme-config.json'))
            and (directory / 'g2pW').is_dir())
    speed = settings.get('sano_tts_speed', 1)
    if type(speed) not in (int, float) or not 0.5 <= speed <= 2:
        raise ValueError('sano_tts_speed must be a number between 0.5 and 2')
    cpu = settings.get('sano_tts_cpu', -1)
    if type(cpu) is not int or cpu < -1 or (cpu >= 0 and (
            not hasattr(os, 'sched_getaffinity') or cpu not in os.sched_getaffinity(0))):
        raise ValueError('sano_tts_cpu must be -1 or an available Linux CPU')
    return enabled, float(speed), cpu


def language_parts(text, sano=None):
    if sano is None:
        sano = sano_settings()[0]
    sano = sano and re.search(r'[\u3400-\u9fff℃°]', text)
    for phrase in ([text] if sano else phrases(text)):
        if sano:
            # Keep Piper sentence context and original punctuation. Mask the C in
            # Chinese temperatures during language detection only.
            scan = re.sub(r'(\d\s*°\s*)C', r'\1 ', phrase)
        else:
            phrase = scan = unicodedata.normalize('NFKC', phrase)
        ends = 0
        runs = []
        for match in ENGLISH.finditer(scan):
            prefix = phrase[ends:match.start()]
            if prefix.strip():
                runs.append(('zh', prefix))
            runs.append(('en', match[0]))
            ends = match.end()
        suffix = phrase[ends:]
        if runs and not any(c.isalnum() for c in suffix):
            lang, words = runs.pop()
            runs.append((lang, words + suffix))
        elif suffix.strip():
            runs.append(('zh', suffix))
        for lang, words in runs:
            if any(c.isalnum() for c in words):
                yield lang, words.strip()


class English:
    def __init__(self):
        self.lib = ct.CDLL(str(ESPEAK))
        self.rate = self.lib.espeak_Initialize(2, 0, str(DATA.parent).encode(), 0)
        if self.rate <= 0 or self.lib.espeak_SetVoiceByName(b'en-us') or self.lib.espeak_SetParameter(1, 160, 0):
            raise RuntimeError('eSpeak NG voice initialization failed')
        self.pcm = bytearray()
        callback = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p)
        self.callback = callback(self.collect)
        self.lib.espeak_SetSynthCallback(self.callback)
        self.lib.espeak_Synth.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint, ct.c_int, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]

    def collect(self, samples, count, events):
        if samples and count:
            self.pcm.extend(ct.string_at(samples, count * 2))
        return 0

    def generate(self, words):
        raw = words.encode()
        self.pcm.clear()
        if self.lib.espeak_Synth(raw, len(raw)+1, 0, 1, 0, 1, None, None) or not self.pcm:
            raise ValueError('empty eSpeak NG output')
        return audioop.ratecv(self.pcm, 2, 1, self.rate, RATE, None, 1, 2)[0]


def load_frontend(name):
    # The service launches this worker with python -I (no sibling imports).
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    frontend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frontend)
    return frontend


class SanoChinese:
    def __init__(self):
        frontend = load_frontend('sano_frontend')
        directory = ROOT / 'sano'
        self.engine = frontend.Sano(os.getenv('KESTREL_SANO_NATIVE') or directory / 'sano_native',
                                    os.getenv('KESTREL_SANO_MODEL') or directory / 'model.vqf',
                                    os.getenv('KESTREL_SANO_CONFIG'), os.getenv('KESTREL_SANO_G2PW_DIR'))
        self.version = self.engine.version

    def generate(self, words, speed, cpu):
        return audioop.ratecv(self.engine.synthesize(words, speed, cpu), 2, 1, self.engine.rate, RATE, None, 1, 2)[0]


class KittenEnglish:
    def __init__(self):
        frontend = load_frontend('kitten_frontend')
        path = Path(frontend.__file__)
        voice = os.getenv('KESTREL_KITTEN_VOICE', frontend.DEFAULT_VOICE)
        speed = os.getenv('KESTREL_KITTEN_SPEED', '1')
        if os.getenv('KESTREL_KITTEN_ORT_MODEL'):
            self.engine = frontend.KittenORT(os.environ['KESTREL_KITTEN_ORT_MODEL'], voice, speed)
            assets = (self.engine.model, self.engine.voices)
            backend = ('ort-cpu', self.engine.version)
        else:
            self.engine = frontend.Kitten(os.environ['KESTREL_KITTEN_NATIVE'],
                                          os.environ['KESTREL_KITTEN_MODEL'], voice, speed)
            assets = (self.engine.native, self.engine.model)
            backend = 'native'
        self.rate = frontend.RATE
        self.version = [backend, hashlib.sha256(path.read_bytes()).hexdigest(), self.engine.voice, self.engine.speed]
        for asset in assets:
            stat = asset.stat()
            self.version.append((str(asset), stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns))

    def generate(self, words):
        return audioop.ratecv(self.engine.synthesize(words), 2, 1, self.rate, RATE, None, 1, 2)[0]


def join_audio(raw, words):
    # Retain a short breath at punctuation and soften both sides of each join.
    samples = array('h', raw)
    start, end = 0, len(samples)
    while start < end and abs(samples[start]) < 70:
        start += 1
    while end > start and abs(samples[end-1]) < 70:
        end -= 1
    if start == end:
        raise ValueError('silent synthesis')
    samples = samples[max(0, start-40):min(len(samples), end+40)]
    gain = min(2.0, 2200 / max(1, audioop.rms(samples, 2)), 29000 / audioop.max(samples, 2))
    samples = array('h', audioop.mul(samples, 2, gain))
    for i in range(min(32, len(samples)//2)):
        samples[i] = samples[i] * i // 32
        samples[-i-1] = samples[-i-1] * i // 32
    pause = 100 if re.search(r'[.!?。！？][”’\"\')]*$', words) else 60 if words[-1] in ',;:，；：、' else 10
    return samples.tobytes() + bytes(RATE * pause // 1000 * 2)


class Model:
    def __init__(self, first):
        command = [ROOT / 'bin/tts_phrase']
        if first:
            command.append('8')
        self.proc = subprocess.Popen(command, cwd=MODEL,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env={'LANG': 'C.UTF-8', 'LD_LIBRARY_PATH': str(ROOT / 'lib')})
        self.rate, = U32.unpack(read_exact(self.proc.stdout, 4))
        if self.rate != RATE:
            raise ValueError('invalid model rate')

    def generate(self, phrase):
        self.proc.stdin.write(phrase.encode() + b'\n')
        self.proc.stdin.flush()
        pcm = bytearray()
        while True:
            count, = U32.unpack(read_exact(self.proc.stdout, 4))
            if not count:
                return pcm
            if len(pcm) + count * 2 > MAX_BYTES or count > 2048:
                raise ValueError('oversized phrase')
            pcm.extend(read_exact(self.proc.stdout, count * 2))


CACHE_LIMIT = 64 * 1024 * 1024


def generation_version(sano):
    paths = [ESPEAK, *(DATA / name for name in
             ('lang/gmw/en-US', 'lang/gmw/en', 'en_dict', 'phontab', 'phonindex', 'phondata', 'intonations'))]
    if not sano:
        paths.extend([ROOT / 'bin/tts_phrase', *(MODEL / name for name in
                     ('model.onnx', 'tokens.txt', 'lexicon.txt', 'phone.fst', 'date.fst', 'number.fst')),
                     *(ROOT / 'lib').glob('*.so*')])
    assets = []
    for path in sorted(paths):
        st = path.stat()
        assets.append((str(path), st.st_ino, st.st_size, st.st_ctime_ns))
    return ('s16le-mono', RATE, 'aishell3:sid=0,speed=1,cpu=8', 'espeak-ng:en-us,160',
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), assets)


def cache_audio(key, rate=0, pcm=None):
    try:
        with closing(sqlite3.connect(ROOT / 'pcm-cache.sqlite3', timeout=0.1)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS audio (key TEXT PRIMARY KEY, rate INTEGER, pcm BLOB, digest BLOB, used INTEGER)')
            if pcm is None:
                row = db.execute('SELECT rate,pcm,digest FROM audio WHERE key=?', (key,)).fetchone()
                if row:
                    hz, audio, digest = row
                    if (8000 <= hz <= 48000 and 0 < len(audio) <= MAX_BYTES and len(audio) % 2 == 0
                            and hashlib.sha256(audio).digest() == digest):
                        db.execute('UPDATE audio SET used=? WHERE key=?', (time.time_ns(), key))
                        return hz, audio
                    db.execute('DELETE FROM audio WHERE key=?', (key,))
            else:
                db.execute('BEGIN IMMEDIATE')
                total, count = db.execute('SELECT coalesce(sum(length(pcm)),0),count(*) FROM audio').fetchone()
                for old, size in db.execute('SELECT key,length(pcm) FROM audio ORDER BY used').fetchall():
                    if total + len(pcm) <= CACHE_LIMIT and count < 128:
                        break
                    db.execute('DELETE FROM audio WHERE key=?', (old,))
                    total -= size
                    count -= 1
                db.execute('INSERT OR REPLACE INTO audio VALUES (?,?,?,?,?)',
                           (key, rate, pcm, hashlib.sha256(pcm).digest(), time.time_ns()))
    except sqlite3.Error as exc:
        print(f'TTS cache unavailable: {exc}', file=sys.stderr, flush=True)


def generated_chunks(models, pool, parts, settings):
    sano, speed, cpu = settings

    def synth(part):
        lang, words = part
        if lang == 'zh' and sano:
            pcm = models['sano'].generate(words, speed, cpu)
        else:
            if lang not in models:
                models[lang] = English() if lang == 'en' else Model(True)
            pcm = models[lang].generate(words)
        return join_audio(pcm, words), time.monotonic()

    parts = iter(parts)
    part = next(parts, None)
    if part is None:
        raise ValueError('请输入含中文、英文或数字的文字。')
    future = pool.submit(synth, part)
    while future:
        data, completed = future.result()
        part = next(parts, None)
        future = pool.submit(synth, part) if part else None
        for offset in range(0, len(data), 4096):
            yield data[offset:offset+4096]
    yield completed


def stream(rate, chunks, board, start, key, hit):
    pcm = bytearray()
    total = 0
    player = None
    completed = time.monotonic()
    send(b'R', U32.pack(rate))
    try:
        for data in chunks:
            if isinstance(data, float):
                completed = data
                break
            if total == 0:
                send(b'F', U32.pack(round((time.monotonic() - start) * 1000)) + bytes([hit]))
            total += len(data)
            if total > MAX_BYTES:
                raise ValueError('oversized output')
            if not hit:
                pcm.extend(data)
            if board:
                if player is None:
                    player = subprocess.Popen(['/usr/bin/aplay', '-q', '-D', 'default', '-t', 'raw',
                                               '-f', 'S16_LE', '-c', '1', '-r', str(rate),
                                               '--buffer-time=160000'], stdin=subprocess.PIPE, bufsize=0)
                view = memoryview(data)
                while view:
                    view = view[player.stdin.write(view):]
            else:
                send(b'P', data)
        if not total:
            raise ValueError('empty audio')
        send(b'G', U32.pack(round((completed - start) * 1000)))
        if player:
            player.stdin.close()
            if player.wait() != 0:
                raise OSError('ALSA playback failed')
        if not hit:
            cache_audio(key, rate, pcm)
        send(b'D')
    finally:
        if player and player.poll() is None:
            player.kill()
            player.wait()


def main():
    models = {}
    versions = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for line in sys.stdin.buffer:
            start = time.monotonic()
            board = line[:1] == b'B'
            try:
                text = line[1:].decode().rstrip('\n')
                settings = sano_settings()
                sano = settings[0]
                parts = list(language_parts(text, sano))
                if sano not in versions:
                    versions[sano] = generation_version(sano)
                request_version = (versions[sano], settings)
                kitten = os.getenv('KESTREL_KITTEN_ORT_MODEL') or os.getenv('KESTREL_KITTEN_NATIVE')
                if kitten and any(lang == 'en' for lang, _ in parts):
                    if 'en' not in models:
                        models['en'] = KittenEnglish()
                    request_version = (request_version, 'kitten-nano-0.2', models['en'].version)
                if sano and any(lang == 'zh' for lang, _ in parts):
                    if 'sano' not in models:
                        models['sano'] = SanoChinese()
                    request_version = (request_version, 'sano-pinyin', models['sano'].version)
                key = hashlib.sha256(json.dumps([request_version, text]).encode()).hexdigest()
                cached = cache_audio(key)
                if cached:
                    rate, audio = cached
                    chunks = (audio[i:i+4096] for i in range(0, len(audio), 4096))
                else:
                    rate = RATE
                    chunks = generated_chunks(models, pool, parts, settings)
                stream(rate, chunks, board, start, key, bool(cached))
            except Exception as exc:
                print(f'TTS worker: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
                send(b'E', ('K1 合成或 ALSA 默认输出失败。' if board else 'K1 流式合成失败。').encode())
                return


if __name__ == '__main__':
    main()
