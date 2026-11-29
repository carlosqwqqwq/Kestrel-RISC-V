"""English frontend for KittenML/kitten-tts-nano-0.2 and kitten_native."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

# KittenML/KittenTTS tag 0.1, kittentts/onnx_model.py (including duplicates).
SYMBOLS = ('$;:,.!?¡¿—…"«»"" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
           "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ")
INDEX = {symbol: i for i, symbol in enumerate(SYMBOLS)}
VOICES = tuple(f'expr-voice-{i}-{sex}' for i in range(2, 6) for sex in ('m', 'f'))
DEFAULT_VOICE = 'expr-voice-5-m'
RATE = 24000


def token_ids(phones):
    spaced = ' '.join(re.findall(r'\w+|[^\w\s]', phones))
    ids = [INDEX[c] for c in spaced if c in INDEX]
    if not ids or not spaced.strip() or all(i == INDEX[' '] for i in ids):
        raise ValueError('no encodable phonemes')
    if len(ids) > 510:
        raise ValueError('phrase exceeds 512 framed token IDs')
    return [0, *ids, 0]


class Kitten:
    def __init__(self, native, model, voice=DEFAULT_VOICE, speed=1.0):
        self.native, self.model = Path(native).resolve(), Path(model).resolve()
        for path in (self.native, self.model):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.voice, self.speed = voice, float(speed)
        if voice not in VOICES:
            raise ValueError(f'unknown Kitten voice: {voice}')
        if not math.isfinite(self.speed) or self.speed <= 0:
            raise ValueError('speed must be finite and positive')
        try:
            from phonemizer.backend import EspeakBackend
        except ImportError as exc:
            raise RuntimeError('Kitten requires phonemizer and the eSpeak NG library') from exc
        self.phonemizer = EspeakBackend(language='en-us', preserve_punctuation=True, with_stress=True)

    def synthesize(self, text):
        if not text.strip():
            raise ValueError('empty text')
        phones, = self.phonemizer.phonemize([text])
        ids = token_ids(phones)
        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / 'speech.wav'
            subprocess.run([str(self.native), '--model', str(self.model), '--voice', self.voice,
                            '--speed', str(self.speed), '--ids', ','.join(map(str, ids)), '--out', str(wav)],
                           check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=120)
            with wave.open(str(wav), 'rb') as src:
                if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError('expected mono 24 kHz PCM16 WAV')
                count = src.getnframes()
                if not 15000 < count <= 6 * 1024 * 1024:
                    raise ValueError('invalid Kitten waveform length')
                pcm = src.readframes(count)
                if len(pcm) != 2 * count:
                    raise ValueError('truncated Kitten waveform')
                # Official generate() trims raw waveform[5000:-10000] at 24 kHz.
                return pcm[10000:-20000]


class KittenORT:
    """Kitten nano 0.2 with the system eSpeak NG library and ORT CPU."""
    def __init__(self, model, voice=DEFAULT_VOICE, speed=1.0):
        import numpy as np
        import onnxruntime as ort
        self.model = Path(model).resolve(strict=True)
        self.voices = self.model.with_name('voices.npz').resolve(strict=True)
        self.voice, self.speed = voice, float(speed)
        if voice not in VOICES or not math.isfinite(self.speed) or self.speed <= 0:
            raise ValueError('invalid Kitten voice or speed')
        with np.load(self.voices, allow_pickle=False) as voices:
            self.style = np.asarray(voices[voice], dtype=np.float32).reshape(1, 256)
        self.session = None
        self.version = ort.__version__

    def _initialize(self):
        import ctypes as ct
        import onnxruntime as ort
        self.lib = ct.CDLL('libespeak-ng.so.1')
        if self.lib.espeak_Initialize(2, 0, None, 0) <= 0 or self.lib.espeak_SetVoiceByName(b'en-us'):
            raise RuntimeError('Kitten eSpeak NG initialization failed')
        self.lib.espeak_TextToPhonemes.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int]
        self.lib.espeak_TextToPhonemes.restype = ct.c_char_p
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model), options, providers=['CPUExecutionProvider'])

    def synthesize(self, text):
        import ctypes as ct
        import numpy as np
        if self.session is None:
            self._initialize()
        phones = []
        for part in re.split(r'([;:,.!?…])', text.translate(str.maketrans('。！？', '.!?'))):
            if not part.strip():
                continue
            if part in ';:,.!?…':
                phones.append(part)
                continue
            buf = ct.create_string_buffer(part.encode())
            ptr = ct.cast(buf, ct.c_void_p)
            while ptr.value:
                clause = self.lib.espeak_TextToPhonemes(ct.byref(ptr), 1, 2)
                if clause is None:
                    raise ValueError('Kitten phonemization failed')
                phones.append(clause.decode())
        inputs = {'input_ids': np.asarray([token_ids(' '.join(phones))], dtype=np.int64),
                  'style': self.style, 'speed': np.asarray([self.speed], dtype=np.float32)}
        waveform = self.session.run(None, inputs)[0].reshape(-1)
        if not 15000 < waveform.size <= 6 * 1024 * 1024 or not np.isfinite(waveform).all():
            raise ValueError('invalid Kitten waveform')
        return np.clip(np.rint(waveform[5000:-10000] * 32768), -32768, 32767).astype('<i2').tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', required=True)
    parser.add_argument('--model', required=True, help='packed kitten.vqf')
    parser.add_argument('--voice', choices=VOICES, default=DEFAULT_VOICE)
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('text')
    args = parser.parse_args()
    try:
        pcm = Kitten(args.native, args.model, args.voice, args.speed).synthesize(args.text)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            path = Path(temp) / 'result.wav'
            with wave.open(str(path), 'wb') as out:
                out.setparams((1, 2, RATE, 0, 'NONE', ''))
                out.writeframes(pcm)
            os.replace(path, args.out)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, EOFError, wave.Error) as exc:
        parser.exit(1, f'Kitten: {exc}\n')


if __name__ == '__main__':
    main()
