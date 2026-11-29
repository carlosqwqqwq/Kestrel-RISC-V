"""Piper pinyin frontend for sano_native. Requires piper-tts[zh]==1.8.0."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import os
import subprocess
import tempfile
import wave


class Sano:
    def __init__(self, native, model, config=None, g2pw_dir=None):
        from piper.phonemize_chinese import ChinesePhonemizer, GROUP_END_PHONEMES, phonemes_to_ids

        self.group_ends = GROUP_END_PHONEMES

        self.native = Path(native).resolve(strict=True)
        self.model = Path(model).resolve(strict=True)
        config = Path(config) if config else self.model.with_name('piper-phoneme-config.json')
        raw = config.read_bytes()
        settings = json.loads(raw)
        if settings['phoneme_type'] != 'pinyin' or not settings['phoneme_id_map']:
            raise ValueError('Sano requires a Piper pinyin phoneme_id_map')
        self.id_map = settings['phoneme_id_map']
        self.rate = settings['audio']['sample_rate']
        self.encode = phonemes_to_ids
        directory = Path(g2pw_dir or self.model.with_name('g2pW')).resolve()
        self.phonemizer = ChinesePhonemizer(directory)
        self.version = [version('piper-tts'), hashlib.sha256(raw).hexdigest(),
                        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
        for path in (self.native, self.model, *sorted(directory.iterdir())):
            if path.is_file():
                stat = path.stat()
                self.version.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))

    def sentences(self, text):
        for phones in self.phonemizer.phonemize(text):
            if not phones:
                continue
            ids = self.encode(phones, self.id_map)
            if len(ids) <= 432:
                if len(ids) > 2:
                    yield ids
                continue
            # Preserve g2pW's full-sentence readings while bounding native input.
            chunk = []
            group = []
            for index, phone in enumerate(phones):
                group.append(phone)
                if phone not in self.group_ends and index + 1 < len(phones):
                    continue
                if len(self.encode(chunk + group, self.id_map)) > 432:
                    if not chunk or len(self.encode(group, self.id_map)) > 432:
                        raise ValueError('Sano phoneme group exceeds 432 IDs')
                    yield self.encode(chunk, self.id_map)
                    chunk = []
                chunk.extend(group)
                group = []
            if chunk:
                yield self.encode(chunk, self.id_map)

    def synthesize(self, text, speed=1.0, cpu=-1):
        options = []
        if speed != 1.0:
            options.extend(['--speed', str(speed)])
        if cpu != -1:
            options.extend(['--cpu', str(cpu)])
        pcm = bytearray()
        allowed = os.sched_getaffinity(os.getpid()) if hasattr(os, 'sched_getaffinity') else None
        with tempfile.TemporaryDirectory() as temp:
            for index, ids in enumerate(self.sentences(text)):
                # The g2pW runtime can pin the calling thread. Native must inherit the worker's allowed CPUs.
                if allowed is not None:
                    os.sched_setaffinity(0, allowed)
                path = Path(temp) / f'{index}.wav'
                subprocess.run([self.native, self.model, ','.join(map(str, ids)), path, *options],
                               check=True, stdout=subprocess.DEVNULL)
                with wave.open(str(path), 'rb') as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, self.rate):
                        raise ValueError('unexpected sano_native WAV format')
                    frames = wav.getnframes()
                    data = wav.readframes(frames)
                    if not frames or len(data) != 2 * frames:
                        raise ValueError('empty or truncated sano_native WAV')
                    pcm.extend(data)
        if not pcm:
            raise ValueError('no pronounceable text for Sano')
        return pcm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config', help='defaults to piper-phoneme-config.json beside the model')
    parser.add_argument('--g2pw-dir', help='Piper g2pW directory, defaults to g2pW beside the model')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--cpu', type=int, default=-1)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('text')
    args = parser.parse_args()
    engine = Sano(args.native, args.model, args.config, args.g2pw_dir)
    pcm = engine.synthesize(args.text, args.speed, args.cpu)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        path = Path(temp) / 'output.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((1, 2, engine.rate, 0, 'NONE', ''))
            wav.writeframes(pcm)
        os.replace(path, args.out)


if __name__ == '__main__':
    main()
