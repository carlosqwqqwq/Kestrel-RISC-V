"""Validate the native CLI against the original ONNX graph (reference host only)."""
import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort


def validate(native, model, assets):
    config = json.loads((assets / 'config.json').read_text())
    session = ort.InferenceSession(str(assets / config['model_file']), providers=['CPUExecutionProvider'])
    ids = [0, 50, 83, 54, 54, 135, 16, 65, 88, 54, 46, 4, 0]
    with tempfile.TemporaryDirectory() as temp, np.load(assets / config['voices']) as voices:
        wavfile = Path(temp) / 'result.wav'
        for voice in sorted(voices.files):
            lengths = []
            for speed in (1., 1.4):
                subprocess.run([str(native.resolve()), '--model', str(model), '--ids', ','.join(map(str, ids)),
                                '--voice', voice, '--speed', str(speed), '--out', str(wavfile)], check=True)
                with wave.open(str(wavfile)) as w:
                    if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (24000, 1, 2):
                        raise ValueError('Expected mono 24 kHz PCM16')
                    samples = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
                reference, = session.run(['waveform'], {'input_ids': np.array([ids], dtype=np.int64),
                    'style': voices[voice], 'speed': np.array([speed], dtype=np.float32)})
                rms_ratio = float(np.sqrt(np.mean(samples**2) / np.mean(reference**2)))
                frame_ratio = len(samples) / len(reference)
                print(f'{voice} speed={speed} samples={len(samples)} reference={len(reference)} rms_ratio={rms_ratio:.3f}', flush=True)
                if not (0.8 <= frame_ratio <= 1.2 and 0.5 <= rms_ratio <= 2):
                    raise ValueError('Waveform duration or energy outside smoke-test tolerance')
                lengths.append(len(samples))
            if lengths[0] <= lengths[1]:
                raise ValueError(f'Speed control failed for {voice}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'model', 'assets'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    validate(args.native, args.model, args.assets)
