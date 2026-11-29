"""Pack the zh_CN Root A fp16 weights into a standalone Sano VQF."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'asr'))
from onnx_to_vqf import MAGIC, HEADER, ENTRY, aligned, fnv_update

# Short component prefixes leave room for the complete tensor name in 32 bytes.
COMPONENTS = {'duration': ('d', 20), 'acoustic': ('a', 42), 'decoder': ('v', 46)}


def pack(assets, out, fp32=False, paired=False):
    manifest = json.loads((assets / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['format'], manifest['language'], manifest['weights_file']) != (
            'roota.raw-fp16.v1', 'zh_CN', 'weights.fp16.bin'):
        raise ValueError('Unsupported Sano package')
    raw = (assets / manifest['weights_file']).read_bytes()
    if (len(raw) != manifest['weights_size_bytes'] or len(raw) != 2 * manifest['total_parameters']
            or hashlib.sha256(raw).hexdigest() != manifest['weights_sha256']):
        raise ValueError('Invalid weight blob size, parameter count or SHA-256')
    if not np.isfinite(np.frombuffer(raw, dtype='<f2')).all():
        raise ValueError('Non-finite fp16 weight')
    components = manifest['components']
    if components.keys() != COMPONENTS.keys():
        raise ValueError('Invalid Sano components')
    count = sum(n for _, n in COMPONENTS.values())
    dataoff = aligned(HEADER + ENTRY * count, 4096)
    payload = bytearray()
    directory = bytearray()
    ranges = []
    for component, (prefix, expected) in COMPONENTS.items():
        group = components[component]
        if len(group['tensors']) != expected:
            raise ValueError(f'Invalid {component} tensor count')
        names = set()
        parameters = 0
        for tensor in group['tensors']:
            name = tensor['name']
            key = f'{prefix}.{name}'.encode('ascii')
            if not re.fullmatch(r'[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*', name) or len(key) >= 32 or name in names:
                raise ValueError(f'Invalid or duplicate {component}.{name}')
            names.add(name)
            shape = tensor['shape']
            if tensor['dtype'] != 'float16' or not isinstance(shape, list) or not shape or any(
                    type(d) is not int or d <= 0 for d in shape):
                raise ValueError(f'Invalid dtype or shape for {component}.{name}')
            elements = math.prod(shape)
            parameters += elements
            offset, size = tensor['offset_bytes'], tensor['nbytes']
            if (type(offset) is not int or type(size) is not int or offset < 0 or offset % 2
                    or size != elements * 2 or offset + size > len(raw)):
                raise ValueError(f'Invalid byte range for {component}.{name}')
            data = memoryview(raw)[offset:offset + size]
            if hashlib.sha256(data).hexdigest() != tensor['sha256']:
                raise ValueError(f'SHA-256 mismatch for {component}.{name}')
            ranges.append((offset, offset + size))
            payload.extend(bytes(-len(payload) % 64))
            interleave = (paired and name.endswith('.weight') and name != 'embedding.weight'
                          and not (component == 'decoder' and re.fullmatch(r'up[0-2]\.weight', name))
                          and shape[0] % 2 == 0)
            if interleave or fp32:
                values = np.frombuffer(data, dtype='<f2')
                if interleave:
                    values = values.reshape(shape[0] // 2, 2, -1).transpose(0, 2, 1)
                data = values.astype('<f4' if fp32 else '<f2', copy=False).tobytes()
            directory.extend(struct.pack('<32sIIIIQQ', key, 1 if fp32 else 5, shape[0], math.prod(shape[1:]),
                                         int(interleave), dataoff + len(payload), len(data)))
            payload.extend(data)
        if parameters != group['parameters']:
            raise ValueError(f'Invalid parameter count for {component}')
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError('Overlapping or missing tensor bytes')
        cursor = end
    if cursor != len(raw):
        raise ValueError('Unclaimed tensor bytes')
    header = bytearray(HEADER)
    tag = f"SANO-FP{32 if fp32 else 16}-{'P1' if paired else 'v1'}".encode('ascii')
    struct.pack_into('<IIII16s', header, 0, MAGIC, 9, 1 << 15, count, tag)
    struct.pack_into('<QQ', header, 200, dataoff, dataoff + len(payload))
    checksum = fnv_update(fnv_update(14695981039346656037, directory), payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        packed = Path(tmp) / 'model.vqf'
        with packed.open('wb') as f:
            f.write(header)
            f.write(directory)
            f.write(bytes(dataoff - f.tell()))
            f.write(payload)
            f.write(struct.pack('<Q', checksum))
        os.replace(packed, out)
    print(f'{out}: {count} tensors, {cursor // 2} parameters, {out.stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fp32', action='store_true', help='expand FP16 weights exactly for faster loading')
    parser.add_argument('--paired', action='store_true', help='interleave pairs of convolution output rows')
    args = parser.parse_args()
    pack(args.assets, args.out, fp32=args.fp32, paired=args.paired)
