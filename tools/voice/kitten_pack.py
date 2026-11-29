"""Pack the Kitten nano 0.2 graph as OpenVINO IR with native VQF voice entries."""
import argparse
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'asr'))
from onnx_to_vqf import MAGIC, HEADER, ENTRY, aligned, fnv_update


def lower(model):
    graph = model.graph
    nodes = []
    # The exported sequence loop repeats each token index by its predicted duration.
    # Compare frame indices against cumulative end positions to get the same indices.
    for name, value in [('kt_zero', 0), ('kt_one', 1), ('kt_axis', [0]), ('kt_column', [1])]:
        graph.initializer.append(numpy_helper.from_array(np.array(value, dtype='<i8'), name))
    for n in graph.node:
        if n.op_type in ('Loop', 'SequenceEmpty', 'SplitToSequence'):
            continue
        if n.op_type == 'ConcatFromSequence':
            for op, inputs, output in [
                ('CumSum', ['duration', 'kt_zero'], 'kt_ends'),
                ('ReduceSum', ['duration'], 'kt_frames'),
                ('Range', ['kt_zero', 'kt_frames', 'kt_one'], 'kt_range'),
                ('Unsqueeze', ['kt_ends', 'kt_column'], 'kt_threshold'),
                ('GreaterOrEqual', ['kt_range', 'kt_threshold'], 'kt_mask'),
                ('Cast', ['kt_mask'], 'kt_int'),
                ('ReduceSum', ['kt_int', 'kt_axis'], n.output[0]),
            ]:
                attrs = {'keepdims': 0} if op == 'ReduceSum' else {'to': 7} if op == 'Cast' else {}
                nodes.append(helper.make_node(op, inputs, [output], **attrs))
        elif n.op_type == 'Squeeze' and len(n.input) == 1:
            # These three batch-one tensors have exactly one non-singleton axis.
            nodes.append(helper.make_node('Reshape', [n.input[0], '/decoder/generator/reflection_pad/Constant_7_output_0'], list(n.output)))
        elif n.op_type == 'If':
            # Both projection convolutions have one output channel, so the then branch always runs.
            branch = next(a.g for a in n.attribute if a.name == 'then_branch')
            for sub in branch.node:
                if sub.output[0] == branch.output[0].name:
                    sub.output[0] = n.output[0]
                nodes.append(sub)
            graph.initializer.extend(branch.initializer)
        else:
            nodes.append(n)
    producers = {out: n for n in nodes for out in n.output if out}
    seen = set()
    ordered = []

    def visit(name):
        if name not in producers or name in seen:
            return
        node = producers[name]
        seen.update(node.output)
        for arg in node.input:
            visit(arg)
        ordered.append(node)

    for output in graph.output:
        visit(output.name)
    del graph.node[:]
    graph.node.extend(ordered)
    return model


def sections(assets, temp):
    import json
    config = json.loads((assets / 'config.json').read_text())
    if (config['model'], config['version']) != ('kitten-tts-nano-0.2', '0.2'):
        raise ValueError('Expected Kitten nano 0.2')
    # The sequence and conditional rewrites target the exact published graph.
    import hashlib
    raw = (assets / config['model_file']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != '42fa8809db319cd7c4c83b3c501e2313bf90edf610235291cad605e4adcb242d':
        raise ValueError('Unsupported nano 0.2 ONNX graph revision')
    model = lower(onnx.load_from_string(raw))
    ir = ov.Core().read_model(model.SerializeToString())
    xml = temp / 'kitten.xml'
    ov.serialize(ir, xml)
    yield 'kitten.xml', xml.read_bytes(), 6
    yield 'kitten.bin', xml.with_suffix('.bin').read_bytes(), 6
    with np.load(assets / config['voices'], allow_pickle=False) as voices:
        for name in sorted(voices.files):
            a = voices[name]
            if a.shape != (1, 256) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f'Invalid voice embedding {name}')
            yield name, a.astype('<f4', copy=False).tobytes(), 1


def pack(assets, out):
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp)
        entries = list(sections(assets, temp))
        dataoff = aligned(HEADER + ENTRY * len(entries), 4096)
        payload = bytearray()
        directory = bytearray()
        for name, data, kind in entries:
            payload.extend(bytes((-len(payload)) % 64))
            directory.extend(struct.pack('<32sIIIIQQ', name.encode(), kind, 1, len(data) // (4 if kind == 1 else 1), 0, dataoff + len(payload), len(data)))
            payload.extend(data)
        header = bytearray(HEADER)
        struct.pack_into('<IIII16s', header, 0, MAGIC, 8, 1 << 14, len(entries), b'KITTEN-OV-v1')
        struct.pack_into('<QQ', header, 200, dataoff, dataoff + len(payload))
        packed = temp / 'model.vqf'
        with packed.open('wb') as f:
            f.write(header)
            f.write(directory)
            f.write(bytes(dataoff - f.tell()))
            f.write(payload)
            f.write(struct.pack('<Q', fnv_update(fnv_update(14695981039346656037, directory), payload)))
        os.replace(packed, out)
        print(f'{out}: {len(entries)} entries, {out.stat().st_size} bytes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    pack(args.assets, args.out)
