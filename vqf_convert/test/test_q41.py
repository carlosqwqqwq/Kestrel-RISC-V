"""Build a tiny F32 MoE and check both converter paths against the ggml reference formula.

Usage: python test_q41.py <converter> <artifact-directory>
"""
import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

DIM, MF, NE, NL, VOCAB = 64, 32, 3, 2, 128
ggml_ref = None


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def reference(x):
    # quantize_row_q4_1_ref uses float32 operations and FP16 conversion only for storage.
    m = min(x)
    d = f32(f32(max(x) - m) / 15)
    inv = f32(1 / d) if d else 0
    q = [min(15, int(f32(f32(f32(v - m) * inv) + 0.5))) for v in x]
    block = struct.pack('<ee', d, m) + bytes(a | b << 4 for a, b in zip(q[:16], q[16:]))
    if ggml_ref is not None:
        encoded = ctypes.create_string_buffer(20)
        ggml_ref((ctypes.c_float * 32)(*x), encoded, 32)
        assert encoded.raw == block
    return block


def fixture(model, edge=False):
    model.mkdir(exist_ok=True)
    config = dict(model_type='qwen3_moe', architectures=['Qwen3MoeForCausalLM'],
                  hidden_size=DIM, head_dim=32, num_attention_heads=2, num_key_value_heads=1,
                  num_hidden_layers=NL, intermediate_size=128, num_experts=NE, num_experts_per_tok=2,
                  moe_intermediate_size=MF, max_position_embeddings=128, vocab_size=VOCAB,
                  bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
                  rope_theta=10000, rms_norm_eps=1e-6, norm_topk_prob=True)
    (model/'config.json').write_text(json.dumps(config))
    rng = random.Random(41)
    payload, header, expected = bytearray(), {}, {p: bytearray() for p in ('gate', 'up', 'down')}

    def put(name, shape, expert=False):
        values = [f32(1.0 if 'norm.weight' in name else rng.uniform(-0.125, 0.125)) for _ in range(math.prod(shape))]
        if expert and edge:
            blocks = [[0.0]*32, [-3.25]*32, [1+2**-11]*32, [1+3*2**-11]*32,
                      [2**-25]*32, [3*2**-25]*32, [-65504.0, 65504.0]*16,
                      [0.0, 15*(1+2**-11)]*16, [0.0, 15*(1+3*2**-11)]*16,
                      [0.0, 0.5, 1.5, 15.0]*8]
            for i, block in enumerate(blocks):
                values[32*i:32*(i+1)] = block
        start = len(payload)
        payload.extend(struct.pack(f'<{len(values)}f', *values))
        header[name] = dict(dtype='F32', shape=shape, data_offsets=[start, len(payload)])
        return values

    put('model.embed_tokens.weight', [VOCAB, DIM])
    put('model.norm.weight', [DIM])
    put('lm_head.weight', [VOCAB, DIM])
    for layer in range(NL):
        prefix = f'model.layers.{layer}.'
        for name in ('input_layernorm', 'post_attention_layernorm'):
            put(prefix+name+'.weight', [DIM])
        for name, shape in [('q_proj', [64,DIM]), ('k_proj', [32,DIM]), ('v_proj', [32,DIM]),
                            ('o_proj', [DIM,64]), ('q_norm', [32]), ('k_norm', [32])]:
            put(prefix+'self_attn.'+name+'.weight', shape)
        put(prefix+'mlp.gate.weight', [NE,DIM])
        for p in expected:
            experts = [put(prefix+f'mlp.experts.{e}.{p}_proj.weight',
                           [DIM, MF] if p == 'down' else [MF,DIM], True) for e in range(NE)]
            rows = [v[r*MF:(r+1)*MF] for r in range(DIM) for v in experts] if p == 'down' else experts
            for row in rows:
                for i in range(0,len(row),32):
                    expected[p].extend(reference(row[i:i+32]))
    hdr = json.dumps(header, separators=(',', ':')).encode()
    hdr += b' ' * (-len(hdr) % 8)
    (model/'model.safetensors').write_bytes(struct.pack('<Q',len(hdr))+hdr+payload)
    return expected


def toc(data):
    _, version, _, n = struct.unpack_from('<4I',data)
    out = {}
    for i in range(n):
        nm, qt, rows, cols, layout, off, size = struct.unpack_from('<32s4I2Q',data,448+64*i)
        assert off % 64 == 0 and off+size <= len(data)-8
        out[nm.rstrip(b'\0').decode()] = (qt, rows, cols, layout, data[off:off+size])
    h = 0xcbf29ce484222325
    for b in data[448:448+64*n] + data[4096:-8]:
        h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    assert h == struct.unpack('<Q',data[-8:])[0]
    return version, out


def run(exe, root, edge=False):
    model = root/'model'
    expected = fixture(model, edge)
    def convert(name, mode, *extra):
        out = root/(name+'.vqf')
        subprocess.run([exe,'--model',model,'--convert-vqf',out,'--wmode',mode,*extra], check=True)
        return out.read_bytes()
    full = convert('full','q4_1')
    assert full == convert('stream','q4_1','--stream')
    version, tensors = toc(full)
    assert version == 41
    _, baseline = toc(convert('q4','q4'))
    for p, values in expected.items():
        qt, rows, cols, layout, payload = tensors.pop('q41_'+p)
        _, rr, cc, _, _ = baseline.pop('q4_'+p)
        assert (qt, rows, cols, layout) == (41, rr, cc, 0)
        assert len(payload) == rows*cols//32*20 and payload == values
    assert tensors == baseline
    print(f'{root}: {len(full)} bytes, SHA256 {hashlib.sha256(full).hexdigest()}')


def check_rejections(exe, root):
    model, out = root/'model', root/'invalid.vqf'
    cfg_file, st_file = model/'config.json', model/'model.safetensors'
    cfg, raw = json.loads(cfg_file.read_text()), st_file.read_bytes()

    def reject(*opts):
        for flags in ([], ['--stream']):
            cmd = [exe, '--model', model, '--convert-vqf', out, '--wmode', 'q4_1', *flags, *opts]
            result = subprocess.run(cmd, capture_output=True)
            assert result.returncode in (1, 2) and not out.exists(), result.stderr

    for change in ({'model_type': 'mixtral'}, {'moe_intermediate_size': 31},
                   {'num_experts_per_tok': 4}, {'num_shared_experts': 1}):
        cfg_file.write_text(json.dumps(cfg | change))
        reject()
    cfg_file.write_text(json.dumps(cfg))
    reject('--ep')
    reject('--asr-w8')
    size, = struct.unpack_from('<Q', raw)
    header = json.loads(raw[8:8+size])
    expert = header['model.layers.1.mlp.experts.2.down_proj.weight']
    expert['shape'].reverse()
    h = json.dumps(header).encode()
    st_file.write_bytes(struct.pack('<Q', len(h))+h+raw[8+size:])
    reject()
    for x in (float('nan'), float('inf'), -65520.0):
        payload = bytearray(raw)
        struct.pack_into('<f', payload, 8+size+expert['data_offsets'][0], x)
        st_file.write_bytes(payload)
        reject()


if __name__ == '__main__':
    exe, root = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    if len(sys.argv) > 3:
        ggml_ref = ctypes.CDLL(str(Path(sys.argv[3]).resolve())).quantize_row_q4_1_ref
        ggml_ref.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64]
        ggml_ref.restype = None
    root.mkdir(parents=True,exist_ok=True)
    run(exe, root)
    with tempfile.TemporaryDirectory() as temp:
        run(exe, Path(temp), True)
        check_rejections(exe, Path(temp))
