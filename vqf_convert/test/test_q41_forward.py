"""Compare --moe-l0 logits for tokens 4,9 with a dense FP32 tiny-fixture decoder.
Usage: python test_q41_forward.py full.vqf engine-log [engine-log ...]
"""
import struct
import sys
from pathlib import Path
import numpy as np


def unpack(payload, qt, layout, rows, cols):
    if qt in (1, 5):
        return np.frombuffer(payload, '<f4' if qt == 1 else '<f2').astype('f').reshape(rows, cols)
    result = np.empty((rows, cols), 'f')
    for r in range(rows):
        for c in range(cols):
            block = c // 32
            if qt == 41 and layout == 0:
                pos = 20 * (r * (cols // 32) + block)
                scale, bias = struct.unpack_from('<ee', payload, pos)
                q = (payload[pos + 4 + c % 16] >> (4 * (c % 32 >= 16))) & 15
            elif qt == 3 and layout == 3:
                pos = 576 * ((r // 32) * (cols // 32) + block)
                scale, = struct.unpack_from('<e', payload, pos + 2*(r % 32))
                q = ((payload[pos + 64 + 16*(c % 32) + (r % 32)//2] >> (4*(r % 2))) & 15) - 8
                bias = 0
            elif qt == 3 and layout == 1:
                pos = 72 * ((r // 4) * (cols // 32) + block)
                scale, = struct.unpack_from('<e', payload, pos + 2*(r % 4))
                byte = payload[pos+8+(c % 16)//4*16+(r % 4)*4+c % 4] ^ 0x88
                q = ((byte >> (4*(c % 32 >= 16))) & 15) - 8
                bias = 0
            else:
                raise ValueError((qt, layout))
            result[r,c] = scale*q + bias
    return result


def matrices(path):
    data = path.read_bytes()
    out = {}
    for i in range(struct.unpack_from('<I', data, 12)[0]):
        name, qt, rows, cols, layout, off, size = struct.unpack_from('<32s4I2Q', data, 448+i*64)
        name = name.rstrip(b'\0').decode()
        if name in ('q4_q','q4_k','q4_v','q4_o'):
            rows,cols = 2*cols, rows//2
        out[name] = unpack(data[off:off+size],qt,layout,rows,cols)
    return out


def norm(x, weight):
    return x * weight / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + np.float32(1e-6))


def rotate(x, pos):
    angle = pos * 10000 ** (-np.arange(16, dtype='f')/16)
    a,b = np.split(x,2,axis=-1)
    return np.concatenate([a*np.cos(angle)-b*np.sin(angle), b*np.cos(angle)+a*np.sin(angle)],axis=-1)


def softmax(x):
    ex = np.exp(x-x.max(axis=-1,keepdims=True))
    return ex/ex.sum(axis=-1,keepdims=True)


def forward(weights):
    cache = [[],[]]
    def layer(name):
        return np.split(weights[name],2)[l]
    for pos,token in enumerate([4,9]):
        x = weights['token_embed'][token].copy()
        for l in range(2):
            a = norm(x,layer('attn_norm').ravel())
            q,k,v = [layer('q4_'+s) @ a for s in 'qkv']
            q = rotate(norm(q.reshape(2,32),layer('q_norm').ravel()),pos)
            k = rotate(norm(k,layer('k_norm').ravel()),pos)
            cache[l].append((k,v))
            keys,values = map(np.stack,zip(*cache[l]))
            att = softmax(q @ keys.T / np.sqrt(np.float32(32))) @ values
            x += layer('q4_o') @ att.ravel()
            a = norm(x,layer('ffn_norm').ravel())
            logits = layer('moe_router') @ a
            ids = np.argsort(-logits)[:2]
            prefix = 'q41_' if 'q41_gate' in weights else 'q4_'
            for expert,p in zip(ids,softmax(logits[ids])):
                s = slice(32*expert,32*(expert+1))
                g,u = (layer(prefix+n)[s] @ a for n in ('gate','up'))
                x += p*(layer(prefix+'down')[:,s] @ (g/(1+np.exp(-g))*u))
    return weights['q4_lm'] @ norm(x,weights['final_norm'].ravel())


if __name__ == '__main__':
    expected = forward(matrices(Path(sys.argv[1])))
    for path in map(Path,sys.argv[2:]):
        raw = path.read_bytes()
        text = raw.decode('utf-16' if raw.startswith(b'\xff\xfe') else 'utf-8')
        line, = [s for s in text.splitlines() if s.startswith('[L0D] S12_logits_v ')]
        got = np.array(line.split()[2:],dtype='f')
        delta = np.abs(expected-got)
        print(path.name, 'n',len(got),'argmax(ref,engine)',expected.argmax(),got.argmax(),
              'max_abs',delta.max(),'rmse',np.sqrt(np.mean(delta**2)), flush=True)
        # The engine quantizes intermediate activations and KV. Allow that rounding.
        assert got.shape == (128,) and expected.argmax() == got.argmax() and delta.max() < .05
