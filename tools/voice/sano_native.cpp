// zh_CN Root-A inference. Graph and hint order follow Ampixa/sanoTTS,
// sanotts/models.py (release 0.5.8), duration_forward through decoder_forward.
#include "sano_vqf.h"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifdef __linux__
#include <sched.h>
#endif

namespace {
using Weights = SanoWeights;
struct Signal {
    int frames;
    std::vector<float> data; // channel-major
    Signal(int channels, int length) : frames(length), data(size_t(channels) * length) {}
    int channels() const { return int(data.size() / frames); }
    float *row(int c) { return data.data() + size_t(c) * frames; }
    const float *row(int c) const { return data.data() + size_t(c) * frames; }
};

const float *tensor(const Weights& w, const std::string& name, size_t size) {
    auto it = w.find(name);
    if (it == w.end() || it->second.size() != size)
        throw std::runtime_error("missing or invalid tensor " + name);
    return it->second.data();
}

#if defined(__riscv_vector) && __riscv_xlen == 64 && !defined(SANO_DISABLE_RVV_CONV)
// Process two output rows together, sharing input loads. Each accumulator
// retains its time tile across the entire input-channel and tap reduction.
struct ConvTile {
    int frames, inputs, kernel, dilation, length;
    float bias0, bias1;
};
extern "C" void sano_conv_tiles(float*, float*, const float*, const float*, const float*, const ConvTile*);
extern "C" void sano_conv_pairs(float*, float*, const float*, const float*, const float*, const ConvTile*);
asm(R"(
.text
.macro sano_tile name, paired
.balign 4
.local \name
.type \name,@function
\name:
    lw t6, 16(a5)
    lw t5, 12(a5)
    slli t5, t5, 2
    lw a6, 0(a5)
    slli a6, a6, 2
    lw t0, 8(a5)
    mul t0, t0, t5
    sub a6, a6, t0  # channel stride minus distance advanced by all taps
    flw ft0, 20(a5)
    flw ft1, 24(a5)
1:
    vsetvli a7, t6, e32, m8, ta, ma
    vfmv.v.f v8, ft0
    vfmv.v.f v16, ft1
    mv t0, a2
    mv t1, a3
    mv t2, a4
    lw t3, 4(a5)
2:
    lw t4, 8(a5)
3:
    vle32.v v24, (t0)
    flw ft2, 0(t1)
.if \paired
    flw ft3, 4(t1)
.else
    flw ft3, 0(t2)
.endif
    vfmacc.vf v8, ft2, v24
    vfmacc.vf v16, ft3, v24
    add t0, t0, t5
.if \paired
    addi t1, t1, 8
.else
    addi t1, t1, 4
    addi t2, t2, 4
.endif
    addi t4, t4, -1
    bnez t4, 3b
    add t0, t0, a6
    addi t3, t3, -1
    bnez t3, 2b
    vse32.v v8, (a0)
    vse32.v v16, (a1)
    sub t6, t6, a7
    slli a7, a7, 2
    add a0, a0, a7
    add a1, a1, a7
    add a2, a2, a7
    bnez t6, 1b
    ret
.size \name, .-\name
.endm
sano_tile sano_conv_tiles, 0
sano_tile sano_conv_pairs, 1
)");
#endif

Signal conv(const Weights& w, const std::string& name, const Signal& x, int outputs,
            int kernel, int dilation = 1) {
    int inputs = x.channels(), n = x.frames;
    const auto& filter = w.at(name + ".weight");
    if (filter.size() != size_t(outputs) * inputs * kernel || (filter.paired && outputs % 2))
        throw std::runtime_error("invalid convolution tensor " + name);
    const float *weight = filter.data();
    const auto& bias = tensor(w, name + ".bias", outputs);
    Signal y(outputs, n);
    auto scalar_range = [&](int o, int begin, int end) {
        float *dst = y.row(o);
        std::fill(dst + begin, dst + end, bias[o]);
        for (int i = 0; i < inputs; ++i) {
            const float *src = x.row(i);
            for (int k = 0; k < kernel; ++k) {
                int offset = (k - kernel / 2) * dilation;
                int tap = i * kernel + k;
                float v = filter.paired ? weight[((o / 2) * inputs * kernel + tap) * 2 + o % 2]
                                        : weight[o * inputs * kernel + tap];
                for (int t = std::max(begin, -offset); t < std::min(end, n - offset); ++t)
                    dst[t] += v * src[t + offset];
            }
        }
    };
    int o = 0;
#if defined(__riscv_vector) && __riscv_xlen == 64 && !defined(SANO_DISABLE_RVV_CONV)
    const int left = kernel / 2 * dilation, right = (kernel - 1 - kernel / 2) * dilation;
    if (n > left + right) {
        for (; o + 1 < outputs; o += 2) {
            const ConvTile tile{n, inputs, kernel, dilation, n - left - right, bias[o], bias[o + 1]};
            const float *w0 = weight + size_t(o) * inputs * kernel;
            auto tiles = filter.paired ? sano_conv_pairs : sano_conv_tiles;
            tiles(y.row(o) + left, y.row(o + 1) + left, x.row(0),
                            w0, w0 + inputs * kernel, &tile);
            for (int c = o; c < o + 2; ++c) {
                if (left) scalar_range(c, 0, left);
                if (right) scalar_range(c, n - right, n);
            }
        }
    }
#endif
    for (; o < outputs; ++o) scalar_range(o, 0, n);
    return y;
}

void add(Signal& dst, const Signal& src, float scale = 1) {
    for (size_t i = 0; i < dst.data.size(); ++i) dst.data[i] += src.data[i] * scale;
}
void leaky(Signal& x, float slope) {
    for (float& v : x.data) if (v < 0) v *= slope;
}
void blocks(const Weights& w, const std::string& prefix, Signal& x, int depth) {
    for (int i = 0; i < depth; ++i) {
        std::string name = prefix + std::to_string(i);
        Signal h = conv(w, name + ".net.0", x, x.channels(), 5);
        for (float& v : h.data) v /= 1.f + std::exp(-v);
        add(x, conv(w, name + ".net.2", h, x.channels(), 5), tensor(w, name + ".scale", 1)[0]);
    }
}
float position(int i, int n) { return float(i) / std::max(1, n - 1); }
Signal embed(const Weights& w, const std::string& name, const std::vector<int>& ids,
             int hidden, int hints) {
    const auto& table = tensor(w, name + ".embedding.weight", 73 * hidden);
    Signal x(hidden + hints, int(ids.size()));
    for (int t = 0; t < x.frames; ++t) {
        int id = ids[t] >= 0 && ids[t] < 73 ? ids[t] : 59; // official clamp_ids_to_vocab
        for (int c = 0; c < hidden; ++c) x.row(c)[t] = table[id * hidden + c];
        x.row(hidden)[t] = position(t, x.frames);
    }
    return x;
}
std::vector<int> durations(const Weights& w, const std::vector<int>& ids, float speed) {
    Signal x = embed(w, "duration", ids, 64, 3);
    std::fill_n(x.row(65), x.frames, float(std::log1p(double(x.frames)) / std::log1p(432.0)));
    std::fill_n(x.row(66), x.frames, 1.f);
    x = conv(w, "duration.input_proj", x, 64, 1);
    blocks(w, "duration.blocks.", x, 3);
    x = conv(w, "duration.output", x, 1, 1);
    std::vector<int> d;
    for (float v : x.data) {
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite log duration");
        d.push_back(int(std::nearbyint(std::max(1.f, std::min(80.f, std::exp(v) / speed)))));
    }
    return d;
}
Signal acoustic(const Weights& w, const std::vector<int>& ids, const std::vector<int>& d) {
    Signal x = embed(w, "acoustic", ids, 96, 2);
    double denominator = std::log1p(double(*std::max_element(d.begin(), d.end())));
    for (int i = 0; i < x.frames; ++i) x.row(97)[i] = float(std::log1p(double(d[i])) / denominator);
    x = conv(w, "acoustic.token_input_proj", x, 96, 1);
    blocks(w, "acoustic.token_blocks.", x, 3);
    Signal frames(99, std::accumulate(d.begin(), d.end(), 0));
    int t = 0;
    for (int i = 0; i < x.frames; ++i) {
        for (int c = 0; c < 96; ++c) std::fill_n(frames.row(c) + t, d[i], x.row(c)[i]);
        for (int j = 0; j < d[i]; ++j, ++t) {
            frames.row(96)[t] = position(t, frames.frames);
            frames.row(97)[t] = position(i, x.frames);
            frames.row(98)[t] = position(j, d[i]);
        }
    }
    x = conv(w, "acoustic.frame_input_proj", frames, 96, 1);
    blocks(w, "acoustic.frame_blocks.", x, 4);
    return conv(w, "acoustic.output", x, 192, 1);
}

Signal upsample(const Weights& w, const std::string& name, const Signal& x, int outputs, int stride) {
    int inputs = x.channels(), kernel = 2 * stride;
    const auto& weights = tensor(w, name + ".weight", size_t(inputs) * outputs * kernel);
    const auto& biases = tensor(w, name + ".bias", outputs);
    Signal y(outputs, x.frames * stride);
    for (int o = 0; o < outputs; ++o) {
        float *dst = y.row(o);
        std::fill_n(dst, y.frames, biases[o]);
        for (int i = 0; i < inputs; ++i) {
            const float *filter = &weights[(i * outputs + o) * kernel];
            for (int t = 0; t < x.frames; ++t) {
                int start = t * stride - stride / 2;
                for (int k = std::max(0, -start); k < std::min(kernel, y.frames - start); ++k)
                    dst[start + k] += x.row(i)[t] * filter[k];
            }
        }
    }
    return y;
}
Signal decode(const Weights& w, const Signal& latent) {
    Signal x = conv(w, "decoder.pre", latent, 160, 7);
    const int channels[] = {80, 40, 20}, strides[] = {8, 8, 4}, dilation2[] = {2, 6, 12};
    for (int stage = 0; stage < 3; ++stage) {
        std::string index = std::to_string(stage);
        leaky(x, .1f);
        x = upsample(w, "decoder.up" + index, x, channels[stage], strides[stage]);
        Signal activated = x, sum(x.channels(), x.frames);
        leaky(activated, .1f);
        for (int b = 0; b < 3; ++b) {
            std::string name = "decoder.res" + index + ".0.blocks." + std::to_string(b);
            int k = 3 + 2 * b;
            Signal h = conv(w, name + ".conv1", activated, x.channels(), k, 1 + b);
            add(h, x);
            add(sum, h);
            leaky(h, .1f);
            add(sum, conv(w, name + ".conv2", h, x.channels(), k, dilation2[b]));
        }
        for (float& v : sum.data) v /= 3.f;
        x = std::move(sum);
    }
    leaky(x, .01f);
    x = conv(w, "decoder.post", x, 1, 7);
    for (float& v : x.data) {
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite decoder output");
        v = std::tanh(v);
    }
    return x;
}

std::vector<int> parse_ids(const std::string& text) {
    std::vector<int> ids;
    size_t start = 0;
    for (;;) {
        size_t end = text.find(',', start);
        std::string token = text.substr(start, end - start);
        size_t pos = 0;
        int value = std::stoi(token, &pos);
        if (pos != token.size()) throw std::runtime_error("invalid phoneme ID");
        ids.push_back(value);
        if (ids.size() > size_t(std::numeric_limits<int>::max() / (80 * 256)))
            throw std::runtime_error("utterance too large");
        if (end == std::string::npos) return ids;
        start = end + 1;
    }
}
void little(std::ostream& out, uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.put(char((value >> (8 * i)) & 255));
}
void wav(const char *path, const Signal& audio) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t bytes = uint32_t(audio.frames) * 2;
    out.write("RIFF", 4); little(out, 36 + bytes, 4); out.write("WAVEfmt ", 8);
    little(out, 16, 4); little(out, 1, 2); little(out, 1, 2); little(out, 22050, 4);
    little(out, 44100, 4); little(out, 2, 2); little(out, 16, 2);
    out.write("data", 4); little(out, bytes, 4);
    for (float v : audio.data) little(out, uint16_t(std::lround(v * 32767.f)), 2);
    out.close();
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 4 || argc % 2 != 0) {
        std::fprintf(stderr, "usage: sano_native MODEL.vqf IDS_COMMA OUTPUT.wav [--speed 0.5..2] [--cpu ID]\n");
        return 2;
    }
    try {
        double speed = 1.0;
        int cpu = -1;
        for (int i = 4; i < argc; i += 2) {
            std::string option = argv[i], value = argv[i + 1];
            size_t end = 0;
            if (option == "--speed") {
                speed = std::stod(value, &end);
                if (!(speed >= 0.5 && speed <= 2.0)) throw std::runtime_error("speed outside [0.5, 2]");
            } else if (option == "--cpu") {
                cpu = std::stoi(value, &end);
                if (cpu < -1) throw std::runtime_error("invalid CPU");
            } else throw std::runtime_error("unknown option " + option);
            if (end != value.size()) throw std::runtime_error("invalid value for " + option);
        }
        if (cpu >= 0) {
#ifdef __linux__
            cpu_set_t allowed;
            if (cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof(allowed), &allowed) || !CPU_ISSET(cpu, &allowed))
                throw std::runtime_error("CPU unavailable");
            CPU_ZERO(&allowed);
            CPU_SET(cpu, &allowed);
            if (sched_setaffinity(0, sizeof(allowed), &allowed)) throw std::runtime_error("could not bind CPU");
#else
            throw std::runtime_error("CPU affinity requires Linux");
#endif
        }
        auto ids = parse_ids(argv[2]);
        Weights weights;
        if (!sano_load(argv[1], weights)) throw std::runtime_error("could not load Sano VQF");
        auto d = durations(weights, ids, float(speed));
        wav(argv[3], decode(weights, acoustic(weights, ids, d)));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sano_native: %s\n", e.what());
        return 1;
    }
    return 0;
}
