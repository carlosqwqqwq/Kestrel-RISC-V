#ifndef KESTREL_SANO_VQF_H
#define KESTREL_SANO_VQF_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <limits>
#include <memory>
#if (defined(__unix__) || defined(__APPLE__)) && !defined(SANO_DISABLE_MMAP)
#define SANO_POSIX_MAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <string>
#include <vector>

namespace sano_vqf_detail {
inline uint64_t little(const uint8_t *p, unsigned width) {
    uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) value |= uint64_t(p[i]) << (8 * i);
    return value;
}

inline uint64_t fnv(uint64_t hash, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) hash = (hash ^ p[i]) * UINT64_C(1099511628211);
    return hash;
}

// The caller rejects NaN and infinity. ldexp also handles binary16 subnormals.
inline float half_to_float(unsigned bits) {
    unsigned exponent = (bits >> 10) & 31, fraction = bits & 1023;
    float value = exponent ? std::ldexp(float(1024 + fraction), int(exponent) - 25)
                           : std::ldexp(float(fraction), -24);
    return bits & 0x8000 ? -value : value;
}
} // namespace sano_vqf_detail

struct SanoTensor {
    std::vector<float> owned;
    std::shared_ptr<const float> mapped;
    size_t count = 0;
    bool paired = false;
    size_t size() const { return count; }
    const float *data() const { return mapped ? mapped.get() : owned.data(); }
};
using SanoWeights = std::map<std::string, SanoTensor>;

inline bool sano_load(const char *path, SanoWeights& weights) {
    using namespace sano_vqf_detail;
    if (!path) return false;
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "requires IEEE binary32");
    const size_t count = 108, header = 448, entry = 64, parameters = 1554284;
    const size_t dataoff = (header + entry * count + 4095) & ~size_t(4095);
    auto valid_length = [&](uint64_t n, size_t width) {
        size_t minimum = dataoff + width * parameters + 8;
        return n >= minimum && n <= minimum + 63 * count;
    };
    std::shared_ptr<const uint8_t> mapping;
#ifdef SANO_POSIX_MAP
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    void *address = MAP_FAILED;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && (valid_length(st.st_size, 2) || valid_length(st.st_size, 4)))
        address = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (address == MAP_FAILED) return false;
    size_t length = static_cast<size_t>(st.st_size);
    mapping.reset(static_cast<const uint8_t*>(address), [length](const uint8_t *base) {
        munmap(const_cast<uint8_t*>(base), length);
    });
    const uint8_t *p = mapping.get();
#else
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::streamoff length = file.tellg();
    if (!valid_length(length, 2) && !valid_length(length, 4)) return false;
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), length)) return false;
    const uint8_t *p = bytes.data();
#endif
    size_t end = length - 8;
    bool pair32 = !std::memcmp(p + 16, "SANO-FP32-P1\0\0\0", 16);
    bool paired = pair32 || !std::memcmp(p + 16, "SANO-FP16-P1\0\0\0", 16);
    bool wide = pair32 || !std::memcmp(p + 16, "SANO-FP32-v1\0\0\0", 16);
    size_t width = wide ? 4 : 2;
    if (!valid_length(length, width)) return false;
    if (little(p, 4) != 0x57465146 || little(p + 4, 4) != 9 || little(p + 8, 4) != (1u << 15) ||
        little(p + 12, 4) != count || (!wide && !paired && std::memcmp(p + 16, "SANO-FP16-v1\0\0\0", 16)) ||
        little(p + 200, 8) != dataoff || little(p + 208, 8) != end) return false;
    uint64_t hash = fnv(UINT64_C(14695981039346656037), p + header, count * entry);
    if (fnv(hash, p + dataoff, end - dataoff) != little(p + end, 8)) return false;

    const uint32_t endian = 1;
    const bool direct = wide && mapping && *reinterpret_cast<const uint8_t*>(&endian) == 1;
    SanoWeights loaded;
    size_t cursor = dataoff, elements[3] = {}, tensors[3] = {};
    const char *const components[] = {"duration", "acoustic", "decoder"};
    for (size_t i = 0; i < count; ++i) {
        const uint8_t *e = p + header + entry * i;
        const uint8_t *nul = static_cast<const uint8_t*>(std::memchr(e, 0, 32));
        int component = e[0] == 'd' ? 0 : e[0] == 'a' ? 1 : e[0] == 'v' ? 2 : -1;
        if (component < 0 || e[1] != '.' || !nul || nul <= e + 2) return false;
        std::string key = std::string(components[component]) +
                          std::string(reinterpret_cast<const char*>(e + 1), nul - e - 1);
        uint64_t rows = little(e + 36, 4), cols = little(e + 40, 4), size = little(e + 56, 8);
        cursor = (cursor + 63) & ~size_t(63);
        bool interleave = paired && rows % 2 == 0 && key.size() >= 7 && key.compare(key.size()-7, 7, ".weight") == 0 &&
                          key.find(".embedding.") == std::string::npos && key.compare(0, 10, "decoder.up") != 0;
        if (little(e + 32, 4) != (wide ? 1u : 5u) || little(e + 44, 4) != unsigned(interleave) || little(e + 48, 8) != cursor ||
            cursor > end || size > end - cursor || size % width || !rows || !cols ||
            rows * cols != size / width) return false;
        auto result = loaded.emplace(key, SanoTensor{});
        if (!result.second) return false;
        auto &values = result.first->second;
        values.paired = interleave;
        values.count = static_cast<size_t>(size / width);
        if (direct) {
            values.mapped = std::shared_ptr<const float>(mapping, reinterpret_cast<const float*>(p + cursor));
            for (size_t j = 0; j < values.count; ++j)
                if (!std::isfinite(values.data()[j])) return false;
        } else {
            values.owned.resize(values.count);
            for (size_t j = 0; j < values.count; ++j) {
                uint32_t bits = uint32_t(little(p + cursor + j * width, width));
                if (wide) {
                    if ((bits & 0x7f800000) == 0x7f800000) return false;
                    std::memcpy(&values.owned[j], &bits, sizeof(bits));
                } else {
                    if ((bits & 0x7c00) == 0x7c00) return false;
                    values.owned[j] = half_to_float(bits);
                }
            }
        }
        cursor += size;
        elements[component] += values.size();
        ++tensors[component];
    }
    if (cursor != end || tensors[0] != 20 || tensors[1] != 42 || tensors[2] != 46 ||
        elements[0] != 132356 || elements[1] != 691207 || elements[2] != 730721) return false;
    weights.swap(loaded);
    return true;
}

#endif
