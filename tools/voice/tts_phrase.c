/* Build against the c-api.h matching the installed sherpa-onnx release. */
#include "c-api.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Private pipe protocol on little-endian K1: sample count, then PCM16. A
 * zero count ends the phrase. Model resources are relative to the fixed cwd. */
static int32_t emit(const float *samples, int32_t n, float progress, void *arg) {
    (void)progress;
    if (n <= 0) return 1;
    /* Apply one gain across this model callback, before splitting into frames. */
    float peak = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        float magnitude = samples[i] < 0 ? -samples[i] : samples[i];
        if (magnitude > peak) peak = magnitude;
    }
    float gain = peak > 0.9f / 3.0f ? 0.9f / peak : 3.0f;
    int16_t pcm[2048];
    for (int i = 0; i < n;) {
        uint32_t count = n - i > 2048 ? 2048 : (uint32_t)(n - i);
        for (uint32_t j = 0; j < count; ++j) {
            float v = samples[i++] * gain;
            pcm[j] = (int16_t)((v < -1 ? -1 : v > 1 ? 1 : v) * 32767);
        }
        if (fwrite(&count, sizeof(count), 1, stdout) != 1 ||
            fwrite(pcm, sizeof(*pcm), count, stdout) != count || fflush(stdout)) return 0;
        *(int *)arg = 1;
    }
    return 1;
}

int main(int argc, char **argv) {
    SherpaOnnxOfflineTtsConfig c = {0};
    c.model.vits.model = "model.onnx";
    c.model.vits.tokens = "tokens.txt";
    c.model.vits.lexicon = "lexicon.txt";
    c.rule_fsts = "phone.fst,date.fst,number.fst";
    c.model.provider = "cpu";
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "8"))) return 1;
    c.model.num_threads = argc == 2 ? 8 : 4;
    c.max_num_sentences = 1;
    const SherpaOnnxOfflineTts *tts = SherpaOnnxCreateOfflineTts(&c);
    if (!tts) return 1;
    uint32_t rate = SherpaOnnxOfflineTtsSampleRate(tts), end = 0;
    if (fwrite(&rate, sizeof(rate), 1, stdout) != 1 || fflush(stdout)) return 1;
    char text[482];
    SherpaOnnxGenerationConfig gen = {0};
    gen.sid = 0; gen.speed = 1; gen.silence_scale = 1;
    while (fgets(text, sizeof(text), stdin)) {
        text[strcspn(text, "\n")] = 0;
        int emitted = 0;
        const SherpaOnnxGeneratedAudio *a = SherpaOnnxOfflineTtsGenerateWithConfig(tts, text, &gen, emit, &emitted);
        if (!a || !a->n || !emitted) return 2;
        SherpaOnnxDestroyOfflineTtsGeneratedAudio(a);
        if (fwrite(&end, sizeof(end), 1, stdout) != 1 || fflush(stdout)) return 3;
    }
    SherpaOnnxDestroyOfflineTts(tts);
    return 0;
}
