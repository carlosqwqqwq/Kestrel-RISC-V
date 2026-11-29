#include <stdint.h>
#include <stdlib.h>
#include "c-api.h"

typedef struct {
    const SherpaOnnxOnlineRecognizer *model;
    const SherpaOnnxOnlineStream *stream;
    const SherpaOnnxOnlineRecognizerResult *result;
} Zipformer;

void zipformer_end(Zipformer *z) {
    if (z->result) SherpaOnnxDestroyOnlineRecognizerResult(z->result);
    if (z->stream) SherpaOnnxDestroyOnlineStream(z->stream);
    z->result = NULL;
    z->stream = NULL;
}

void zipformer_close(Zipformer *z) {
    if (!z) return;
    zipformer_end(z);
    SherpaOnnxDestroyOnlineRecognizer(z->model);
    free(z);
}

Zipformer *zipformer_open(const char *encoder, const char *decoder, const char *joiner,
                          const char *tokens, int threads, float endpoint_s) {
    SherpaOnnxOnlineRecognizerConfig c = {0};
    c.model_config.transducer.encoder = encoder;
    c.model_config.transducer.decoder = decoder;
    c.model_config.transducer.joiner = joiner;
    c.model_config.tokens = tokens;
    c.model_config.provider = "cpu";
    c.model_config.num_threads = threads;
    c.feat_config.sample_rate = 16000;
    c.feat_config.feature_dim = 80;
    c.decoding_method = "greedy_search";
    c.enable_endpoint = 1;
    c.rule1_min_trailing_silence = 2.4f;
    c.rule2_min_trailing_silence = endpoint_s;
    c.rule3_min_utterance_length = 20;
    Zipformer *z = calloc(1, sizeof(*z));
    if (!z) return NULL;
    z->model = SherpaOnnxCreateOnlineRecognizer(&c);
    if (!z->model) { free(z); return NULL; }
    return z;
}

int zipformer_start(Zipformer *z) {
    zipformer_end(z);
    z->stream = SherpaOnnxCreateOnlineStream(z->model);
    return z->stream ? 0 : -1;
}

static void decode(Zipformer *z) {
    while (SherpaOnnxIsOnlineStreamReady(z->model, z->stream))
        SherpaOnnxDecodeOnlineStream(z->model, z->stream);
}

// The returned text is owned by z until its next update or end.
const char *zipformer_update(Zipformer *z, const uint8_t *pcm, size_t bytes,
                             int finish, int *endpoint) {
    if (!z->stream || bytes % 2) return NULL;
    float samples[1600];
    while (bytes) {
        size_t n = bytes / 2;
        if (n > 1600) n = 1600;
        for (size_t i = 0; i < n; ++i) {
            int s = pcm[2*i] | (pcm[2*i+1] << 8);
            samples[i] = (s >= 32768 ? s - 65536 : s) / 32768.0f;
        }
        SherpaOnnxOnlineStreamAcceptWaveform(z->stream, 16000, samples, (int)n);
        decode(z);
        pcm += 2*n;
        bytes -= 2*n;
    }
    if (finish) {
        // Supply right context for the final encoder chunk before draining it.
        static const float tail[8000] = {0};
        SherpaOnnxOnlineStreamAcceptWaveform(z->stream, 16000, tail, 8000);
        SherpaOnnxOnlineStreamInputFinished(z->stream);
        decode(z);
    }
    if (z->result) SherpaOnnxDestroyOnlineRecognizerResult(z->result);
    z->result = SherpaOnnxGetOnlineStreamResult(z->model, z->stream);
    *endpoint = SherpaOnnxOnlineStreamIsEndpoint(z->model, z->stream);
    return z->result ? z->result->text : NULL;
}
