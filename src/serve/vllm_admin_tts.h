/* Included by vllm_admin.c after the ASR authorization and WAV helpers. */
#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#define TTS_ROOT "/mnt/ssd/kestrel/voice/tts"
#define TTS_MODEL TTS_ROOT "/vits-melo-tts-zh_en/"
static pthread_mutex_t tts_lock = PTHREAD_MUTEX_INITIALIZER;

static int tts_valid_text(const unsigned char *s, size_t len) {
    int count = 0, visible = 0;
    for (size_t i = 0; i < len;) {
        unsigned cp = s[i++];
        if (cp >= 0x80) {
            if (cp < 0xc2 || cp > 0xf4) return 0;
            unsigned extra = cp < 0xe0 ? 1 : cp < 0xf0 ? 2 : 3;
            if (len - i < extra) return 0;
            cp &= 0x7f >> (extra + 1);
            for (unsigned j = 0; j < extra; ++j) {
                if ((s[i] & 0xc0) != 0x80) return 0;
                cp = (cp << 6) | (s[i++] & 0x3f);
            }
            if ((extra == 2 && cp < 0x800) || (extra == 3 && cp < 0x10000) ||
                cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return 0;
        }
        if (++count > 120 || cp < 32 || (cp >= 127 && cp <= 159)) return 0;
        if (cp != ' ' && cp != 0x3000) visible = 1;
    }
    return visible;
}

static int tts_run(char *const args[], char *const env[], FILE *out, int timeout_ms) {
    int fd = fileno(out);
    long maxfd = sysconf(_SC_OPEN_MAX);
    pid_t pid = fork();
    if (pid < 0) return 503;
    if (!pid) {
        struct rlimit cap = {ASR_WAV_MAX, ASR_WAV_MAX}, core = {0, 0};
        int sink = open("/dev/null", O_RDWR);
        if (sink < 0 || dup2(sink, 0) < 0 || dup2(sink, 1) < 0 || dup2(sink, 2) < 0 ||
            dup2(fd, 3) < 0 || fcntl(3, F_SETFD, 0) < 0 || setrlimit(RLIMIT_FSIZE, &cap) ||
            setrlimit(RLIMIT_CORE, &core)) _exit(127);
#ifdef SYS_close_range
        if (syscall(SYS_close_range, 4u, ~0u, 0) < 0)
#endif
            for (long i = 4; i < maxfd; ++i) close((int)i);
        execve(args[0], args, env);
        _exit(127);
    }
    int status;
    int64_t deadline = asr_millis() + timeout_ms;
    while (asr_millis() < deadline) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) return WIFEXITED(status) && !WEXITSTATUS(status) ? 200 : 503;
        if (r < 0 && errno != EINTR) return 503;
        poll(NULL, 0, 25);
    }
    kill(pid, SIGKILL);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
    return 504;
}
#endif

static int sano_enabled_default(void) {
#ifdef __linux__
    const char *native = getenv("KESTREL_SANO_NATIVE");
    if (native && *native) return 1;
    const char *files[] = {TTS_ROOT "/sano/sano_native", TTS_ROOT "/sano/model.vqf",
                           TTS_ROOT "/sano/piper-phoneme-config.json"};
    struct stat st;
    for (size_t i = 0; i < sizeof(files)/sizeof(*files); ++i)
        if (stat(files[i], &st) || !S_ISREG(st.st_mode)) return 0;
    return !stat(TTS_ROOT "/sano/g2pW", &st) && S_ISDIR(st.st_mode);
#else
    return 0;
#endif
}

static int sano_cpu_valid(double cpu) {
    if (cpu == -1) return 1;
#ifdef __linux__
    cpu_set_t mask;
    return cpu >= 0 && cpu < CPU_SETSIZE && cpu == (int)cpu &&
           sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_ISSET((int)cpu, &mask);
#else
    return 0;
#endif
}

static const char *sano_fields_error(const VJson *fields) {
    if (!fields || fields->type != VJ_OBJECT || fields->u.obj.n != SANO_COUNT)
        return "expected sano_tts_enabled, sano_tts_speed and sano_tts_cpu";
    const VJson *enabled = vjson_obj_get(fields, "sano_tts_enabled");
    const VJson *speed = vjson_obj_get(fields, "sano_tts_speed");
    const VJson *cpu = vjson_obj_get(fields, "sano_tts_cpu");
    if (!enabled || enabled->type != VJ_BOOL) return "sano_tts_enabled must be boolean";
    if (!speed || speed->type != VJ_NUMBER || !(speed->u.number >= 0.5 && speed->u.number <= 2))
        return "sano_tts_speed must be a number between 0.5 and 2";
    if (!cpu || cpu->type != VJ_NUMBER || !sano_cpu_valid(cpu->u.number))
        return "sano_tts_cpu must be -1 or an available logical CPU index";
    return NULL;
}

static void handle_sano_settings(const VLLMServerCtx *ctx, const VHttpRequest *req, VHttpResponse *resp) {
    resp->extra_header = "Cache-Control: no-store\r\n";
    if (!wake_local_request(req)) { json_error(resp, 403, "open /admin/asr on localhost or 127.0.0.1"); return; }
    const int save = !strcmp(req->method, "POST");
    VJson *fields = NULL;
    const char *err = NULL, *path = admin_config_path(ctx);
    char werr[256];
    if (save) {
        if (!req->body || req->body_len >= 4096 || strcmp(vhttp_req_header(req, "Content-Type"), "application/json") || config_has_nul(req->body, req->body_len))
            err = "expected application/json under 4096 bytes without NUL";
        else { fields = vjson_parse(req->body); err = sano_fields_error(fields); }
        if (err) { vjson_free(fields); json_error(resp, 400, err); return; }
    }
    pthread_mutex_lock(&config_lock);
    VJson *config = read_service_config(path);
    if (!config) err = "cannot read service config";
    else if (save) {
        for (size_t i = 0; i < SANO_COUNT; ++i)
            vjson_obj_set(config, sano_keys[i], vjson_clone(vjson_obj_get(fields, sano_keys[i])));
        if (config_write_file(path, config, werr, sizeof(werr))) err = werr;
    } else {
        fields = vjson_new_object();
        vjson_obj_set(fields, "sano_tts_enabled", vjson_new_bool(sano_enabled_default()));
        vjson_obj_set(fields, "sano_tts_speed", vjson_new_number(1));
        vjson_obj_set(fields, "sano_tts_cpu", vjson_new_number(-1));
        for (size_t i = 0; i < SANO_COUNT; ++i) {
            const VJson *v = vjson_obj_get(config, sano_keys[i]);
            if (v) vjson_obj_set(fields, sano_keys[i], vjson_clone(v));
        }
        err = sano_fields_error(fields);
    }
    vjson_free(config);
    pthread_mutex_unlock(&config_lock);
    if (err) { vjson_free(fields); json_error(resp, 500, err); }
    else admin_json_reply(resp, fields);
}

static void tts_worker_response(const VHttpRequest *, VHttpResponse *, VHttpConn *, int, const char *, int);

static void handle_admin_tts(const VHttpRequest *req, VHttpResponse *resp, VHttpConn *conn, int board, const char *path) {
    resp->extra_header = "Cache-Control: no-store\r\n";
    if (!asr_test_request(req)) { json_error(resp, 403, "请从已授权的语音测试页提交。"); return; }
#ifdef __linux__
    if (req->body_len > 480 || !tts_valid_text((const unsigned char *)req->body, req->body_len)) {
        json_error(resp, 400, "请输入 1 至 120 个字符的单行文字。"); return;
    }
    pthread_mutex_lock(&config_lock);
    VJson *config = read_service_config(path);
    pthread_mutex_unlock(&config_lock);
    if (!config) { json_error(resp, 500, "cannot read service config"); return; }
    const VJson *enabled = vjson_obj_get(config, "sano_tts_enabled");
    if (enabled && enabled->type != VJ_BOOL) { vjson_free(config); json_error(resp, 500, "invalid sano_tts_enabled"); return; }
    int use_stream = enabled ? vjson_bool(enabled) : sano_enabled_default();
    vjson_free(config);
    if (use_stream) {
        tts_worker_response(req, resp, conn, board, path, 0);
        return;
    }
    /* Prefix a space so even a leading dash is always positional CLI input. */
    char text[482] = " ";
    memcpy(text + 1, req->body, req->body_len);
    text[1 + req->body_len] = 0;
    if (pthread_mutex_trylock(&tts_lock)) { json_error(resp, 429, "K1 正在合成或播放其他语音，请稍后重试。"); return; }
    char *const args[] = {TTS_ROOT "/bin/sherpa-onnx-offline-tts",
        "--vits-model=" TTS_MODEL "model.onnx", "--vits-tokens=" TTS_MODEL "tokens.txt",
        "--vits-lexicon=" TTS_MODEL "lexicon.txt", "--tts-rule-fsts=" TTS_MODEL "phone.fst," TTS_MODEL "date.fst," TTS_MODEL "number.fst",
        "--sid=0", "--num-threads=2", "--output-filename=/proc/self/fd/3", text, NULL};
    char *const env[] = {"LD_LIBRARY_PATH=" TTS_ROOT "/lib", "LANG=C.UTF-8", NULL};
    FILE *out = tmpfile();
    int status = out ? tts_run(args, env, out, 180000) : 500;
    const char *error = status == 504 ? "K1 合成超时，请缩短文字重试。" : "K1 未能生成语音，请检查文字和合成资源。";
    if (status == 200) {
        long size = fseek(out, 0, SEEK_END) ? -1 : ftell(out);
        unsigned char *wav = size > 44 && size <= ASR_WAV_MAX ? malloc((size_t)size) : NULL;
        if (!wav || fseek(out, 0, SEEK_SET) || fread(wav, 1, size, out) != (size_t)size ||
            !asr_valid_wav(wav, size, ADMIN_ASR_AUDIO8)) { free(wav); status = 422; }
        else if (board) {
            free(wav);
            char *const play[] = {"/usr/bin/aplay", "-D", "default", "-t", "wav", "/proc/self/fd/3", NULL};
            extern char **environ;
            status = tts_run(play, environ, out, 60000);
            error = status == 504 ? "K1 播放超时，已停止播放。" : "K1 播放失败，请检查默认 ALSA 输出设备。";
            if (status == 200) {
                resp->status = 200;
                resp->content_type = "application/json";
                resp->body = "{\"played\":true}";
            }
        } else {
            resp->body = resp->body_owned = (char *)wav;
            resp->body_len = size;
            resp->content_type = "audio/wav";
            resp->status = 200;
        }
    }
    if (out) fclose(out);
    pthread_mutex_unlock(&tts_lock);
    if (status != 200) json_error(resp, status, error);
#else
    json_error(resp, 503, "语音合成需要 K1 板端服务。");
#endif
}

#ifdef __linux__
/* One private process group for the coordinator, model workers and ALSA.
 * Keep models warm after success. Disconnect/error kills the whole group. */
static pid_t tts_group;
static int tts_pipe = -1;
static void tts_reset(void) {
    if (tts_group > 0) {
        kill(-tts_group, SIGKILL);
        while (waitpid(tts_group, NULL, 0) < 0 && errno == EINTR) {}
        close(tts_pipe);
        tts_group = 0;
        tts_pipe = -1;
    }
}
static int tts_start(const char *config_path) {
    int fds[2];
    if (tts_group) return 1;
    char setting[4128];
    if (snprintf(setting, sizeof(setting), "KESTREL_TTS_CONFIG=%s", config_path) >= (int)sizeof(setting)) return 0;
    extern char **environ;
    size_t count = 0, used = 0;
    while (environ[count]) ++count;
    char **env = calloc(count + 2, sizeof(*env));
    if (!env) return 0;
    for (size_t i = 0; i < count; ++i)
        if (strncmp(environ[i], "KESTREL_TTS_CONFIG=", sizeof("KESTREL_TTS_CONFIG=") - 1)) env[used++] = environ[i];
    env[used] = setting;
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds)) { free(env); return 0; }
    long maxfd = sysconf(_SC_OPEN_MAX);
    pid_t pid = fork();
    if (!pid) {
        if (setpgid(0, 0) || dup2(fds[1], 0) < 0 || dup2(fds[1], 1) < 0) _exit(127);
#ifdef SYS_close_range
        if (syscall(SYS_close_range, 3u, ~0u, 0) < 0)
#endif
            for (long i = 3; i < maxfd; ++i) close((int)i);
        char *worker = getenv("KESTREL_TTS_WORKER");
        char *python = access(TTS_ROOT "/sano/venv/bin/python", X_OK) == 0 ? TTS_ROOT "/sano/venv/bin/python" : "/usr/bin/python3";
        char *const argv[] = {python, "-I", worker && *worker ? worker : TTS_ROOT "/bin/tts_stream.py", NULL};
        execve(python, argv, env);
        _exit(127);
    }
    free(env);
    close(fds[1]);
    if (pid < 0) { close(fds[0]); return 0; }
    setpgid(pid, pid);
    tts_pipe = fds[0];
    tts_group = pid;
    return 1;
}
static int tts_read_frame_bytes(void *buf, size_t size, VHttpConn *conn, int64_t deadline) {
    char *dest = buf;
    while (size && asr_millis() < deadline && !vhttp_stream_disconnected(conn)) {
        struct pollfd p = {tts_pipe, POLLIN, 0};
        int ready = poll(&p, 1, 50);
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0) break;
        ssize_t n = read(tts_pipe, dest, size);
        if (n <= 0) break;
        dest += n;
        size -= n;
    }
    return size == 0;
}
#endif

static void tts_worker_response(const VHttpRequest *req, VHttpResponse *resp, VHttpConn *conn, int board, const char *path, int streaming) {
    resp->extra_header = "Cache-Control: no-store\r\n";
    if (!asr_test_request(req)) { json_error(resp, 403, "请从已授权的语音测试页提交。"); return; }
#ifdef __linux__
    if (req->body_len > 480 || !tts_valid_text((const unsigned char *)req->body, req->body_len)) {
        json_error(resp, 400, "请输入 1 至 120 个字符的单行文字。"); return;
    }
    if (pthread_mutex_trylock(&tts_lock)) { json_error(resp, 429, "K1 正在处理其他语音，请稍后重试。"); return; }
    char line[482];
    line[0] = board ? 'B' : 'L';
    memcpy(line+1, req->body, req->body_len);
    line[req->body_len+1] = '\n';
    int done = 0;
    if (tts_start(path) && send(tts_pipe, line, req->body_len+2, MSG_NOSIGNAL) == (ssize_t)req->body_len+2) {
        char *wav = NULL;
        size_t used = 44, capacity = 0;
        uint32_t rate = 0;
        resp->stream = streaming;
        if (streaming) vhttp_stream_timeout(conn, 1000);
        /* Loading the two Melo sessions on a cold K1 can exceed a minute. */
        int64_t deadline = asr_millis() + 180000;
        int ok = !streaming || !vhttp_stream_begin_ex(conn, 200, "application/vnd.kestrel.tts", resp->extra_header);
        while (ok) {
            char frame[5+4096];
            if (!tts_read_frame_bytes(frame, 5, conn, deadline)) break;
            uint32_t n; memcpy(&n, frame+1, 4);
            if (n > sizeof(frame)-5 || !tts_read_frame_bytes(frame+5, n, conn, deadline)) break;
            if (streaming) {
                if (vhttp_stream_write(conn, frame, n+5)) break;
            } else if (frame[0] == 'R') {
                if (n != 4) break;
                memcpy(&rate, frame+5, 4);
                if (rate < 8000 || rate > 48000) break;
            } else if (frame[0] == 'P') {
                if (!rate || board || !n || n%2 || used+n > ASR_WAV_MAX) break;
                if (used+n > capacity) {
                    capacity = capacity ? capacity*2 : 8192;
                    if (capacity > ASR_WAV_MAX) capacity = ASR_WAV_MAX;
                    char *grown = realloc(wav, capacity);
                    if (!grown) break;
                    wav = grown;
                }
                memcpy(wav+used, frame+5, n);
                used += n;
            }
            if (frame[0] == 'D') { done = !n && (streaming || (rate && (board || wav))); break; }
            if (frame[0] == 'E') break;
            if (frame[0] == 'G' && board) deadline = asr_millis() + 60000;
        }
        if (streaming && !done && asr_millis() >= deadline) {
            const char msg[] = "K1 语音处理超时。";
            uint32_t n = sizeof(msg)-1;
            char header[5] = {'E'}; memcpy(header+1, &n, 4);
            vhttp_stream_write(conn, header, 5); vhttp_stream_write(conn, msg, n);
        }
        if (streaming) vhttp_stream_close(conn);
        else if (!done) json_error(resp, asr_millis() >= deadline ? 504 : 503, "K1 语音处理失败。");
        else if (board) {
            resp->status = 200;
            resp->content_type = "application/json";
            resp->body = "{\"played\":true}";
        } else {
            uint32_t riff = used-8, data = used-44, bytes_per_second = rate*2;
            memcpy(wav, "RIFF....WAVEfmt \x10\0\0\0\1\0\1\0........\2\0\x10\0data....", 44);
            memcpy(wav+4, &riff, 4); memcpy(wav+24, &rate, 4);
            memcpy(wav+28, &bytes_per_second, 4); memcpy(wav+40, &data, 4);
            resp->status = 200;
            resp->content_type = "audio/wav";
            resp->body = resp->body_owned = wav;
            resp->body_len = used;
            wav = NULL;
        }
        free(wav);
    } else json_error(resp, 503, "无法启动 K1 合成服务。");
    if (!done) tts_reset();
    pthread_mutex_unlock(&tts_lock);
#else
    (void)conn; (void)board;
    json_error(resp, 503, "语音合成需要 K1 板端服务。");
#endif
}
