/* Included by the admin router after its loopback and JSON helpers. */
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/random.h>
#include <sys/syscall.h>

#define CAPTURE_BYTES (30 * 16000 * 2)
static pthread_mutex_t capture_lock = PTHREAD_MUTEX_INITIALIZER;
static pid_t capture_pid;
static FILE *capture_pcm;
static char capture_token[33];
static int64_t capture_deadline;

/* Only a device generated from a current kernel capture entry can reach execv. */
static int capture_devices(VJson *devices, const char *requested) {
    FILE *pcm = fopen("/proc/asound/pcm", "re");
    if (!pcm) return 0;
    char line[512];
    int found = 0, count = 0;
    while (count < 64 && fgets(line, sizeof(line), pcm)) {
        unsigned card, dev;
        int start = 0;
        if (sscanf(line, "%u-%u: %n", &card, &dev, &start) != 2 || !start || !strstr(line, ": capture ")) continue;
        char id[40];
        snprintf(id, sizeof(id), "plughw:%u,%u", card, dev);
        if (requested && !strcmp(id, requested)) found = 1;
        if (devices) {
            line[start + strcspn(line + start, ":\r\n")] = 0;
            VJson *entry = vjson_new_object();
            json_put_str(entry, "id", id);
            json_put_str(entry, "label", line + start);
            vjson_array_push(devices, entry);
        }
        ++count;
    }
    fclose(pcm);
    return found;
}

static void capture_reap(void) {
    if (capture_pid > 0) {
        kill(capture_pid, SIGKILL);
        while (waitpid(capture_pid, NULL, 0) < 0 && errno == EINTR) {}
        capture_pid = 0;
    }
}
static void capture_clear(void) {
    capture_reap();
    fclose(capture_pcm);
    capture_pcm = NULL;
    capture_token[0] = 0;
}
static void *capture_watch(void *unused) {
    (void)unused;
    for (;;) {
        usleep(100000);
        pthread_mutex_lock(&capture_lock);
        if (capture_pcm && asr_millis() >= capture_deadline) capture_clear();
        else if (capture_pcm && asr_millis() >= capture_deadline-5000) capture_reap();
        pthread_mutex_unlock(&capture_lock);
    }
}
static void capture_start(const char *id, VHttpResponse *resp) {
    unsigned char nonce[16];
    if (!capture_devices(NULL, id)) { json_error(resp,400,"unknown capture device"); return; }
    if (capture_pcm) { json_error(resp,409,"capture device in use"); return; }
    if (getrandom(nonce,sizeof(nonce),0) != sizeof(nonce) || !(capture_pcm = tmpfile())) {
        json_error(resp,500,"cannot allocate recording"); return;
    }
    int fd = fileno(capture_pcm);
    fcntl(fd,F_SETFD,FD_CLOEXEC);
    pid_t parent = getpid();
    long max_fd = sysconf(_SC_OPEN_MAX);
    capture_pid = fork();
    if (!capture_pid) {
        struct rlimit limit = {CAPTURE_BYTES,CAPTURE_BYTES};
        if (prctl(PR_SET_PDEATHSIG,SIGKILL) || getppid() != parent || setrlimit(RLIMIT_FSIZE,&limit) || dup2(fd,1) < 0) _exit(126);
#ifdef SYS_close_range
        if (syscall(SYS_close_range,3u,~0u,0) < 0)
#endif
            for (long i=3; i<max_fd; ++i) close((int)i);
        /* plughw negotiates the hardware format; stdout contains only PCM samples. */
        execl("/usr/bin/arecord","arecord","-q","-D",id,"-t","raw","-f","S16_LE",
              "-r","16000","-c","1","-d","30",(char *)NULL);
        _exit(127);
    }
    if (capture_pid < 0) { capture_clear(); json_error(resp,500,"cannot launch ALSA capture"); return; }
    /* Confirm the device produced samples, including when opening fails asynchronously. */
    struct stat st;
    int ready = 0;
    for (int i=0; i<100; ++i) {
        if (waitpid(capture_pid,NULL,WNOHANG) == capture_pid) { capture_pid=0; break; }
        if (!fstat(fd,&st) && st.st_size > 0) { ready=1; break; }
        usleep(10000);
    }
    if (!ready) { capture_clear(); json_error(resp,503,"capture device unavailable (in use, busy or unplugged)"); return; }
    static int watch_started;
    /* One monitor per process, independent of request threads and session turnover. */
    if (!watch_started) {
        pthread_t thread;
        if (pthread_create(&thread,NULL,capture_watch,NULL)) { capture_clear(); json_error(resp,500,"cannot monitor capture"); return; }
        pthread_detach(thread);
        watch_started=1;
    }
    capture_deadline=asr_millis()+35000;
    for (size_t i=0;i<sizeof(nonce);++i) snprintf(capture_token+2*i,3,"%02x",nonce[i]);
    VJson *reply=vjson_new_object();
    json_put_str(reply,"id",capture_token);
    admin_json_reply(resp,reply);
}
static void capture_wav(VHttpResponse *resp) {
    capture_reap();
    long size = fseek(capture_pcm,0,SEEK_END) ? -1 : ftell(capture_pcm);
    if (size < 2 || size > CAPTURE_BYTES || size%2 || fseek(capture_pcm,0,SEEK_SET)) {
        json_error(resp, size < 2 ? 422 : 503,
                   size < 2 ? "recording too short, please hold longer" : "invalid recorded audio");
        return;
    }
    unsigned char *wav=malloc(44+(size_t)size);
    if (!wav || fread(wav+44,1,(size_t)size,capture_pcm)!=(size_t)size) { free(wav); json_error(resp,500,"cannot read recording"); return; }
    memcpy(wav,"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\1\0\1\0\x80\x3e\0\0\0\x7d\0\0\2\0\x10\0data\0\0\0\0",44);
    for (int i=0;i<4;i++) { wav[4+i]=(unsigned long)(size+36)>>(8*i); wav[40+i]=(unsigned long)size>>(8*i); }
    resp->body=resp->body_owned=(char *)wav;
    resp->body_len=44+(size_t)size;
    resp->content_type="audio/wav";
    resp->status=200;
}
#endif
static int asr_test_request(const VHttpRequest *req) {
    if (wake_local_request(req)) return 1;
    const char *ip = getenv("KESTREL_ASR_TEST_PEER");
    const char *host = getenv("KESTREL_ASR_TEST_HOST");
    if (!ip || !*ip || !req->peer_ipv4 || strcmp(ip, req->peer_ipv4) ||
        !host || !*host || strlen(host) > 63 || strcmp(host, vhttp_req_header(req, "Host"))) return 0;
    char origin[72], page[96];
    snprintf(origin, sizeof(origin), "http://%s", host);
    snprintf(page, sizeof(page), "%s/admin/asr", origin);
    if (strcmp(page, vhttp_req_header(req, "Referer"))) return 0;
    const char *from = vhttp_req_header(req, "Origin");
    return !strcmp(from, origin) || (!*from && !strcmp(req->method, "GET"));
}

#include "vllm_admin_zipformer.h"

static void handle_admin_capture(const VHttpRequest *req,VHttpResponse *resp,const char *action,int zipformer) {
    resp->extra_header="Cache-Control: no-store\r\n";
    if (!asr_test_request(req)) { json_error(resp,403,"ASR capture requires an authorized test page"); return; }
#ifdef __linux__
    if (!strcmp(action,"devices") && !strcmp(req->method,"GET")) {
        VJson *reply=vjson_new_object(), *devices=vjson_new_array();
        capture_devices(devices,NULL);
        vjson_obj_set(reply,"devices",devices);
        admin_json_reply_cap(resp,reply,65536); return;
    }
    if (strcmp(req->method,"POST") || strcmp(vhttp_req_header(req,"Content-Type"),"application/json") ||
        !req->body || !req->body_len || req->body_len>256 || config_has_nul(req->body,req->body_len)) {
        json_error(resp,400,"expected small JSON request"); return;
    }
    VJson *body=vjson_parse(req->body);
    int start=!strcmp(action,"start");
    const char *value=body && body->type==VJ_OBJECT ? vjson_str(vjson_obj_get(body,start?"device":"id")) : NULL;
    pthread_mutex_t *lock=zipformer ? &zip_lock : &capture_lock;
    pthread_mutex_lock(lock);
    if (!value || !*value) json_error(resp,400,"missing recording parameter");
    else if (zipformer) zip_request(action,value,resp);
    else if (start) capture_start(value,resp);
    else if (strcmp(action,"stop") && strcmp(action,"cancel")) json_error(resp,404,"unknown capture action");
    else if (!capture_pcm || strcmp(value,capture_token)) json_error(resp,404,"recording expired or unknown");
    else {
        if (!strcmp(action,"stop")) capture_wav(resp);
        else admin_json_reply(resp,vjson_new_object());
        capture_clear();
    }
    pthread_mutex_unlock(lock);
    vjson_free(body);
#else
    (void)zipformer;
    (void)action;
    json_error(resp,503,"ALSA recording requires Linux");
#endif
}
