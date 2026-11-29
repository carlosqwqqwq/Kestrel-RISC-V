/* Private process channel. The HTTP capture handler authenticates and parses first. */
#ifdef __linux__
#include <sys/socket.h>

static pthread_mutex_t zip_lock = PTHREAD_MUTEX_INITIALIZER;
static int zip_fd = -1;
static pid_t zip_pid;

static void zip_shutdown(void) {
    if (zip_fd < 0) return;
    close(zip_fd);
    zip_fd = -1;
    /* Both processes are our children/group, never a device owner from another service. */
    kill(-zip_pid, SIGKILL);
    kill(zip_pid, SIGKILL);
    while (waitpid(zip_pid, NULL, 0) < 0 && errno == EINTR) {}
    zip_pid = 0;
}

static int zip_launch(void) {
    const char *script = getenv("KESTREL_ZIPFORMER_HELPER");
    const char *config = getenv("KESTREL_ZIPFORMER_CONFIG");
    if (!script) script = "/opt/kestrel/voice/zipformer_capture.py";
    if (!config) config = "/etc/kestrel/zipformer.json";
    if (*script != '/' || *config != '/') return 0;
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair)) return 0;
    long max_fd = sysconf(_SC_OPEN_MAX);
    pid_t child = fork();
    if (!child) {
        /* A request thread can exit between sessions. Socket EOF tracks the server lifetime. */
        if (setpgid(0, 0) || dup2(pair[1], STDIN_FILENO) < 0 || fcntl(STDIN_FILENO, F_SETFD, 0)) _exit(126);
#ifdef SYS_close_range
        if (syscall(SYS_close_range, 3u, ~0u, 0) < 0)
#endif
            for (long i = 3; i < max_fd; ++i) close((int)i);
        execl("/usr/bin/python3", "python3", "-E", "-s", script, config, (char *)NULL);
        _exit(127);
    }
    close(pair[1]);
    if (child < 0) { close(pair[0]); return 0; }
    zip_fd = pair[0];
    zip_pid = child;
    return 1;
}

static void zip_request(const char *action, const char *value, VHttpResponse *resp) {
    int start = !strcmp(action, "start");
    if (!start && strcmp(action, "poll") && strcmp(action, "stop") && strcmp(action, "cancel")) {
        json_error(resp, 404, "unknown Zipformer action"); return;
    }
    if (start && !capture_devices(NULL, value)) {
        json_error(resp, 400, "unknown capture device"); return;
    }
    if (!start && (strlen(value) != 32 || strspn(value, "0123456789abcdef") != 32)) {
        json_error(resp, 404, "unknown Zipformer session"); return;
    }
    /* Caller serializes request/reply pairs, so a timed-out reply cannot reach a later caller. */
    struct pollfd pfd = {zip_fd, POLLIN, 0};
    if (zip_fd >= 0 && poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLHUP | POLLERR))) zip_shutdown();
    int cold = zip_fd < 0;
    if (cold && !start) { json_error(resp, 404, "Zipformer session expired"); return; }
    if (cold && !zip_launch()) { json_error(resp, 503, "cannot start Zipformer helper"); return; }
    char command[96];
    int len = snprintf(command, sizeof(command), "%s %s", action, value);
    if (send(zip_fd, command, len, MSG_NOSIGNAL | MSG_DONTWAIT) != len) goto unavailable;
    pfd.fd = zip_fd;
    int64_t deadline = asr_millis() + (cold ? 60000 : 15000);
    for (;;) {
        int remaining = (int)(deadline - asr_millis());
        int rc = remaining > 0 ? poll(&pfd, 1, remaining) : 0;
        if (rc > 0) break;
        if (rc < 0 && errno == EINTR) continue;
        zip_shutdown();
        json_error(resp, rc == 0 ? 504 : 503, "Zipformer helper did not respond"); return;
    }
    char packet[16384];
    ssize_t n = recv(zip_fd, packet, sizeof(packet)-1, MSG_DONTWAIT | MSG_TRUNC);
    if (n < 6 || (size_t)n >= sizeof(packet) || packet[3] != ' ' || packet[4] != '{') goto unavailable;
    packet[n] = 0;
    packet[3] = 0;
    int status = atoi(packet);
    if (status != 200 && status != 400 && status != 404 && status != 409 && status != 503) goto unavailable;
    resp->body_owned = strdup(packet + 4);
    if (!resp->body_owned) { json_error(resp, 500, "out of memory"); return; }
    resp->body = resp->body_owned;
    resp->body_len = (size_t)n-4;
    resp->content_type = "application/json";
    resp->status = status;
    return;
unavailable:
    zip_shutdown();
    json_error(resp, 503, "Zipformer helper unavailable (check model and bridge configuration)");
}
#endif
