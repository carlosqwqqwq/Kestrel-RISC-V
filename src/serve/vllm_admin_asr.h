/* Private implementation. Include after admin_json_reply_cap and read_file_bounded. */
#ifndef VLLM_ADMIN_ASR_H
#define VLLM_ADMIN_ASR_H

#include <errno.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <poll.h>
#endif

enum admin_asr_kind { ADMIN_ASR_PARAFORMER, ADMIN_ASR_AUDIO8 };
enum { ASR_TEXT_MAX = 65536, ASR_WAV_MAX = 8 * 1024 * 1024, ASR_TIMEOUT_MS = 120000 };

static uint32_t asr_le32(const unsigned char *p) {
    return p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static int asr_valid_wav(const unsigned char *p, size_t n, enum admin_asr_kind kind) {
    if (!p || n < 12 || memcmp(p,"RIFF",4) || memcmp(p+8,"WAVE",4) || asr_le32(p+4) != n-8) return 0;
    unsigned align = 0, bytes = 0;
    for (size_t pos = 12; pos < n;) {
        if (n-pos < 8) return 0;
        const unsigned char *id = p+pos, *data = id+8;
        uint32_t len = asr_le32(id+4);
        pos += 8;
        if (len > n-pos || (len == n-pos && (len&1))) return 0;
        if (!memcmp(id,"fmt ",4)) {
            if (align || len < 16 || data[0]!=1 || data[1] || data[14]!=16 || data[15]) return 0;
            unsigned channels = data[2] | data[3]<<8;
            uint32_t rate = asr_le32(data+4);
            align = data[12] | data[13]<<8;
            if (!rate || rate>768000 || !channels || channels>64 || align!=channels*2 || asr_le32(data+8)!=rate*align) return 0;
            if (kind == ADMIN_ASR_PARAFORMER && (rate!=16000 || channels!=1)) return 0;
        } else if (!memcmp(id,"data",4)) {
            if (bytes || !len || (!align && kind == ADMIN_ASR_PARAFORMER)) return 0;
            bytes = len;
        }
        pos += len + (len&1);
    }
    return align && bytes && bytes%align == 0;
}

#ifdef _WIN32
/* The shipped CLI uses narrow main/fopen. Reject names its runtime cannot represent. */
static int asr_native_path(const char *utf8, char *path, size_t cap) {
    wchar_t wide[MAX_PATH];
    if (!utf8 || !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,utf8,-1,wide,MAX_PATH)) return 0;
    BOOL loss = FALSE;
    UINT cp = GetACP();
    return WideCharToMultiByte(cp, cp==CP_UTF8 ? 0 : WC_NO_BEST_FIT_CHARS, wide,-1,path,(int)cap,NULL,
                               cp==CP_UTF8 ? NULL : &loss) && !loss;
}
#endif

static int asr_bin(enum admin_asr_kind kind, char *buf, size_t cap) {
    const char *env = getenv(kind==ADMIN_ASR_AUDIO8 ? "KESTREL_AUDIO8_BIN" : "KESTREL_PARAFORMER_BIN");
    if (env && *env) {
#ifdef _WIN32
        if (!isalpha((unsigned char)env[0]) || env[1]!=':' || (env[2]!='/' && env[2]!='\\')) return 0;
#else
        if (*env!='/') return 0;
#endif
        if (strlen(env)>=cap) return 0;
        strcpy(buf,env);
    } else {
#ifdef _WIN32
        DWORD n = GetModuleFileNameA(NULL,buf,(DWORD)cap);
        if (!n || n>=cap) return 0;
        char *slash = strrchr(buf,'\\');
        const char *name = kind==ADMIN_ASR_AUDIO8 ? "asr.exe" : "vllm_paraformer.exe";
#else
        ssize_t n = readlink("/proc/self/exe",buf,cap-1);
        if (n<=0 || (size_t)n>=cap-1) return 0;
        buf[n]=0;
        char *slash = strrchr(buf,'/');
        const char *name = kind==ADMIN_ASR_AUDIO8 ? "asr" : "vllm_paraformer";
#endif
        if (!slash || (size_t)(slash-buf)+1+strlen(name)>=cap) return 0;
        strcpy(slash+1,name);
    }
    struct stat sb;
    return stat(buf,&sb)==0 && S_ISREG(sb.st_mode);
}

#ifdef _WIN32
/* Only file names and fixed literals reach this adapter. A quote is illegal in a Windows file name. */
static int asr_win_command(const char *const *argv, char *cmd, size_t cap) {
    size_t used=0;
    for (size_t i=0;argv[i];i++) {
        size_t n=strlen(argv[i]);
        if (!n || strchr(argv[i],'"') || argv[i][n-1]=='\\' || n+4>cap-used) return 0;
        if (i) cmd[used++]=' ';
        cmd[used++]='"'; memcpy(cmd+used,argv[i],n); used+=n; cmd[used++]='"';
    }
    cmd[used]=0;
    return 1;
}

static int asr_execute(const char **argv, size_t wav_arg, const VHttpRequest *req, char *out, size_t *used) {
    static volatile LONG serial;
    char dir[MAX_PATH], wav[MAX_PATH], cmd[32768];
    DWORD n=GetTempPathA(MAX_PATH,dir), wrote=0;
    HANDLE file=INVALID_HANDLE_VALUE, sink=INVALID_HANDLE_VALUE, rd=NULL, wr=NULL;
    PROCESS_INFORMATION pi={0};
    STARTUPINFOEXA si={0};
    SECURITY_ATTRIBUTES inherit={sizeof(inherit),NULL,TRUE};
    SIZE_T attr_size=0;
    int attrs_ready=0, status=500;
    if (!n || n>=MAX_PATH) return status;
    for (int i=0;i<32;i++) {
        int len=snprintf(wav,sizeof(wav),"%skestrel-asr-%lu-%lu.wav",dir,(unsigned long)GetCurrentProcessId(),(unsigned long)InterlockedIncrement(&serial));
        if (len<0 || (size_t)len>=sizeof(wav)) return status;
        file=CreateFileA(wav,GENERIC_WRITE,FILE_SHARE_READ,NULL,CREATE_NEW,FILE_ATTRIBUTE_TEMPORARY,NULL);
        if (file!=INVALID_HANDLE_VALUE) break;
        if (GetLastError()!=ERROR_FILE_EXISTS) return status;
    }
    if (file==INVALID_HANDLE_VALUE) return status;
    int saved=WriteFile(file,req->body,(DWORD)req->body_len,&wrote,NULL) && wrote==req->body_len;
    argv[wav_arg]=wav;
    if (!saved || !asr_win_command(argv,cmd,sizeof(cmd))) goto done;
    if (!CreatePipe(&rd,&wr,&inherit,0) || !SetHandleInformation(rd,HANDLE_FLAG_INHERIT,0)) goto done;
    sink=CreateFileA("NUL",GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&inherit,OPEN_EXISTING,0,NULL);
    if (sink==INVALID_HANDLE_VALUE) goto done;
    InitializeProcThreadAttributeList(NULL,1,0,&attr_size);
    si.lpAttributeList=malloc(attr_size);
    if (!si.lpAttributeList || !InitializeProcThreadAttributeList(si.lpAttributeList,1,0,&attr_size)) goto done;
    attrs_ready=1;
    HANDLE handles[]={wr,sink};
    if (!UpdateProcThreadAttribute(si.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,handles,sizeof(handles),NULL,NULL)) goto done;
    si.StartupInfo.cb=sizeof(si); si.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
    si.StartupInfo.hStdOutput=wr; si.StartupInfo.hStdInput=sink; si.StartupInfo.hStdError=sink;
    if (!CreateProcessA(argv[0],cmd,NULL,NULL,TRUE,CREATE_NO_WINDOW|EXTENDED_STARTUPINFO_PRESENT,NULL,NULL,&si.StartupInfo,&pi)) goto done;
    CloseHandle(wr); wr=NULL;
    DWORD start=GetTickCount();
    for (;;) {
        DWORD avail=0, got=0, code=0;
        if (GetTickCount()-start>=ASR_TIMEOUT_MS) { status=504; break; }
        DWORD wait=WaitForSingleObject(pi.hProcess,0);
        if (!PeekNamedPipe(rd,NULL,0,NULL,&avail,NULL) && GetLastError()!=ERROR_BROKEN_PIPE) break;
        if (avail) {
            if (avail>ASR_TEXT_MAX-*used || !ReadFile(rd,out+*used,avail,&got,NULL) || !got) break;
            *used+=got;
        } else if (wait==WAIT_OBJECT_0) {
            if (GetExitCodeProcess(pi.hProcess,&code) && !code) status=200;
            break;
        } else if (wait!=WAIT_TIMEOUT) break;
        else WaitForSingleObject(pi.hProcess,10);
    }
    if (status!=200) { TerminateProcess(pi.hProcess,1); WaitForSingleObject(pi.hProcess,INFINITE); }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
done:
    if (attrs_ready) DeleteProcThreadAttributeList(si.lpAttributeList);
    free(si.lpAttributeList);
    if (sink!=INVALID_HANDLE_VALUE) CloseHandle(sink);
    if (wr) CloseHandle(wr);
    if (rd) CloseHandle(rd);
    CloseHandle(file);
    if (!DeleteFileA(wav)) status=500;
    return status;
}
#else
static int64_t asr_millis(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (int64_t)ts.tv_sec*1000+ts.tv_nsec/1000000;
}

static int asr_execute(const char **argv, size_t wav_arg, const VHttpRequest *req, char *out, size_t *used) {
    char wav[]="/tmp/kestrel-asr-XXXXXX";
    int fd=mkstemp(wav), pipefd[2]={-1,-1}, status=500;
    if (fd<0) return status;
    size_t pos=0;
    while (pos<req->body_len) {
        ssize_t n=write(fd,req->body+pos,req->body_len-pos);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) break;
        pos+=(size_t)n;
    }
    if (close(fd) || pos!=req->body_len || pipe(pipefd)) goto done;
    argv[wav_arg]=wav;
    long fd_limit=sysconf(_SC_OPEN_MAX);
    pid_t pid=fork();
    if (pid==0) {
        int sink=open("/dev/null",O_RDWR);
        if (sink<0 || dup2(pipefd[1],1)<0 || dup2(sink,2)<0 || dup2(sink,0)<0) _exit(127);
        for (long i=3;i<fd_limit;i++) close((int)i);
        execv(argv[0],(char *const *)argv);
        _exit(127);
    }
    if (pid<0) goto done;
    close(pipefd[1]); pipefd[1]=-1;
    int64_t deadline=asr_millis()+ASR_TIMEOUT_MS;
    struct pollfd pollfd={pipefd[0],POLLIN,0};
    int reaped=0, eof=0, child_status=0;
    while (asr_millis()<deadline) {
        if (!reaped) {
            pid_t r=waitpid(pid,&child_status,WNOHANG);
            if (r<0 && errno!=EINTR) break;
            reaped=(r==pid);
        }
        if (reaped && eof) {
            if (WIFEXITED(child_status) && !WEXITSTATUS(child_status)) status=200;
            break;
        }
        int ready=poll(&pollfd,eof?0:1,20);
        if (ready<0 && errno==EINTR) continue;
        if (ready<0) break;
        if (ready) {
            ssize_t n=read(pipefd[0],out+*used,ASR_TEXT_MAX+1-*used);
            if (n<0 && errno==EINTR) continue;
            if (n<0 || (size_t)n>ASR_TEXT_MAX-*used) break;
            *used+=(size_t)n;
            eof=(n==0);
        }
    }
    if (asr_millis()>=deadline) status=504;
    if (!reaped) {
        kill(pid,SIGKILL);
        while (waitpid(pid,NULL,0)<0 && errno==EINTR) {}
    }
done:
    if (pipefd[0]>=0) close(pipefd[0]);
    if (pipefd[1]>=0) close(pipefd[1]);
    if (unlink(wav)) status=500;
    return status;
}
#endif

static void handle_admin_asr_test(const VLLMServerCtx *ctx, const VHttpRequest *req,
                                  VHttpResponse *resp, enum admin_asr_kind kind) {
    int status=400;
    const char *message="invalid PCM16 WAV";
    char bin[4096], *out=NULL, *cfg_buf=NULL;
    VJson *cfg=NULL;
    size_t used=0;
    if (req->body_len>ASR_WAV_MAX) { status=413; message="WAV exceeds 8 MiB"; goto reply; }
    if (!asr_valid_wav((const unsigned char *)req->body,req->body_len,kind)) {
        if (kind==ADMIN_ASR_PARAFORMER) message="expected a mono 16 kHz PCM16 WAV";
        goto reply;
    }
    cfg_buf=malloc(256*1024+2);
    out=malloc(ASR_TEXT_MAX+1);
    if (!cfg_buf || !out) { status=500; message="out of memory"; goto reply; }
    size_t n=read_file_bounded(admin_config_path(ctx),cfg_buf,256*1024+2);
    if (!n || n>256*1024 || !(cfg=vjson_parse(cfg_buf)) || cfg->type!=VJ_OBJECT) {
        status=503; message="cannot read saved ASR configuration"; goto reply;
    }
    const char *keys[]={kind==ADMIN_ASR_AUDIO8 ? "asr_audio8_vqf" : "asr_paraformer_vqf", "asr_audio8_map", "asr_audio8_assets"};
    const char *argv[8]={bin};
    size_t argc=1;
    if (kind==ADMIN_ASR_AUDIO8) argv[argc++]="--wav";
#ifdef _WIN32
    char native[3][MAX_PATH];
#endif
    for (int i=0;i<(kind==ADMIN_ASR_AUDIO8 ? 3 : 1);i++) {
        const char *path=vjson_str(vjson_obj_get(cfg,keys[i]));
#ifdef _WIN32
        path=asr_native_path(path,native[i],sizeof(native[i])) ? native[i] : NULL;
#endif
        struct stat sb;
        if (!path || !*path || stat(path,&sb) || !S_ISREG(sb.st_mode)) {
            status=503; message=i==0 ? "ASR model file unavailable" : i==1 ? "Audio8 map file unavailable" : "Audio8 assets file unavailable"; goto reply;
        }
        argv[argc++]=path;
    }
    if (!asr_bin(kind,bin,sizeof(bin))) { status=503; message="ASR executable unavailable"; goto reply; }
    size_t wav_arg=argc++;
    if (kind==ADMIN_ASR_AUDIO8) argv[argc++]="-";
    status=asr_execute(argv,wav_arg,req,out,&used);
    if (status!=200) { message=status==504 ? "ASR recognition timed out" : "ASR recognition failed or output exceeded limit"; goto reply; }
    if (memchr(out,0,used)) { status=500; message="invalid ASR text"; goto reply; }
    if (used && out[used-1]=='\n') { used--; if (used && out[used-1]=='\r') used--; }
    out[used]=0;
    message=out;
reply:
    resp->status=status;
    VJson *root=vjson_new_object();
    if (root) vjson_obj_set(root,status==200 ? "text" : "error",vjson_new_string(message));
    admin_json_reply_cap(resp,root,6*strlen(message)+64);
    vjson_free(cfg); free(cfg_buf); free(out);
}
#endif
