"""Exercise the Linux admin handler and private worker without a board microphone."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux ALSA worker')
class ZipformerCaptureTest(unittest.TestCase):
    def test_admin_requests(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = root / 'admin'
            source = r'''
#include "src/serve/vllm_admin.c"
FILE *__real_fopen(const char *, const char *);
FILE *__wrap_fopen(const char *name, const char *mode) {
    if (!strcmp(name,"/proc/asound/pcm")) {
        static char devices[]="00-00: test mic : capture 1\n";
        return fmemopen(devices,strlen(devices),"r");
    }
    return __real_fopen(name,mode);
}
int main(void) {
    char action[20], body[200], peer[20];
    while (scanf("%19s %19s %199s",peer,action,body)==3) {
        VHttpRequest req={.peer_loopback=!strcmp(peer,"local"), .peer_ipv4="192.0.2.1",
            .method=!strcmp(action,"devices")?"GET":"POST", .raw="POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\r\n",
            .body=body,.body_len=strlen(body)};
        VHttpResponse resp={.status=200};
        handle_admin_capture(&req,&resp,action,1);
        printf("%d %s\n",resp.status,resp.body);
        fflush(stdout);
        free(resp.body_owned);
    }
    return 0;
}
'''
            includes = ['-Iinclude/' + x for x in ('common', 'core', 'model', 'media', 'serve')]
            subprocess.run(['cc', '-D_GNU_SOURCE', '-I.', *includes, '-ffunction-sections', '-fdata-sections',
                            '-Wl,--gc-sections,--wrap=fopen', '-x', 'c', '-', 'src/serve/vllm_http.c',
                            '-pthread', '-lm', '-o', str(harness)], input=source, text=True, cwd=repo, check=True)
            helper = root / 'fixture.py'
            helper.write_text('import sys\nsys.path.insert(0, %r)\n' % str(Path(__file__).resolve().parent) + '''
import subprocess, streaming_asr, socket
from pathlib import Path
launch = subprocess.Popen
root = Path(sys.argv[1]).parent
class Model:
    def __init__(self, config):
        with (root/'loads').open('a') as f: f.write('load\\n')
    def start(self): self.n = 0
    def accept(self, pcm):
        self.n += len(pcm)//2
        return str(self.n), self.n >= 4
    def finish(self): return str(self.n)+'!'
    def cancel(self): pass
    def close(self): pass
streaming_asr.StreamingAsr = Model
def capture(argv, **kwargs):
    assert argv[:4] == ['/usr/bin/arecord','-q','-D','plughw:0,0']
    return launch([sys.executable, str(root/'mic.py'), str(root/'endpoint')], **kwargs)
subprocess.Popen = capture
import zipformer_capture as worker
worker.CAPTURE_SECONDS = worker.RESULT_SECONDS = 1
with socket.socket(fileno=0) as control:
    worker.serve(control, worker.StreamingAsr({}))
''', encoding='utf8')
            (root / 'mic.py').write_text('''
import os, sys, time
from pathlib import Path
os.write(1, b'00')
time.sleep(.2)
os.write(1, b'11')
while not Path(sys.argv[1]).exists():
    time.sleep(.01)
os.write(1, b'2233')
time.sleep(10)
''')
            config = root / 'model.json'
            config.write_text('{}')
            env = dict(os.environ, KESTREL_ZIPFORMER_HELPER=str(helper), KESTREL_ZIPFORMER_CONFIG=str(config))
            with subprocess.Popen([str(harness)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True) as proc:
                def call(action, data, status=200, peer='local'):
                    proc.stdin.write(f'{peer} {action} {json.dumps(data, separators=(",", ":"))}\n')
                    proc.stdin.flush()
                    code, body = proc.stdout.readline().split(' ', 1)
                    self.assertEqual(int(code), status, body)
                    return json.loads(body)

                try:
                    for action in ('devices', 'start', 'poll', 'stop', 'cancel'):
                        call(action, {}, 403, 'remote')
                    device = {'device': call('devices', {})['devices'][0]['id']}
                    call('start', {'device': 'plughw:0,0;id'}, 400)
                    session = call('start', device)
                    call('start', device, 409)
                    call('poll', {'id': 'f'*32}, 404)
                    deadline = time.monotonic() + 5
                    while call('poll', session) != {'text': '2', 'final': False}:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.02)
                    self.assertEqual(call('stop', session), {'text': '2!', 'final': True})
                    self.assertEqual(call('poll', session), call('stop', session))
                    second = call('start', device)
                    self.assertNotEqual(second, session)
                    call('cancel', second)
                    call('poll', second, 404)
                    third = call('start', device)
                    (root/'endpoint').touch()
                    deadline = time.monotonic() + 5
                    while not (result := call('poll', third))['final']:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.02)
                    self.assertEqual(result['text'], '4!')
                    (root/'endpoint').unlink()
                    abandoned = call('start', device)
                    time.sleep(1.4)
                    self.assertEqual(call('poll', abandoned), {'text': '2!', 'final': True})
                    time.sleep(1.4)
                    call('poll', abandoned, 404)
                    self.assertEqual((root/'loads').read_text(), 'load\n')
                finally:
                    proc.stdin.close()
                    proc.wait(timeout=3)
