"""Live acceptance on an authorized LAN PC: python test_tts_edge.py URL SSH_TARGET."""
import json
import subprocess
import sys
import threading
import time
from playwright.sync_api import sync_playwright

TEXT = '你好。请听第一条天气预报。今天白天多云，最高气温二十三度。夜间气温有所下降，出门请带好外套。明天上午再见。'
PROBE = '''
import glob, pathlib, time
end = time.monotonic() + 360
paths = [pathlib.Path(p) for p in glob.glob('/proc/asound/card*/pcm*p/sub*/status')]
last = None
while time.monotonic() < end:
    running = [str(p) for p in paths if 'state: RUNNING' in p.read_text()]
    if running != last:
        print(','.join(running) or 'closed', flush=True)
        last = running
    time.sleep(.015)
'''
HOOK = '''() => {
 window.tt = {starts:0, maxAhead:0};
 document.addEventListener('submit', e => {if(e.target.id==='tts-form') window.tt={t:performance.now(), starts:0, maxAhead:0}}, true);
 const start=AudioBufferSourceNode.prototype.start;
 AudioBufferSourceNode.prototype.start=function(when){
   const r=start.apply(this,arguments); if(!tt.starts++) tt.queueMs=performance.now()-tt.t;
   tt.maxAhead=Math.max(tt.maxAhead,when+this.buffer.duration-this.context.currentTime); return r;
 };
}'''


def main(url, target):
    # Keep SSH open so handshake latency does not affect hardware-state timing.
    probe = subprocess.Popen(['ssh', target, 'python3 -u -'], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, encoding='utf-8')
    probe.stdin.write(PROBE); probe.stdin.close()
    while (state := probe.stdout.readline()) and state.strip() != 'closed':
        pass
    assert state, 'no idle ALSA baseline'
    transitions = []
    def observe():
        for line in probe.stdout:
            transitions.append((time.monotonic(), line.strip()))
    threading.Thread(target=observe, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel='msedge', headless=False, args=['--no-proxy-server'])
            page = browser.new_page(); page.goto(url); page.evaluate(HOOK)
            print('Edge', browser.version, 'secure context', page.evaluate('isSecureContext'), flush=True)
            for mode, stop in [('browser', False), ('board', False), ('browser', True), ('board', True), ('board', False), ('browser', False)]:
                page.select_option('#tts-output', mode); page.fill('#tts-text', TEXT)
                before = len(transitions); start = time.monotonic()
                page.locator('#tts-form button[type=submit]').click()
                submit = page.evaluate('performance.timeOrigin + tt.t') / 1000
                start = time.monotonic() - (time.time() - submit)
                if stop:
                    if mode == 'board':
                        until = time.monotonic()+30
                        while len(transitions) == before and time.monotonic()<until: page.wait_for_timeout(20)
                        assert len(transitions)>before, 'ALSA never started'
                    else: page.wait_for_function('tt.starts > 0')
                    page.click('#tts-stop')
                page.wait_for_function("document.querySelector('#tts-stop').disabled", timeout=90000)
                page.wait_for_timeout(250)
                if mode == 'board':
                    # PipeWire's default ALSA sink can stay active after aplay exits.
                    until = time.monotonic() + 12
                    while time.monotonic() < until and (len(transitions) == before or transitions[-1][1] != 'closed'):
                        page.wait_for_timeout(50)
                changes = [(round((t-start)*1000), state) for t,state in transitions[before:]]
                msg = page.inner_text('#tts-status'); metrics=page.evaluate('tt')
                print(json.dumps(dict(mode=mode, stop=stop, status=msg, audio=metrics, alsa=changes), ensure_ascii=False), flush=True)
                assert ('已停止' if stop else '播放完成') in msg
                if mode == 'board':
                    assert not metrics['starts'] and changes and changes[-1][1] == 'closed'
                else:
                    assert metrics['starts'] and not changes and metrics['maxAhead'] < 0.8
            page.reload(); assert page.input_value('#tts-output') == 'browser'
            page.select_option('#tts-output','board'); page.reload(); assert page.input_value('#tts-output')=='board'
            browser.close()
    finally:
        probe.terminate(); probe.wait()


if __name__ == '__main__':
    main(*sys.argv[1:])
