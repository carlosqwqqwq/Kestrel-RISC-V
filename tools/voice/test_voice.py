import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import voice

SILENCE = bytes(3200)
SPEECH = b'\x00\x20'*1600

class FakeKws:
    def __init__(self):
        self.hit = 'demo'
        self.resets = 0
    def feed(self, pcm):
        result, self.hit = self.hit, ''
        return result
    def reset(self):
        self.resets += 1

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.log)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)
        self.c = json.loads(Path(__file__).with_name('demo.json').read_text(encoding='utf-8'))
        self.kws = FakeKws()
    def make(self):
        voice.validate(self.c)
        return voice.Voice(self.c, self.kws, self.tmp.name)
    def events(self):
        return [json.loads(x) for x in self.log.getvalue().splitlines()]
    def capture(self, v):
        v.feed(SPEECH)
        v.feed(SPEECH)
        v.feed(SPEECH)
        for _ in range(8): v.feed(SILENCE)
    def test_admin_config_precedence_and_defaults(self):
        root = Path(self.tmp.name)
        managed = root / 'webmgr' / 'config.json'
        explicit = root / 'override.json'
        with patch.dict(voice.os.environ, {'VLLM_MGR_REPO': str(root), 'VLLM_ADMIN_CONFIG': ''}):
            self.assertEqual(voice.apply_wake_config(self.c, None), (self.c, ''))
            managed.parent.mkdir()
            managed.write_text(json.dumps({'asr_wake_word': '小智小智'}), encoding='utf-8')
            self.assertEqual(voice.apply_wake_config(self.c, None), (self.c, '小智小智'))
            voice.os.environ['VLLM_ADMIN_CONFIG'] = str(explicit)
            with self.assertRaises(FileNotFoundError):
                voice.apply_wake_config(self.c, None)
            explicit.write_text('{"asr_wake_word":"  ","asr_listen_backend":"paraformer","asr_paraformer_vqf":"env.vqf"}', encoding='utf-8')
            self.c['paraformer_cli'] = str(root / 'cli')
            effective, word = voice.apply_wake_config(self.c, None)
            self.assertEqual((effective['asr_cli'], effective['asr_model'], word), (self.c['paraformer_cli'], 'env.vqf', ''))
            explicit.write_text('{"asr_wake_word": null}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'string'):
                voice.apply_wake_config(self.c, None)
            self.assertEqual(voice.apply_wake_config(self.c, managed), (self.c, '小智小智'))
            commands = dict(self.c, mode='commands')
            with patch('voice.Kws') as kws:
                voice.open_kws(*voice.apply_wake_config(commands, explicit))
                kws.assert_called_once_with(commands)

    def test_switch_to_audio8_uses_matching_cli_and_assets(self):
        root = Path(self.tmp.name)
        service = root / 'admin.json'
        config = dict(self.c, asr_backend='paraformer')
        saved = dict(asr_listen_backend='audio8', asr_audio8_vqf='voice.vqf', asr_audio8_map='voice.map')
        service.write_text(json.dumps(saved), encoding='utf-8')
        with patch.dict(voice.os.environ, {'KESTREL_AUDIO8_BIN': str(root / 'audio8')}):
            with self.assertRaisesRegex(ValueError, 'asr_audio8_assets'):
                voice.apply_wake_config(config, service)
            saved['asr_audio8_assets'] = 'voice.assets'
            service.write_text(json.dumps(saved), encoding='utf-8')
            effective, _ = voice.apply_wake_config(config, service)
        voice.validate(effective)
        self.assertEqual([effective[key] for key in ('asr_backend', 'asr_cli', 'asr_model', 'asr_map', 'asr_assets')],
                         ['audio8', str(root / 'audio8'), 'voice.vqf', 'voice.map', 'voice.assets'])

    def test_sidecar_fallback_and_reply_inheritance(self):
        service = Path(self.tmp.name) / 'service.json'
        sidecar = Path(str(service) + '.wake-asr.json')
        self.c.update(asr_backend='paraformer', reply_wavs={'original': 'original.wav'})
        sidecar.write_text('{"asr_backend":"inherit","reply_wavs":{"old":"old.wav"}}', encoding='utf-8')
        effective, _ = voice.apply_wake_config(self.c, service)
        self.assertEqual(effective['asr_backend'], 'paraformer')
        self.assertEqual(effective['reply_wavs'], {'old': 'old.wav'})
        sidecar.write_text('unreadable old config', encoding='utf-8')
        for saved, replies in [({'asr_listen_backend': ''}, self.c['reply_wavs']),
                               ({'asr_reply_wavs_json': ''}, self.c['reply_wavs']),
                               ({'asr_reply_wavs_json': '{}'}, {})]:
            with self.subTest(saved=saved):
                service.write_text(json.dumps(saved), encoding='utf-8')
                effective, _ = voice.apply_wake_config(self.c, service)
                self.assertEqual(effective['reply_wavs'], replies)
                self.assertEqual(effective['asr_backend'], 'paraformer')

    def test_main_passes_saved_listener_settings_to_zipformer(self):
        root = Path(self.tmp.name)
        service = root / 'service.json'
        paths = {'zipformer_' + name: str(root / name) for name in ('bridge', 'encoder', 'decoder', 'joiner', 'tokens')}
        expected = dict(paths, zipformer_threads=3, zipformer_endpoint_s=0.8)
        saved = {'asr_' + key: value for key, value in expected.items()}
        replies = {'你好': 'answer.wav'}
        saved.update(asr_listen_backend='zipformer', asr_reply_wavs_json=json.dumps(replies), asr_wake_word='小智')
        service.write_text(json.dumps(saved), encoding='utf-8')
        self.check_main_listener(service, expected, replies)

    @unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('cc'), 'requires Linux C compiler')
    def test_admin_listener_save_to_main(self):
        root = Path(self.tmp.name)
        service = root / 'service.json'
        service.write_text(json.dumps({'asr_wake_word': '小智'}), encoding='utf-8')
        paths = {'zipformer_' + name: str(root / name) for name in ('bridge', 'encoder', 'decoder', 'joiner', 'tokens')}
        Path(str(service) + '.wake-asr.json').write_text(json.dumps(paths), encoding='utf-8')
        # Invoke the same POST handler as the form, including its migration and disk writer.
        harness = r'''
#include "src/serve/vllm_admin.c"
int main(int argc, char **argv) {
    VLLMServerCtx ctx = {.config_path = argv[1]};
    VHttpRequest req = {.method="POST", .path="/admin/api/asr/listen", .peer_loopback=1,
        .raw="POST /admin/api/asr/listen HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\r\n",
        .body=argv[2], .body_len=strlen(argv[2])};
    VHttpResponse resp = {.status=200};
    handle_wake_settings(&ctx, &req, &resp);
    puts(resp.body);
    return resp.status != 200;
}
'''
        repo = Path(__file__).resolve().parents[2]
        includes = ['-Iinclude/' + group for group in ('common', 'core', 'model', 'media', 'serve')]
        writer = root / 'admin-save'
        subprocess.run(['cc', '-D_GNU_SOURCE', '-I.', *includes, '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
                        '-x', 'c', '-', 'src/serve/vllm_http.c', '-pthread', '-lm', '-o', str(writer)],
                       cwd=repo, input=harness, text=True, check=True)
        patch_data = dict(asr_listen_backend='zipformer', asr_zipformer_threads=4, asr_zipformer_endpoint_s=0.75,
                          asr_reply_wavs_json=json.dumps({'你好': 'answer.wav'}, ensure_ascii=False))
        subprocess.run([str(writer), str(service), json.dumps(patch_data, ensure_ascii=False)], check=True)
        self.check_main_listener(service, dict(paths, zipformer_threads=4, zipformer_endpoint_s=0.75), {'你好': 'answer.wav'})

    def check_main_listener(self, service, expected, replies):
        root = service.parent
        config = root / 'voice.json'
        config.write_text(json.dumps(self.c), encoding='utf-8')
        argv = ['voice.py', '--config', str(config), '--admin-config', str(service), '--mic', 'test', '--output', str(root)]
        with patch('sys.argv', argv), patch('voice.Kws'), patch('voice.keyword_line', return_value='x @小智') as keyword, \
             patch('voice.open_stream') as stream, patch('voice.listen_microphone') as mic, \
             patch.object(Path, 'read_text', autospec=True, side_effect=Path.read_text) as reads:
            voice.main()
        effective = stream.call_args.args[0]
        self.assertEqual({key: effective[key] for key in expected}, expected)
        self.assertEqual(effective['asr_backend'], 'zipformer')
        keyword.assert_called_once_with('小智', effective)
        self.assertEqual(mic.call_args.args[0].replies, replies)
        self.assertEqual([call.args[0] for call in reads.call_args_list], [config, service])

    def test_reuse_single_keyword_and_cleanup(self):
        root = Path(self.tmp.name)
        config = dict(self.c, keywords=str(root/'keywords'), tokens=str(root/'tokens'))
        original = 'n ǐ @你\nx iǎo zh ì :2 #0.2 @小智\n'
        Path(config['keywords']).write_text(original, encoding='utf-8')
        Path(config['tokens']).write_text('x 1\niǎo 2\nzh 3\nì 4\n', encoding='utf-8')
        for fail in (False, True):
            paths = []
            def load(c):
                path = Path(c['keywords'])
                paths.append(path)
                self.assertEqual(path.read_text(encoding='utf-8'), original.splitlines()[1] + '\n')
                if fail:
                    raise RuntimeError('load failed')
            with patch('voice.Kws', side_effect=load), patch.dict('sys.modules', {'pypinyin': None}):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'load failed'):
                        voice.open_kws(config, '小智')
                else:
                    voice.open_kws(config, '小智')
            self.assertFalse(paths[0].parent.exists())
            self.assertEqual(Path(config['keywords']).read_text(encoding='utf-8'), original)

    def test_phrase_pronunciation_and_input_errors(self):
        root = Path(self.tmp.name)
        config = dict(self.c, keywords=str(root/'keywords'), tokens=str(root/'tokens'))
        Path(config['keywords']).write_text('', encoding='utf-8')
        word = '重庆音乐女儿'
        parts = 'ch óng q ìng y īn y uè n ǚ ér'
        Path(config['tokens']).write_text('\n'.join(f'{s} {i}' for i, s in enumerate(dict.fromkeys(parts.split()))), encoding='utf-8')
        with patch.dict('sys.modules', {'pypinyin': None}):
            with self.assertRaisesRegex(ValueError, 'pip install pypinyin'):
                voice.keyword_line(word, config)
        for bad in ('小智\n@小智', '小智2'):
            with self.assertRaisesRegex(ValueError, 'Chinese characters'):
                voice.keyword_line(bad, config)
        self.assertEqual(voice.keyword_line(word, config), parts + ' @' + word)
        with self.assertRaisesRegex(ValueError, 'cannot be encoded'):
            voice.keyword_line('法国', config)

    def test_paraformer_backend(self):
        self.c['asr_backend'] = 'paraformer'
        del self.c['asr_map'], self.c['asr_assets']
        result = subprocess.CompletedProcess([], 0, '你好\n'.encode(), b'')
        with patch('voice.subprocess.run', return_value=result) as run:
            self.capture(self.make())
        argv = run.call_args.args[0]
        self.assertEqual(argv[:2], [self.c['asr_cli'], self.c['asr_model']])
        self.assertTrue(argv[2].endswith('.wav'))
        self.assertEqual(len(argv), 3)
        self.assertEqual(run.call_args.kwargs['env']['OMP_NUM_THREADS'], '1')
        self.assertFalse(run.call_args.kwargs['shell'])
        self.assertFalse(next(e for e in self.events() if e['event'] == 'asr_start')['streaming'])
        self.assertEqual(next(e for e in self.events() if e['event'] == 'asr_result')['text'], '你好')

    def test_invalid_backend(self):
        self.c['asr_backend'] = 'invalid'
        with self.assertRaises(ValueError):
            voice.validate(self.c)

    def test_shell_text_is_only_data(self):
        result = subprocess.CompletedProcess([], 0, b'$(touch bad); & echo nope', b'token 151645\n')
        with patch('voice.subprocess.run', return_value=result) as run:
            self.capture(self.make())
        self.assertFalse(run.call_args.kwargs['shell'])
        self.assertEqual(run.call_args.kwargs['env']['VLLM_THREADS'], '8')
        self.assertNotIn('$(touch bad)', str(run.call_args.args))
        self.assertEqual([e for e in self.events() if e['event']=='asr_result'][0]['text'], result.stdout.decode())
    def test_timeout_spawn_exit_recover(self):
        for outcome in (subprocess.TimeoutExpired('stub', 1), OSError('stub'), subprocess.CompletedProcess([], 9, b'', b'failure')):
            self.kws.hit = 'demo'
            v = self.make()
            with patch('voice.subprocess.run', side_effect=outcome if isinstance(outcome, Exception) else None, return_value=outcome):
                self.capture(v)
            self.assertEqual(v.state, 'RECOVERING')
            self.assertFalse(v.pre)
            for _ in range(10): v.feed(SILENCE)
            self.assertEqual(v.state, 'LISTENING')
    def test_command_no_asr(self):
        self.c.update(mode='commands', commands={'demo': 'demo_event'})
        with patch('voice.subprocess.run') as run:
            v = self.make(); v.feed(SPEECH)
        run.assert_not_called()
        event = next(e for e in self.events() if e['event']=='command')
        self.assertFalse(event['executed'])
    def test_feedback_resumes_without_asr_or_recording(self):
        from unittest.mock import Mock
        self.c.update(mode='commands', commands={'demo': 'wake'}, feedback_wav='/fixed/tone.wav')
        v = self.make()
        mic = v.microphone = Mock()
        with patch('voice.subprocess.run', return_value=subprocess.CompletedProcess([], 0, b'', b'')) as run:
            v.feed(SPEECH)
            self.assertEqual(run.call_args.args[0], ['aplay', '-q', '-D', 'default', '/fixed/tone.wav'])
            self.assertFalse(run.call_args.kwargs['shell'])
            for _ in range(10): v.feed(SILENCE)
            self.kws.hit = 'demo'
            v.feed(SPEECH)
        self.assertEqual(v.requests, 2)
        self.assertEqual(v.asr_calls, 0)
        self.assertEqual([x.args for x in mic.set_busy.call_args_list], [(True,), (False,), (True,), (False,)])
        self.assertEqual(list(Path(self.tmp.name).glob('*.wav')), [])

    def test_mic_duration_bounds(self):
        for mode, seconds, allowed in [('commands', 300, True), ('commands', 301, False), ('wake_asr', 31, False)]:
            self.c['mode'] = mode
            config = Path(self.tmp.name)/'config.json'
            config.write_text(json.dumps(self.c), encoding='utf-8')
            argv = ['voice', '--config', str(config), '--mic', 'mock', '--mic-seconds', str(seconds), '--output', self.tmp.name]
            with patch('sys.argv', argv), patch('voice.Kws'), patch('voice.listen_microphone') as listen:
                if allowed:
                    voice.main()
                    self.assertEqual(listen.call_args.args[2], 300)
                else:
                    with self.assertRaises(ValueError): voice.main()
                    listen.assert_not_called()

    def test_empty_short_and_onset_timeout(self):
        with patch('voice.subprocess.run') as run:
            v = self.make(); v.feed(SILENCE)
            for _ in range(30): v.feed(SILENCE)
            self.assertEqual(v.state, 'RECOVERING')
            self.kws.hit='demo'; v=self.make(); v.feed(SPEECH);v.feed(SPEECH);v.finish('eof')
        run.assert_not_called()
    def test_max_bound_and_busy_drop(self):
        self.c['max_capture_ms']=1000
        v=self.make()
        with patch('voice.subprocess.run', return_value=subprocess.CompletedProcess([],0,b'',b'')):
            for _ in range(11): v.feed(SPEECH)
        event=next(e for e in self.events() if e['event']=='capture')
        self.assertLessEqual(event['samples'],16000)
        v.state='ASR_BUSY'; v.feed(SPEECH)
        self.assertEqual(v.requests,1)
    def test_invalid_config_and_pcm(self):
        for key,value in [('mode','asr'),('max_capture_ms',30100),('energy_threshold',float('nan')),('pre_roll_ms',True),('commands',{'demo':'echo ; bad'}),('asr_timeout_s',0)]:
            c=dict(self.c);c[key]=value
            with self.assertRaises(ValueError): voice.validate(c)
        v=self.make()
        with self.assertRaises(ValueError):v.feed(b'1')
        with self.assertRaises(ValueError):v.feed(bytes(3202))
    def test_two_wakes_reset_without_model_reload(self):
        v=self.make()
        with patch('voice.subprocess.run',return_value=subprocess.CompletedProcess([],0,b'ok',b'token 151645 stop\n')) as run:
            self.capture(v)
            for _ in range(10):v.feed(SILENCE)
            self.kws.hit='demo';self.capture(v)
        self.assertEqual(run.call_count,2)
        self.assertEqual(v.requests,2)
        self.assertGreaterEqual(self.kws.resets,3)
        self.assertEqual(sum(e['event']=='ready' for e in self.events()),1)
    def test_asr_marks_busy_then_flushes_recovery(self):
        from unittest.mock import Mock
        mic = Mock()
        v = self.make()
        v.microphone = mic
        def asr(*args, **kwargs):
            mic.set_busy.assert_called_once_with(True)
            self.assertEqual(v.state, 'ASR_BUSY')
            return subprocess.CompletedProcess([], 0, b'ok', b'')
        with patch('voice.subprocess.run', side_effect=asr):
            self.capture(v)
        self.assertEqual([c.args for c in mic.set_busy.call_args_list], [(True,), (False,)])
        mic.close.assert_not_called()
        self.assertEqual(v.state, 'RECOVERING')
        self.assertFalse(v.pre)

    def test_capture_write_error(self):
        v=self.make();v.feed(SPEECH);v.feed(SPEECH);v.feed(SPEECH)
        with patch('voice.wave.open',side_effect=OSError('disk')),patch('voice.subprocess.run') as run:
            v.finish('eof')
        run.assert_not_called();self.assertEqual(v.state,'RECOVERING')

    def test_zipformer_streaming_endpoint_and_reply(self):
        root = Path(self.tmp.name)
        for k in ('zipformer_bridge','zipformer_encoder','zipformer_decoder','zipformer_joiner','zipformer_tokens'):
            self.c[k] = str(root / k)
            Path(self.c[k]).write_bytes(b'x')
        self.c['asr_backend'] = 'zipformer'
        del self.c['asr_cli'], self.c['asr_model'], self.c['asr_map'], self.c['asr_assets']
        self.c['reply_wavs'] = {'你好': str(root / 'hi.wav')}

        class FakeStream:
            def __init__(self): self.calls = []; self.active = False
            def start(self): self.active = True; self.calls.append('start')
            def accept(self, pcm):
                self.calls.append(pcm)
                # Endpoint after the third capture chunk.
                if sum(1 for c in self.calls if isinstance(c, bytes)) >= 3:
                    return '你好', True
                return '', False
            def finish(self): self.active = False; return '你好'
            def close(self): pass

        stream = FakeStream()
        with patch('voice.open_stream', return_value=stream), \
             patch('voice.subprocess.run', return_value=subprocess.CompletedProcess([], 0, b'', b'')) as run:
            v = self.make()
            self.assertIs(v.stream, stream)
            # pre-roll (1 chunk) + keyword hit starts stream and feeds pre-roll.
            v.feed(SPEECH)
            self.assertIn('start', stream.calls)
            # Two more chunks trigger endpoint on the third accept.
            v.feed(SPEECH)
            v.feed(SPEECH)
        events = self.events()
        finish_event = next(e for e in events if e['event'] == 'asr_result')
        self.assertEqual(finish_event['backend'], 'zipformer')
        self.assertEqual(finish_event['stop'], 'stream_endpoint')
        self.assertEqual(finish_event['text'], '你好')
        feedback = next(e for e in events if e['event'] == 'feedback')
        self.assertEqual(feedback['wav'], self.c['reply_wavs']['你好'])
        self.assertEqual(run.call_args.args[0][:4], ['aplay', '-q', '-D', 'default'])
        self.assertEqual(v.state, 'RECOVERING')

    def test_zipformer_strips_keyword_from_text(self):
        root = Path(self.tmp.name)
        for k in ('zipformer_bridge','zipformer_encoder','zipformer_decoder','zipformer_joiner','zipformer_tokens'):
            self.c[k] = str(root / k)
            Path(self.c[k]).write_bytes(b'x')
        self.c['asr_backend'] = 'zipformer'
        del self.c['asr_cli'], self.c['asr_model'], self.c['asr_map'], self.c['asr_assets']

        class FakeStream:
            def start(self): pass
            def accept(self, pcm): return '小智你好世界', False
            def finish(self): return '小智你好世界'
            def close(self): pass

        self.kws.hit = '小智'
        with patch('voice.open_stream', return_value=FakeStream()):
            v = self.make()
            v.feed(SPEECH)
            v.feed(SPEECH)
            for _ in range(8): v.feed(SILENCE)
        result = next(e for e in self.events() if e['event'] == 'asr_result')
        self.assertEqual(result['normalized_text'], '你好世界')

class PipeTests(unittest.TestCase):
    def child(self, script):
        import sys
        spawn = subprocess.Popen
        def factory(*args, **kwargs):
            return spawn([sys.executable, '-u', '-c', script], stdout=subprocess.PIPE,
                         stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        return patch('voice.subprocess.Popen', side_effect=factory)

    def wait(self, mic, predicate):
        with mic.condition:
            self.assertTrue(mic.condition.wait_for(predicate, 3))

    def test_short_reads_single_spawn_clean_eof(self):
        script = "import os,time; os.write(1,b'a'); time.sleep(.05); os.write(1,b'b'*3199)"
        with self.child(script) as spawn:
            mic = voice.Microphone('mock')
            self.addCleanup(mic.close)
            self.assertEqual(mic.read(3), b'a'+b'b'*3199)
            self.assertEqual(mic.read(3), b'')
            self.assertEqual(spawn.call_count, 1)
            self.assertNotIn('-s', spawn.call_args.args[0])
            mic.close()
            self.assertFalse(mic.reader.is_alive())
            self.assertIsNotNone(mic.process.poll())
            mic.process.stdin.close(); mic.process.stderr.close()

    def test_partial_eof_and_nonzero(self):
        for script, message in [("import os; os.write(1,b'abc')", 'partial microphone'),
                                ("raise SystemExit(7)", 'code 7')]:
            with self.child(script):
                mic = voice.Microphone('mock')
                try:
                    with self.assertRaisesRegex(OSError, message): mic.read(3)
                finally:
                    mic.close()
                    mic.process.stdin.close(); mic.process.stderr.close()

    def test_busy_drain_generation_flush_bounded_queue_shutdown(self):
        script = "import os\nwhile True:\n c=os.read(0,1)\n if not c: break\n os.write(1,c*3200)\n"
        with self.child(script) as spawn:
            mic = voice.Microphone('mock')
            mic.start()
            try:
                mic.process.stdin.write(b'AAAAAA')
                self.wait(mic, lambda: mic.dropped >= 4)
                with mic.condition: self.assertEqual(len(mic.queue), 2)
                mic.set_busy(True)
                before = mic.dropped
                mic.process.stdin.write(b'B'*40)
                self.wait(mic, lambda: mic.dropped >= before+40)
                with mic.condition: self.assertFalse(mic.queue)
                mic.set_busy(False)
                # The read already in flight belongs to the old generation.
                mic.process.stdin.write(b'CF')
                self.assertEqual(mic.read(3), b'F'*3200)
                self.assertEqual(spawn.call_count, 1)
            finally:
                mic.close()
                mic.process.stdin.close(); mic.process.stderr.close()
            self.assertFalse(mic.reader.is_alive())
            self.assertIsNotNone(mic.process.poll())
            mic.close()
            with self.assertRaises(RuntimeError): mic.read(1)

    def test_no_spawn_until_explicit_read_and_spawn_failure(self):
        with patch('voice.subprocess.Popen', side_effect=OSError('no device')) as spawn:
            mic = voice.Microphone('mock')
            spawn.assert_not_called()
            with self.assertRaisesRegex(OSError, 'no device'): mic.read(1)
            mic.close()
            self.assertEqual(spawn.call_count, 1)

    def test_timeout_releases_blocked_child(self):
        with self.child("import os; os.read(0,1)"):
            mic = voice.Microphone('mock')
            try:
                with self.assertRaises(TimeoutError): mic.read(.05)
            finally:
                mic.close()
                mic.process.stdin.close(); mic.process.stderr.close()
            self.assertFalse(mic.reader.is_alive())

if __name__=='__main__': unittest.main()
