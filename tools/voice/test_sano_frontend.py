import json
import os
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call
from pathlib import Path
import unittest
from unittest.mock import patch
import wave

import sano_frontend
import tts_stream

CONFIG = Path(__file__).resolve().parents[3] / 'modls/sanoTTS_ZH/piper-phoneme-config.json'


class SanoTests(unittest.TestCase):
    def test_chinese_temperatures_and_english_routing(self):
        with patch.dict(os.environ, KESTREL_SANO_NATIVE='sano_native'):
            self.assertEqual(list(tts_stream.language_parts('气温-7°C，湿度50%。Ready!')),
                             [('zh', '气温-7°C，湿度50%。'), ('en', 'Ready!')])

    def test_frontend_native_options(self):
        engine = sano_frontend.Sano.__new__(sano_frontend.Sano)
        engine.native, engine.model, engine.rate = 'native', 'model', 22050
        engine.sentences = Mock(return_value=[[1, 2]])

        def native(command, **kwargs):
            with wave.open(str(command[3]), 'wb') as wav:
                wav.setparams((1, 2, engine.rate, 0, 'NONE', ''))
                wav.writeframes(b'\x12\x34')

        with patch.object(sano_frontend.subprocess, 'run', side_effect=native) as run:
            for options, flags in [((), []), ((1.5, 3), ['--speed', '1.5', '--cpu', '3'])]:
                self.assertEqual(engine.synthesize('银行。', *options), b'\x12\x34')
                argv = run.call_args.args[0]
                self.assertEqual(argv[:3], ['native', 'model', '1,2'])
                self.assertEqual(argv[4:], flags)

    def test_install_discovery_and_validation(self):
        with TemporaryDirectory() as tmp, patch.object(tts_stream, 'ROOT', Path(tmp)), patch.dict(os.environ, {}, clear=True):
            path = Path(tmp) / 'config.json'
            os.environ['KESTREL_TTS_CONFIG'] = str(path)
            self.assertEqual(tts_stream.sano_settings(), (False, 1, -1))
            path.write_text('{}')
            self.assertEqual(tts_stream.sano_settings(), (False, 1, -1))
            directory = Path(tmp) / 'sano'
            (directory / 'g2pW').mkdir(parents=True)
            for name in ('sano_native', 'model.vqf', 'piper-phoneme-config.json'):
                (directory / name).touch()
            self.assertEqual(tts_stream.sano_settings(), (True, 1, -1))
            for key, value in [('enabled', 1), ('speed', True), ('speed', 0.49), ('speed', 2.1),
                               ('cpu', True), ('cpu', -2), ('cpu', 0.5), ('cpu', 99999)]:
                path.write_text(json.dumps({'sano_tts_' + key: value}))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    tts_stream.sano_settings()

    def test_live_configuration_and_cache(self):
        with TemporaryDirectory() as tmp, patch.object(tts_stream, 'ROOT', Path(tmp)), \
             patch.dict(os.environ, {'KESTREL_SANO_NATIVE': 'native'}, clear=True), \
             patch.object(os, 'sched_getaffinity', return_value={3}, create=True), \
             patch.object(tts_stream, 'generation_version', return_value='base'), \
             patch.object(tts_stream, 'Model') as legacy, patch.object(tts_stream, 'SanoChinese') as sano:
            path = Path(tmp) / 'main.json'
            os.environ['KESTREL_TTS_CONFIG'] = str(path)
            def requests():
                for enabled, speed, cpu in [(True, 1, -1), (False, 1, -1), (True, 2, -1),
                                            (True, 2, 3), (True, 1, -1)]:
                    path.write_text(json.dumps(dict(sano_tts_enabled=enabled, sano_tts_speed=speed, sano_tts_cpu=cpu)))
                    yield 'W银行。\n'.encode()
            pcm = b'\x00\x08' * 100
            sano.return_value.version = 'real-model-version'
            sano.return_value.generate.return_value = legacy.return_value.generate.return_value = pcm
            with patch.object(tts_stream.sys, 'stdin', Mock(buffer=requests())), patch.object(tts_stream, 'send') as send:
                tts_stream.main()
            self.assertEqual([args[1][-1] for args, _ in send.call_args_list if args[0] == b'F'], [0, 0, 0, 0, 1])
            self.assertEqual(sano.return_value.generate.call_args_list,
                             [call('银行。', 1, -1), call('银行。', 2, -1), call('银行。', 2, 3)])
            legacy.return_value.generate.assert_called_once_with('银行。')

    @unittest.skipUnless(os.getenv('KESTREL_SANO_NATIVE') and os.getenv('KESTREL_SANO_MODEL'), 'requires native and VQF')
    def test_native_timing_and_affinity(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'result.wav'
            cmd = [os.environ['KESTREL_SANO_NATIVE'], os.environ['KESTREL_SANO_MODEL'],
                   '1,25,45,65,0,14,36,65,0,69,0,2', str(path)]
            def synth(*options):
                subprocess.run(cmd + list(options), check=True)
                with wave.open(str(path), 'rb') as wav:
                    self.assertEqual(wav.getframerate(), 22050)
                    return wav.readframes(wav.getnframes())
            default = synth()
            self.assertEqual(default, synth('--speed', '1', '--cpu', '-1'))
            self.assertLess(len(synth('--speed', '2')), len(default))
            self.assertGreater(len(synth('--speed', '0.5')), len(default))
            if hasattr(os, 'sched_getaffinity'):
                allowed = os.sched_getaffinity(0)
                self.assertEqual(default, synth('--cpu', str(min(allowed))))
                self.assertNotEqual(subprocess.run(cmd + ['--cpu', str(max(allowed) + 1)]).returncode, 0)

    @unittest.skipUnless(os.getenv('KESTREL_SANO_G2PW_DIR'), 'requires Piper zh and g2pW assets')
    def test_real_g2pw_and_native_contract(self):
        engine = sano_frontend.Sano(__file__, CONFIG, CONFIG, os.environ['KESTREL_SANO_G2PW_DIR'])
        self.assertEqual(list(engine.sentences('银行。')),
                         [[1, 25, 45, 65, 0, 14, 36, 65, 0, 69, 0, 2]])
        self.assertEqual(list(engine.sentences('女儿。')),
                         [[1, 10, 58, 66, 0, 3, 62, 65, 0, 69, 0, 2]])
        self.assertEqual(list(engine.sentences('气温-7°C，湿度50%。')),
                         list(engine.sentences('气温零下七度，湿度百分之五十。')))
        chunks = list(engine.sentences('妈' * 110))
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(ids) <= 432 for ids in chunks))
        reference = engine.encode(engine.phonemizer.phonemize('妈' * 110)[0], engine.id_map)
        self.assertEqual(sum((ids[1:-1] for ids in chunks), []), reference[1:-1])

        def native(argv, **kwargs):
            binary, model, ids, output = argv
            self.assertEqual((binary, model), (Path(__file__).resolve(), CONFIG))
            self.assertEqual(ids, '1,25,45,65,0,14,36,65,0,69,0,2')
            with wave.open(str(output), 'wb') as wav:
                wav.setparams((1, 2, 22050, 0, 'NONE', ''))
                wav.writeframes(b'\x00\x01' * 128)

        with patch.object(sano_frontend.subprocess, 'run', side_effect=native) as run:
            self.assertEqual(engine.synthesize('银行。'), b'\x00\x01' * 128)
            run.assert_called_once()
