import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

import kitten_frontend as kitten
import tts_stream as worker


class FrontendTests(unittest.TestCase):
    def test_reference_ids(self):
        self.assertEqual(kitten.token_ids('həlˈoʊ, wˈɜːld!'),
                         [0, 50, 83, 54, 156, 57, 135, 16, 3, 16, 65, 156, 87, 158, 54, 46, 16, 5, 0])
        self.assertEqual(kitten.token_ids('a☃'), [0, 43, 16, 0])
        self.assertEqual(len(kitten.token_ids('a' * 510)), 512)
        for text in (' ', '☃', 'a' * 511):
            with self.assertRaises(ValueError):
                kitten.token_ids(text)

    def test_invalid_options(self):
        for voice, speed in [('bad', 1), (kitten.DEFAULT_VOICE, 0), (kitten.DEFAULT_VOICE, float('nan'))]:
            with self.assertRaises(ValueError):
                kitten.Kitten(__file__, __file__, voice, speed)
        with self.assertRaises(FileNotFoundError):
            kitten.Kitten('missing-kitten-native', __file__)

    def test_invalid_wav(self):
        engine = kitten.Kitten.__new__(kitten.Kitten)
        engine.native = engine.model = Path(__file__)
        engine.speed, engine.voice = 1., kitten.DEFAULT_VOICE
        engine.phonemizer = Mock()
        engine.phonemizer.phonemize.return_value = ['hi']
        def bad_wav(cmd, **kwargs):
            with wave.open(cmd[-1], 'wb') as out:
                out.setparams((1, 2, 8000, 0, 'NONE', ''))
                out.writeframes(bytes(10))
        with patch.object(kitten.subprocess, 'run', side_effect=bad_wav), self.assertRaisesRegex(ValueError, '24 kHz'):
            engine.synthesize('Hi')

    def test_stream_routing_cache_and_failure(self):
        def request(text):
            frames = []
            with patch.object(worker.sys, 'stdin', Mock(buffer=io.BytesIO(b'W' + text.encode() + b'\n'))), \
                 patch.object(worker, 'send', side_effect=lambda k, data=b'': frames.append((k, data))):
                worker.main()
            return frames

        pcm = b'\x00\x08' * 100
        with TemporaryDirectory() as temp, patch.object(worker, 'ROOT', Path(temp)), \
             patch.object(worker, 'generation_version', return_value='base'), \
             patch.object(worker, 'English') as english, patch.object(worker, 'Model') as chinese, \
             patch.object(worker, 'KittenEnglish') as selected, patch.dict(os.environ, {}, clear=True):
            english.return_value.generate.return_value = chinese.return_value.generate.return_value = pcm
            selected.return_value.version = 'voice1'
            selected.return_value.generate.return_value = pcm
            text = '欢迎。Hello!'
            frames = request(text)
            self.assertEqual([k for k, _ in frames], [b'R', b'F', b'P', b'P', b'G', b'D'])
            english.return_value.generate.assert_called_once_with('Hello!')
            selected.assert_not_called()
            os.environ['KESTREL_KITTEN_NATIVE'] = 'test'
            frames = request(text)
            self.assertEqual(frames[0], (b'R', worker.U32.pack(8000)))
            self.assertEqual(frames[1][1][-1], 0)
            selected.return_value.generate.assert_called_once_with('Hello!')
            self.assertEqual(chinese.return_value.generate.call_count, 2)
            self.assertEqual(request(text)[1][1][-1], 1)
            selected.return_value.generate.side_effect = RuntimeError('failed native process')
            self.assertEqual(request('New phrase!')[-1][0], b'E')
            self.assertEqual(request('中文。')[-1][0], b'D')


if __name__ == '__main__':
    unittest.main()
