import base64
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
import unittest
import wave
from unittest.mock import Mock, patch

from PIL import Image

from telegram_media import MAX_FILE_BYTES, TelegramMediaError, message_media, prepare_media, prepare_video


class TelegramMediaTests(unittest.TestCase):
    def download(self, kind, path, contents):
        response = Mock(status_code=200, headers={})
        response.iter_content.return_value = [contents]
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        get_file = Mock(return_value={'file_path': path})
        with patch('telegram_media.requests.get', return_value=response) as request:
            result = prepare_media('test-only', {'kind': kind, 'file_id': 'fixture'}, get_file)
        get_file.assert_called_once_with('fixture')
        self.assertTrue(request.call_args.args[0].startswith('https://api.telegram.org/file/'))
        self.assertFalse(request.call_args.kwargs['allow_redirects'])
        return result

    def test_photo_is_normalized_for_the_telegram_context_budget(self):
        source = io.BytesIO()
        Image.new('RGB', (1300, 1100)).save(source, 'PNG')
        prepared = self.download('vision', 'photos/file_1.jpg', source.getvalue())
        with Image.open(io.BytesIO(base64.b64decode(prepared['data']))) as image:
            self.assertEqual(image.format, 'JPEG')
            self.assertEqual(max(image.size), 1024)

    def test_large_files_and_unsafe_paths_are_rejected_before_download(self):
        with patch('telegram_media.requests.get') as request:
            get_file = Mock()
            with self.assertRaisesRegex(TelegramMediaError, '8 MiB'):
                prepare_media('test-only', {'kind': 'vision', 'file_id': 'fixture',
                                            'file_size': MAX_FILE_BYTES + 1}, get_file)
            get_file.assert_not_called()
            with self.assertRaisesRegex(TelegramMediaError, 'attachment path'):
                prepare_media('test-only', {'kind': 'vision', 'file_id': 'fixture'},
                              lambda _: {'file_path': 'voice/../private.ogg'})
            request.assert_not_called()

    @unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg required to test voice note decoding')
    def test_telegram_opus_voice_note_is_decoded_to_ollama_wav(self):
        opus = subprocess.check_output([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
            '-i', 'sine=frequency=440:duration=0.25', '-c:a', 'libopus', '-f', 'ogg', 'pipe:1',
        ], timeout=10)
        prepared = self.download('audio', 'voice/file_2.oga', opus)
        with wave.open(io.BytesIO(base64.b64decode(prepared['data']))) as audio:
            self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1, 2, 16000))
            self.assertAlmostEqual(audio.getnframes() / audio.getframerate(), 0.25, places=2)

    def test_regular_video_and_circle_metadata(self):
        for field in ('video', 'video_note'):
            self.assertEqual(message_media({field: {'file_id': 'clip', 'duration': 3}}),
                             {'kind': 'video', 'file_id': 'clip', 'duration': 3, 'file_size': None})

    def test_long_video_is_rejected_before_download(self):
        get_file = Mock()
        with self.assertRaisesRegex(TelegramMediaError, '30 seconds'):
            prepare_video('test-only', {'file_id': 'clip', 'duration': 31}, get_file, include_audio=True)
        get_file.assert_not_called()

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'video decoder tools required')
    def test_video_with_trailing_mp4_index_supplies_frames_and_optional_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'circle.mp4'
            subprocess.run([
                'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=240x240:rate=12:duration=2',
                '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
                '-c:v', 'mpeg4', '-c:a', 'aac', '-threads', '1', str(path),
            ], timeout=10, check=True)
            raw = path.read_bytes()
        with patch('telegram_media._download', return_value=raw):
            frames, audio = prepare_video('test-only', {'file_id': 'clip'}, Mock(), include_audio=True)
            vision_frames, no_audio = prepare_video('test-only', {'file_id': 'clip'}, Mock(), include_audio=False)
        self.assertEqual([timestamp for timestamp, _ in frames], [.333, 1, 1.667])
        self.assertEqual(frames, vision_frames)
        self.assertEqual(len({image['data'] for _, image in frames}), 3)
        self.assertEqual(audio['mime_type'], 'audio/wav')
        self.assertIsNone(no_audio)
