"""Bounded Telegram file downloads and normalization for Ollama."""
import io
import json
import math
import re
import struct
import subprocess
import time
import wave

import requests

from image_inputs import ImageInputError, normalize_image, prepare_audio

MAX_FILE_BYTES = 8 * 1024 * 1024
_AUDIO_RATE = 16000
_MAX_SAMPLES = 30 * _AUDIO_RATE
MAX_VIDEO_SECONDS = 30
MAX_AUDIO_SECONDS = 180
_VIDEO_INPUT = ['-protocol_whitelist', 'cache,pipe', '-format_whitelist',
                'mov,matroska,webm', '-read_ahead_limit', str(MAX_FILE_BYTES)]
_FILE_PATH = re.compile(r'(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*')


class TelegramMediaError(ValueError):
    def __init__(self, code, message, *, stage=None, error_type=None, http_status=None):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.error_type = error_type
        self.http_status = http_status


def message_media(message):
    photos = [photo for photo in (message.get('photo') or []) if isinstance(photo, dict)]
    document = message.get('document') or {}
    mime = document.get('mime_type') or ''
    if photos:
        media = max(photos, key=lambda photo: photo.get('width', 0) * photo.get('height', 0))
        kind = 'vision'
    elif message.get('video_note') or message.get('video') or mime.startswith('video/'):
        media = message.get('video_note') or message.get('video') or document
        kind = 'video'
    elif message.get('voice') or message.get('audio') or mime.startswith('audio/'):
        media = message.get('voice') or message.get('audio') or document
        kind = 'audio'
    elif mime.startswith('image/'):
        media, kind = document, 'vision'
    else:
        return None
    if not isinstance(media.get('file_id'), str) or not 0 < len(media['file_id']) <= 512:
        return None
    result = {'kind': kind, 'file_id': media['file_id'], 'file_size': media.get('file_size')}
    if kind == 'video':
        result['duration'] = media.get('duration')
    return result


def _check_size(size):
    if type(size) is int and size > MAX_FILE_BYTES:
        raise TelegramMediaError('media_too_large', 'Telegram attachments must be 8 MiB or smaller.')


def _download(token, media, get_file):
    _check_size(media.get('file_size'))
    try:
        remote = get_file(media['file_id'])
    except Exception as exc:
        raise TelegramMediaError('media_download_failed', 'I could not retrieve that attachment from Telegram.',
                                 stage='get_file', error_type=getattr(exc, 'code', None) or type(exc).__name__,
                                 http_status=getattr(exc, 'http_status', None)) from None
    if not isinstance(remote, dict):
        raise TelegramMediaError('media_download_failed', 'Telegram did not return an attachment.',
                                 stage='file_metadata', error_type='invalid_response')
    _check_size(remote.get('file_size'))
    path = remote.get('file_path')
    if not isinstance(path, str) or len(path) > 512 or not _FILE_PATH.fullmatch(path):
        raise TelegramMediaError('media_download_failed', 'Telegram did not return a supported attachment path.',
                                 stage='file_metadata', error_type='invalid_path')
    data = bytearray()
    deadline = time.monotonic() + 20
    stage = 'download_headers'
    status = None
    try:
        with requests.get(f'https://api.telegram.org/file/bot{token}/{path}', stream=True,
                          timeout=(4, 5), allow_redirects=False) as response:
            status = response.status_code
            if status != 200:
                raise TelegramMediaError('media_download_failed', 'I could not download that attachment from Telegram.',
                                         stage=stage, error_type='http_error', http_status=status)
            length = response.headers.get('Content-Length')
            if length and length.isascii() and length.isdecimal() and len(length) <= 18:
                _check_size(int(length))
            stage = 'download_body'
            for chunk in response.iter_content(64 * 1024):
                if time.monotonic() > deadline:
                    raise TelegramMediaError('media_download_timeout', 'Downloading that Telegram attachment took too long.',
                                             stage=stage, error_type='deadline', http_status=status)
                _check_size(len(data) + len(chunk))
                data.extend(chunk)
    except requests.RequestException as exc:
        raise TelegramMediaError('media_download_failed', 'I could not download that attachment from Telegram.',
                                 stage=stage, error_type=type(exc).__name__, http_status=status) from None
    return bytes(data)


def _decode_audio(data, max_seconds):
    try:
        # Decode a little beyond the allowed length so overlong clips are rejected
        # instead of silently truncated. Pipe is the only permitted input protocol.
        result = subprocess.run([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-protocol_whitelist', 'pipe',
            '-format_whitelist', 'ogg,mp3,wav,mov,flac,matroska,webm,aac',
            '-threads', '1', '-i', 'pipe:0', '-map', '0:a:0', '-t', str(max_seconds + 0.01),
            '-ac', '1', '-ar', str(_AUDIO_RATE), '-f', 's16le', 'pipe:1',
        ], input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=12, check=True)
    except FileNotFoundError:
        raise TelegramMediaError('media_decoder_unavailable', 'Audio decoding is unavailable on the server.') from None
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        raise TelegramMediaError('media_invalid_audio', 'I could not decode that audio. Try a Telegram voice note or an audio file.') from None
    return result.stdout


def _pcm_attachment(samples):
    if len(samples) > _MAX_SAMPLES * 2:
        raise TelegramMediaError('media_audio_too_long', 'Send an audio clip of 30 seconds or less.')
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setparams((1, 2, _AUDIO_RATE, 0, 'NONE', 'not compressed'))
        wav.writeframes(samples)
    return prepare_audio(output.getvalue(), 'Telegram audio')


def _video_command(command, data, timeout):
    try:
        return subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=timeout, check=True).stdout
    except FileNotFoundError:
        raise TelegramMediaError('media_decoder_unavailable', 'Video decoding is unavailable on the server.') from None
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        raise TelegramMediaError('media_invalid_video', 'I could not decode that Telegram video.') from None


def prepare_video(token, media, get_file, *, include_audio):
    if type(media.get('duration')) is int and media['duration'] > MAX_VIDEO_SECONDS:
        raise TelegramMediaError('media_video_too_long', 'Send a video of 30 seconds or less.')
    data = _download(token, media, get_file)
    # cache:pipe keeps MP4s with a trailing index seekable without giving the
    # decoder protocols for fetching URLs or opening local input files.
    source = 'cache:pipe:0'
    probe = _video_command([
        'ffprobe', '-v', 'error', '-max_alloc', '67108864', *_VIDEO_INPUT,
        '-show_entries', 'format=duration:stream=index,codec_type,width,height:stream_disposition=attached_pic',
        '-of', 'json', source,
    ], data, 8)
    try:
        info = json.loads(probe)
        duration = float(info['format']['duration'])
        video = next(stream for stream in info['streams'] if stream.get('codec_type') == 'video'
                     and not stream.get('disposition', {}).get('attached_pic'))
        width, height = video['width'], video['height']
        if not math.isfinite(duration) or duration <= 0 or not (0 < width * height <= 8_300_000):
            raise ValueError()
    except (ValueError, TypeError, KeyError, StopIteration):
        raise TelegramMediaError('media_invalid_video',
                                 'Use a decodable video with a known duration and up to 4K resolution.') from None
    if duration > MAX_VIDEO_SECONDS:
        raise TelegramMediaError('media_video_too_long', 'Send a video of 30 seconds or less.')

    common = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
              '-max_alloc', '67108864', *_VIDEO_INPUT, '-threads', '1', '-filter_threads', '1']
    times = dict.fromkeys(round(duration * fraction, 3) for fraction in (1 / 6, 1 / 2, 5 / 6))
    times.pop(0, None)
    frames = []
    scale = 'scale=320:320:force_original_aspect_ratio=decrease'
    output = ['-c:v', 'mjpeg', '-threads', '1', '-f', 'image2pipe', 'pipe:1']
    stream = ['-map', f"0:{video['index']}"]
    try:
        if times:
            selector = '+'.join(f'eq(selected_n,{index})*gte(t,{timestamp})'
                                for index, timestamp in enumerate(times))
            try:
                encoded = _video_command([
                    *common, '-i', source, *stream, '-frames:v', str(len(times)), '-vsync', 'vfr',
                    '-vf', f"select='{selector}',{scale}", *output,
                ], data, 8)
            except TelegramMediaError as exc:
                if exc.code == 'media_decoder_unavailable':
                    raise
            else:
                # FFmpeg generated these JPEGs without metadata. Entropy bytes
                # are escaped, so each EOI marker terminates one emitted frame.
                jpegs = [image + b'\xff\xd9' for image in encoded.split(b'\xff\xd9')[:-1]]
                if len(jpegs) == len(times):
                    frames = [(timestamp, normalize_image(jpeg, 'Telegram video frame', max_edge=320))
                              for timestamp, jpeg in zip(times, jpegs)]
        if not frames:
            # This also covers short, low-frame-rate, or unusual timestamp clips.
            for timestamp in (*times, 0):
                if timestamp == 0 and frames:
                    break
                jpeg = _video_command([
                    *common, '-ss', str(timestamp), '-i', source, *stream, '-frames:v', '1',
                    '-vf', scale, *output,
                ], data, 8)
                if jpeg:
                    frames.append((timestamp, normalize_image(jpeg, 'Telegram video frame', max_edge=320)))
        if not frames:
            raise ImageInputError('No video frames were available.')
        soundtrack = None
        if include_audio and any(stream.get('codec_type') == 'audio' for stream in info['streams']):
            pcm = _video_command([
                *common, '-i', source, '-map', '0:a:0', '-t', '30', '-ac', '1',
                '-ar', str(_AUDIO_RATE), '-f', 's16le', 'pipe:1',
            ], data, 12)
            if pcm:
                soundtrack = _pcm_attachment(pcm)
    except ImageInputError as exc:
        raise TelegramMediaError('media_invalid_video', str(exc)) from None
    return frames, soundtrack


def prepare_media(token, media, get_file):
    data = _download(token, media, get_file)
    try:
        return _pcm_attachment(_decode_audio(data, 30)) if media['kind'] == 'audio' else normalize_image(data, 'Telegram photo', max_edge=1024)
    except ImageInputError as exc:
        raise TelegramMediaError('media_invalid', str(exc)) from None

def prepare_audio_segments(token, media, get_file):
    """Return (end time, attachment) pairs and the decoded duration in seconds."""
    samples = _decode_audio(_download(token, media, get_file), MAX_AUDIO_SECONDS)
    total = len(samples) // 2
    if total > MAX_AUDIO_SECONDS * _AUDIO_RATE:
        raise TelegramMediaError('media_audio_too_long', 'Send an audio clip of 3 minutes or less.')
    segments = []
    start = 0
    try:
        while start < total:
            end = min(start + _MAX_SAMPLES, total)
            if end < total:
                # Look for a quiet 50 ms interval near the cut without adding a chunk.
                remaining_chunks = math.ceil((total - start) / _MAX_SAMPLES) - 1
                earliest = max(end - _AUDIO_RATE, total - remaining_chunks * _MAX_SAMPLES)
                window = _AUDIO_RATE // 20
                for cut in range(end, earliest - 1, -window):
                    block = samples[(cut - window) * 2:cut * 2]
                    if all(abs(value) <= 256 for (value,) in struct.iter_unpack('<h', block)):
                        end = cut
                        break
            segments.append((end / _AUDIO_RATE, _pcm_attachment(samples[start * 2:end * 2])))
            start = end
        if not segments:
            raise ImageInputError('The audio clip is empty.')
    except ImageInputError as exc:
        raise TelegramMediaError('media_invalid', str(exc)) from None
    return segments, total / _AUDIO_RATE
