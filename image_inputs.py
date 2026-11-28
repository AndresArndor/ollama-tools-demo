"""Bounded raster attachments and public image downloads for Ollama vision."""
import base64
import binascii
from collections import OrderedDict
import hashlib
import threading
import http.client
import io
import ipaddress
import math
import socket
import ssl
import time
import wave
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGES = 4
# Source-file limits are deliberately higher than the normalized image sent to
# Ollama.  Modern camera JPEGs can be large even though they are resized below.
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 64_000_000
MAX_EDGE = 1536
FORMATS = {'JPEG', 'PNG', 'WEBP'}


class ImageInputError(ValueError):
    pass


def normalize_image(data, name='image', source_url=None, *, max_edge=MAX_EDGE):
    if not isinstance(data, bytes) or not data:
        raise ImageInputError('The image is empty.')
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageInputError('Each image must be at most 32 MiB.')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in FORMATS:
                raise ImageInputError('Use a JPEG, PNG or WebP image. GIF, SVG and HEIC are not supported.')
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageInputError('Image exceeds the 64 megapixel limit.')
            if getattr(image, 'n_frames', 1) > 1:
                raise ImageInputError('Animated images are not supported. Attach a still frame.')
            image.load()
            image = ImageOps.exif_transpose(image)
            image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                background = Image.new('RGBA', rgba.size, 'white')
                background.alpha_composite(rgba)
                image = background.convert('RGB')
            else:
                image = image.convert('RGB')
            output = io.BytesIO()
            image.save(output, format='JPEG', quality=88)
            encoded = base64.b64encode(output.getvalue()).decode('ascii')
            thumbnail = image.copy()
            thumbnail.thumbnail((256, 256), Image.Resampling.LANCZOS)
            preview = io.BytesIO()
            thumbnail.save(preview, format='JPEG', quality=75)
            return {'data': encoded, 'name': str(name or 'image')[:160], 'mime_type': 'image/jpeg',
                    'width': image.width, 'height': image.height,
                    'size_bytes': len(output.getvalue()), 'source_url': source_url,
                    'thumbnail': 'data:image/jpeg;base64,' + base64.b64encode(preview.getvalue()).decode('ascii')}
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageInputError('The file is not a valid, complete JPEG, PNG or WebP image.') from exc


def decode_image(value):
    if not isinstance(value, str) or len(value) > math.ceil(MAX_IMAGE_BYTES / 3) * 4 + 128:
        raise ImageInputError('Image data is missing or exceeds 32 MiB.')
    if value.startswith('data:'):
        header, separator, value = value.partition(',')
        if not separator or not header.endswith(';base64'):
            raise ImageInputError('Expected base64 image data.')
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageInputError('Invalid base64 image data.') from exc


def public_image_target(url):
    """Resolve once; the actual connection is pinned to a validated public IP."""
    try:
        parts = urlsplit(url)
        if (parts.scheme not in ('http', 'https') or not parts.hostname or parts.username is not None
                or parts.password is not None or len(url) > 4096 or any(ord(c) < 32 for c in url)):
            raise ImageInputError('Use a public HTTP or HTTPS image URL without embedded credentials.')
        hostname = parts.hostname.encode('idna').decode('ascii')
        port = parts.port or (443 if parts.scheme == 'https' else 80)
        addresses = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
            raise ImageInputError('Image links must point to the public internet, not local or private addresses.')
        addresses.sort(key=lambda item: item[0] != socket.AF_INET)
        return parts, hostname, port, addresses[0][4][0]
    except ImageInputError:
        raise
    except (ValueError, OSError, UnicodeError) as exc:
        raise ImageInputError('The image URL is invalid or its hostname could not be resolved.') from exc


def _download_once(url):
    parts, hostname, port, address = public_image_target(url)
    connection = http.client.HTTPConnection(hostname, port, timeout=10)
    started = time.monotonic()
    try:
        sock = socket.create_connection((address, port), timeout=10)
        connection.sock = sock
        if parts.scheme == 'https':
            connection.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=hostname)
        target = urlunsplit(('', '', quote(parts.path or '/', safe="/%:@!$&'()*+,;=-._~"),
                               quote(parts.query, safe="%=&?/:@!$'()*+,;~-._"), ''))
        connection.request('GET', target, headers={'User-Agent': 'OllamaToolsDemo/3.0',
                                                  'Accept': 'image/jpeg,image/png,image/webp',
                                                  'Accept-Encoding': 'identity'})
        response = connection.getresponse()
        if response.status in (301, 302, 303, 307, 308):
            location = response.getheader('Location')
            if not location:
                raise ImageInputError('Image server returned an invalid redirect.')
            return None, urljoin(url, location)
        if response.status in (401, 403):
            raise ImageInputError(f'Image server denied access (HTTP {response.status}). Download the image and upload it instead.')
        if response.status != 200:
            raise ImageInputError(f'Image download failed: HTTP {response.status}.')
        kind = response.getheader('Content-Type', '').split(';')[0].lower()
        if kind not in ('image/jpeg', 'image/png', 'image/webp', 'application/octet-stream'):
            raise ImageInputError('The link did not return a JPEG, PNG or WebP image. Use the direct image URL.')
        length = response.getheader('Content-Length')
        if length and int(length) > MAX_IMAGE_BYTES:
            raise ImageInputError('Remote image exceeds the 32 MiB download limit.')
        data = bytearray()
        while True:
            remaining = 20 - (time.monotonic() - started)
            if remaining <= 0:
                raise ImageInputError('Image download timed out.')
            if connection.sock:
                connection.sock.settimeout(min(10, remaining))
            chunk = response.read1(min(65536, MAX_IMAGE_BYTES + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > MAX_IMAGE_BYTES:
                raise ImageInputError('Remote image exceeds the 32 MiB download limit.')
        if length and len(data) != int(length):
            raise ImageInputError('Image download was incomplete.')
        return bytes(data), None
    except ImageInputError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        raise ImageInputError('Image download timed out. Try another link or upload the file.') from exc
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise ImageInputError('Could not download the image. Check the link, HTTPS certificate, or upload the file instead.') from exc
    finally:
        connection.close()


def download_image(url):
    if not isinstance(url, str):
        raise ImageInputError('Image URL must be text.')
    url = url.strip()
    for _ in range(4):
        data, redirect = _download_once(url)
        if redirect is None:
            return normalize_image(data, urlsplit(url).path.rsplit('/', 1)[-1] or 'online image', url)
        url = redirect
    raise ImageInputError('Image link redirected too many times.')


def attachment_capability(encoded):
    """Ollama carries WAV and raster bytes in the same message field."""
    try:
        header = base64.b64decode(encoded[:16], validate=True)
    except (TypeError, ValueError):
        return 'vision'
    return 'audio' if header[:4] == b'RIFF' and header[8:12] == b'WAVE' else 'vision'


def prepare_audio(original, name):
    try:
        with wave.open(io.BytesIO(original)) as audio:
            rate, frames = audio.getframerate(), audio.getnframes()
            channels, width = audio.getnchannels(), audio.getsampwidth()
            if rate != 16000 or channels != 1 or width != 2:
                raise ImageInputError('Use a 16 kHz mono, 16-bit PCM WAV file.')
            if not 0 < frames <= rate * 30:
                raise ImageInputError('Audio clips must be between 0 and 30 seconds.')
            samples = audio.readframes(frames)
            if len(samples) != frames * width:
                raise ImageInputError('The WAV file is incomplete.')
    except (wave.Error, EOFError, OSError) as exc:
        raise ImageInputError('Use a valid PCM WAV file.') from exc
    output = io.BytesIO()
    with wave.open(output, 'wb') as normalized:
        normalized.setparams((channels, width, rate, 0, 'NONE', 'not compressed'))
        normalized.writeframes(samples)
    original = output.getvalue()
    return {'data': base64.b64encode(original).decode('ascii'),
            'name': str(name or 'Audio')[:160], 'mime_type': 'audio/wav',
            'duration_seconds': frames / rate, 'size_bytes': len(original)}


def attachment_prompt(items):
    if all(item.get('mime_type') == 'audio/wav' for item in items):
        return 'Transcribe the attached audio.'
    if any(item.get('mime_type') == 'audio/wav' for item in items):
        return 'Describe the attached images and transcribe the audio.'
    return 'Describe these images.'


def prepare_attachment(item):
    if not isinstance(item, dict):
        raise ImageInputError('Each attachment must be an image object.')
    if item.get('url'):
        if item.get('data'):
            raise ImageInputError('Supply image data or a URL, not both.')
        return download_image(item['url'])
    original = decode_image(item.get('data'))
    if original[:4] == b'RIFF' and original[8:12] == b'WAVE':
        return prepare_audio(original, item.get('name'))
    return normalize_image(original, item.get('name', 'image'), item.get('source_url')[:4096] if isinstance(item.get('source_url'), str) else None)


def prepare_attachments(items):
    if not isinstance(items, list) or len(items) > MAX_IMAGES:
        raise ImageInputError('Attach at most four media items per message.')
    return [prepare_attachment(item) for item in items]


def image_metadata(items):
    return [{key: value for key, value in item.items() if key != 'data'} for item in items]


_TOKEN_ESTIMATES = OrderedDict()
_TOKEN_ESTIMATES_LOCK = threading.Lock()


def image_token_reserve(encoded):
    """Cache the small estimate, without retaining the base64 attachment."""
    try:
        digest = hashlib.sha256(encoded.encode('ascii')).digest()
    except (AttributeError, UnicodeError):
        return 8192
    with _TOKEN_ESTIMATES_LOCK:
        if digest in _TOKEN_ESTIMATES:
            _TOKEN_ESTIMATES.move_to_end(digest)
            return _TOKEN_ESTIMATES[digest]
    estimate = _estimate_media_tokens(encoded)
    with _TOKEN_ESTIMATES_LOCK:
        _TOKEN_ESTIMATES[digest] = estimate
        _TOKEN_ESTIMATES.move_to_end(digest)
        if len(_TOKEN_ESTIMATES) > 32:
            _TOKEN_ESTIMATES.popitem(last=False)
    return estimate


def _estimate_media_tokens(encoded):
    try:
        media = io.BytesIO(base64.b64decode(encoded))
        if attachment_capability(encoded) == 'audio':
            with wave.open(media) as audio:
                return 256 + math.ceil(audio.getnframes() / audio.getframerate() * 64)
        with Image.open(media) as image:
            # Deliberately padded for image patches/crops; model-specific costs differ.
            return 512 + math.ceil(image.width / 28) * math.ceil(image.height / 28) * 2
    except Exception:
        return 8192


def message_context_size(messages):
    """Character budget for history without treating image bytes as prose."""
    import json
    return sum(len(json.dumps({k: v for k, v in message.items() if k != 'images'}, ensure_ascii=False))
               + sum(image_token_reserve(value) for value in message.get('images', []))
               for message in messages)


def saved_attachments(turn):
    """Validate persisted images for retry, retaining the exact original image bytes."""
    user = next((message for message in turn.get('messages', []) if message.get('role') == 'user'), {})
    encoded_images = user.get('images', [])
    if not isinstance(encoded_images, list) or len(encoded_images) > MAX_IMAGES:
        raise ImageInputError('Saved attachments are invalid.')
    metadata = turn.get('attachments') or []
    output = []
    for index, encoded in enumerate(encoded_images):
        original = decode_image(encoded)
        meta = metadata[index] if index < len(metadata) and isinstance(metadata[index], dict) else {}
        if attachment_capability(encoded) == 'audio':
            output.append(prepare_audio(original, meta.get('name')))
            continue
        item = normalize_image(original, meta.get('name', 'saved image'), meta.get('source_url'))
        # New chats contain canonical JPEGs. Preserve bytes on each retry, without recompression.
        with Image.open(io.BytesIO(original)) as image:
            if image.format == 'JPEG' and max(image.size) <= MAX_EDGE:
                item['data'] = base64.b64encode(original).decode('ascii')
                item['size_bytes'] = len(original)
        output.append(item)
    return output
