"""Local IP camera capture, motion sampling and bounded analysis jobs."""
import base64
import io
import ipaddress
import json
import math
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future
from statistics import median
from urllib.parse import quote, urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import requests
from PIL import Image, ImageStat
from requests.auth import HTTPDigestAuth

from image_inputs import normalize_image


class CameraBusy(RuntimeError):
    pass


class CameraOperationError(RuntimeError):
    def __init__(self, message, debug_info=None):
        super().__init__(message)
        self.debug_info = debug_info or {}


class CameraAnalysisError(CameraOperationError):
    pass


DEFAULT_CAMERA = dict(name='', type='onvif', host='', port=8000, username='admin', password='',
                      stream_path='/live/channel0', model='', prompt='', enabled=False,
                      trigger='motion', interval=15, cooldown=120, destinations=[], zones=[],
                      motion_sensitivity=6, motion_ignore_timestamp=True)


DEFAULT_OUTPUT_TOKENS = 256
RULE_DEFAULTS = dict(name='Analysis', prompt='', trigger='motion', interval=15, cooldown=120,
                     enabled=True, output_tokens=DEFAULT_OUTPUT_TOKENS, notification_mode='prompt',
                     condition_join='all', conditions=[], record_video=False, video_duration=15, record_audio=False)
MAX_CAMERA_RULES = 16
MAX_NOTIFICATION_CONDITIONS = 8
MAX_PENDING_ANALYSES = 64
MOTION_VIDEO_DURATIONS = (5, 15, 60)
MAX_VIDEO_BYTES = 8 * 1024 * 1024
MAX_ACTIVE_RECORDINGS = 4
MOTION_CONFIRMATION_SAMPLES = 2
MOTION_SAMPLE_HISTORY = 12


def _ffmpeg_stderr(error):
    value = getattr(error, 'stderr', None)
    if isinstance(value, bytes):
        value = value.decode('utf-8', errors='replace')
    if not isinstance(value, str):
        return ''
    value = re.sub(r'(?i)rtsp://[^\s]+', '[RTSP URL redacted]', value)
    value = re.sub(r'(?i)(password|token)([=:]\s*)[^\s,&]+', r'\1\2[REDACTED]', value)
    return value.strip()[-800:]


def _ffmpeg_debug(stage, error, timeout=None):
    details = {'stage': stage, 'error_type': type(error).__name__}
    code = getattr(error, 'returncode', None)
    if isinstance(code, int):
        details['exit_code'] = code
    number = getattr(error, 'errno', None)
    if isinstance(number, int):
        details['errno'] = number
    if timeout is not None:
        details['timeout_seconds'] = timeout
    stderr = _ffmpeg_stderr(error)
    if stderr:
        details['stderr_preview'] = stderr
    return details


def camera_rules(camera):
    """Expose existing single-prompt configurations as a stable first rule."""
    if 'rules' in camera:
        return [{**RULE_DEFAULTS, **rule} for rule in camera['rules']]
    return [{'id': 'default', **RULE_DEFAULTS,
             **{key: camera[key] for key in ('prompt', 'trigger', 'interval', 'cooldown') if key in camera}}]


def validate_rules(body, previous, settings):
    if 'rules' in body:
        rules = body['rules']
    elif 'rules' in previous:
        rules = [dict(rule) for rule in previous['rules']]
        if rules:
            rules[0].update({key: settings[key] for key in ('prompt', 'trigger', 'interval', 'cooldown') if key in body})
    else:
        rules = camera_rules(settings)
    if not isinstance(rules, list) or not 1 <= len(rules) <= MAX_CAMERA_RULES:
        raise ValueError(f'Add between 1 and {MAX_CAMERA_RULES} camera analysis rules.')
    result, identifiers = [], set()
    existing = {rule['id']: rule for rule in camera_rules(previous)} if previous else {}
    for source in rules:
        if not isinstance(source, dict):
            raise ValueError('Invalid camera analysis rule.')
        identifier = source.get('id') or uuid.uuid4().hex
        if not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', identifier) or identifier in identifiers:
            raise ValueError('Invalid or duplicate analysis rule ID.')
        identifiers.add(identifier)
        rule = {key: source.get(key, default) for key, default in RULE_DEFAULTS.items()}
        for key in ('notification_mode', 'condition_join', 'conditions', 'record_video', 'video_duration', 'record_audio'):
            if key not in source and identifier in existing:
                rule[key] = existing[identifier][key]
        if not isinstance(rule['name'], str) or not 1 <= len(rule['name'].strip()) <= 100:
            raise ValueError('Enter an analysis rule name of up to 100 characters.')
        rule['name'] = rule['name'].strip()
        if not isinstance(rule['prompt'], str) or len(rule['prompt']) > 8000:
            raise ValueError('Invalid analysis prompt.')
        if rule['trigger'] not in ('manual', 'motion', 'periodic') or type(rule['enabled']) is not bool:
            raise ValueError('Choose a valid analysis trigger and enabled state.')
        if type(rule['record_video']) is not bool:
            raise ValueError('Choose a valid motion video recording setting.')
        if type(rule['record_audio']) is not bool:
            raise ValueError('Choose a valid audio recording setting.')
        if type(rule['video_duration']) is not int or rule['video_duration'] not in MOTION_VIDEO_DURATIONS:
            raise ValueError('Choose a video duration of 5, 15 or 60 seconds.')
        if rule['trigger'] != 'motion':
            rule['record_video'] = False
        if not rule['record_video']:
            rule['record_audio'] = False
        for key, lo, hi in (('interval', 5, 3600), ('cooldown', 5, 86400)):
            if type(rule[key]) is not int or not lo <= rule[key] <= hi:
                raise ValueError(f'{key} must be between {lo} and {hi}.')
        if type(rule['output_tokens']) is not int or not 128 <= rule['output_tokens'] <= 2048 or rule['output_tokens'] % 64:
            raise ValueError('Output tokens must be between 128 and 2048 in steps of 64.')
        if rule['notification_mode'] not in ('prompt', 'conditions', 'always'):
            raise ValueError('Choose a notification mode.')
        if rule['condition_join'] not in ('all', 'any'):
            raise ValueError('Choose how to combine notification conditions.')
        conditions = rule['conditions']
        if not isinstance(conditions, list) or len(conditions) > MAX_NOTIFICATION_CONDITIONS:
            raise ValueError('Use up to eight notification conditions.')
        normalized = []
        for condition in conditions:
            if (not isinstance(condition, dict) or condition.get('operator') not in ('present', 'absent', 'changed')
                    or not isinstance(condition.get('prompt'), str) or len(condition['prompt']) > 500):
                raise ValueError('Invalid notification condition.')
            if condition['prompt'].strip():
                normalized.append({'operator': condition['operator'], 'prompt': condition['prompt'].strip()})
            elif rule['notification_mode'] == 'conditions':
                raise ValueError('Enter text for every notification condition.')
        if rule['notification_mode'] == 'conditions' and not normalized:
            raise ValueError('Add at least one notification condition.')
        rule['conditions'] = normalized
        if settings['enabled'] and rule['enabled'] and (not settings['model'] or not rule['prompt'].strip()):
            raise ValueError('Choose a vision model and enter a prompt for every enabled analysis rule.')
        result.append({'id': identifier, **rule})
    return result


def analysis_settings(camera, rule):
    # Camera identity, connection, model, recipients and zones are shared. A
    # change to a different rule must not invalidate an analysis already queued.
    settings = {key: value for key, value in camera.items() if key != 'rules'}
    settings.update({key: rule[key] for key in ('prompt', 'trigger', 'interval', 'cooldown')})
    settings.update({key: rule.get(key, RULE_DEFAULTS[key]) for key in
                     ('output_tokens', 'notification_mode', 'condition_join', 'conditions', 'record_video', 'video_duration', 'record_audio')})
    settings.update(rule_id=rule['id'], rule_name=rule['name'], rule_enabled=rule['enabled'])
    return settings


def validate_camera(body, previous, channels):
    if not isinstance(body, dict):
        raise ValueError('Supply camera settings.')
    result = {key: body.get(key, previous.get(key, value)) for key, value in DEFAULT_CAMERA.items()}
    if not result['password'] and previous:
        result['password'] = previous.get('password', '')
    for key, maximum in (('name', 100), ('host', 64), ('username', 100), ('password', 256),
                         ('stream_path', 512), ('model', 200), ('prompt', 8000)):
        if not isinstance(result[key], str) or len(result[key]) > maximum:
            raise ValueError(f'Invalid {key}.')
    if not result['name'].strip():
        raise ValueError('Enter a camera name.')
    try:
        address = ipaddress.IPv4Address(result['host'])
    except ValueError:
        raise ValueError('Enter the camera\'s local IPv4 address.') from None
    if not any(address in ipaddress.IPv4Network(network) for network in
               ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')):
        raise ValueError('Use a private LAN camera address.')
    result['host'] = str(address)
    if result['type'] not in ('onvif', 'rtsp') or result['trigger'] not in ('manual', 'motion', 'periodic'):
        raise ValueError('Choose a connection and trigger type.')
    if type(result['enabled']) is not bool:
        raise ValueError('Invalid monitoring state.')
    if type(result['motion_sensitivity']) is not int or not 1 <= result['motion_sensitivity'] <= 10:
        raise ValueError('Motion sensitivity must be from 1 to 10.')
    if type(result['motion_ignore_timestamp']) is not bool:
        raise ValueError('Choose whether to ignore the timestamp overlay.')
    for key, lo, hi in (('port', 1, 65535), ('interval', 5, 3600), ('cooldown', 5, 86400)):
        if type(result[key]) is not int or not lo <= result[key] <= hi:
            raise ValueError(f'{key} must be between {lo} and {hi}.')
    if not result['stream_path'].startswith('/') or any(c.isspace() for c in result['stream_path']):
        raise ValueError('Enter an RTSP path beginning with /.')
    result['rules'] = validate_rules(body, previous, result)
    # Preserve the original single-rule fields for older clients.
    result.update({key: result['rules'][0][key] for key in ('prompt', 'trigger', 'interval', 'cooldown')})
    result['destinations'] = channels.validate(result['destinations'])
    zones = result['zones']
    if not isinstance(zones, list) or len(zones) > 8:
        raise ValueError('Use up to eight named motion zones.')
    for zone in zones:
        if (not isinstance(zone, dict) or not isinstance(zone.get('name'), str) or not zone['name'].strip()
                or len(zone['name']) > 80 or not isinstance(zone.get('rect'), list) or len(zone['rect']) != 4
                or any(type(n) not in (int, float) or not 0 <= n <= 100 for n in zone['rect'])):
            raise ValueError('Zones need a name and four percentage coordinates.')
        x1, y1, x2, y2 = zone['rect']
        if x1 >= x2 or y1 >= y2:
            raise ValueError('Zone right and bottom must exceed left and top.')
    return result


def public_camera(camera):
    return {**{key: value for key, value in camera.items() if key != 'password'},
            'password_saved': bool(camera.get('password')), 'rules': camera_rules(camera)}


def onvif_stream(camera):
    base = f"http://{camera['host']}:{camera['port']}"
    session = requests.Session()
    session.trust_env = False
    session.auth = HTTPDigestAuth(camera['username'], camera['password'])

    def soap(stage, path, body):
        envelope = ('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
                    'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
                    'xmlns:tt="http://www.onvif.org/ver10/schema"><s:Body>' + body + '</s:Body></s:Envelope>')
        try:
            response_context = session.post(base + path, data=envelope,
                headers={'Content-Type': 'application/soap+xml; charset=utf-8'},
                timeout=(3, 5), allow_redirects=False, stream=True)
        except requests.Timeout as exc:
            raise CameraOperationError('Could not retrieve the camera stream through ONVIF.',
                {'stage': stage, 'error_type': type(exc).__name__, 'timeout_seconds': 5}) from None
        except requests.RequestException as exc:
            raise CameraOperationError('Could not retrieve the camera stream through ONVIF.',
                {'stage': stage, 'error_type': type(exc).__name__}) from None
        with response_context as response:
            if response.status_code == 401:
                raise CameraOperationError('Camera rejected the ONVIF credentials.',
                                           {'stage': stage, 'http_status': response.status_code})
            if response.status_code != 200:
                raise CameraOperationError('Camera ONVIF request failed.',
                                           {'stage': stage, 'http_status': response.status_code})
            data = response.raw.read(1024 * 1024 + 1, decode_content=True)
            if len(data) > 1024 * 1024:
                raise CameraOperationError('Camera response is too large.',
                    {'stage': stage, 'response_bytes': len(data), 'limit_bytes': 1048576})
            try:
                return ET.fromstring(data)
            except ET.ParseError as exc:
                raise CameraOperationError('The camera returned invalid ONVIF XML.',
                    {'stage': stage, 'error_type': type(exc).__name__, 'response_bytes': len(data)}) from None

    try:
        capabilities = soap('onvif_capabilities', '/onvif/device_service', '<GetCapabilities xmlns="http://www.onvif.org/ver10/device/wsdl"><Category>Media</Category></GetCapabilities>')
        media = capabilities.findtext('.//{*}Media/{*}XAddr')
        endpoint = urlsplit(media or base + '/onvif/media_service')
        same_host = endpoint.hostname == camera['host']
        same_port = (endpoint.port or 80) == camera['port']
        if endpoint.scheme != 'http' or not same_host or not same_port:
            raise CameraOperationError('ONVIF media endpoint does not match the camera.',
                {'stage': 'onvif_endpoint_validation', 'http_scheme': endpoint.scheme == 'http',
                 'host_matches_camera': same_host, 'port_matches_camera': same_port})
        path = endpoint.path
        profiles = soap('onvif_profiles', path, '<trt:GetProfiles/>')
        profile = profiles.find('.//{*}Profiles')
        if profile is None or not re.fullmatch(r'[\w.:-]{1,128}', profile.get('token', '')):
            raise CameraOperationError('Camera did not provide a usable media profile.',
                {'stage': 'onvif_profiles', 'profile_found': profile is not None,
                 'profile_token_valid': bool(profile is not None and re.fullmatch(r'[\w.:-]{1,128}', profile.get('token', '')))})
        token = profile.get('token')
        response = soap('onvif_stream_uri', path, '<trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream>'
                        '<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup>'
                        f'<trt:ProfileToken>{token}</trt:ProfileToken></trt:GetStreamUri>')
        return checked_stream(camera, response.findtext('.//{*}Uri') or '')
    except (requests.RequestException, ET.ParseError, ValueError) as exc:
        raise CameraOperationError('Could not retrieve the camera stream through ONVIF.',
            {'stage': 'onvif_validation', 'error_type': type(exc).__name__}) from None
    finally:
        session.close()


def checked_stream(camera, url):
    parts = urlsplit(url)
    same_host = parts.hostname == camera['host']
    if parts.scheme != 'rtsp' or not same_host:
        raise CameraOperationError('Camera returned an invalid RTSP address.',
            {'stage': 'rtsp_uri_validation', 'rtsp_scheme': parts.scheme == 'rtsp',
             'host_matches_camera': same_host})
    if not parts.path or parts.fragment:
        raise CameraOperationError('Camera returned an invalid RTSP path.',
            {'stage': 'rtsp_uri_validation', 'path_present': bool(parts.path),
             'fragment_present': bool(parts.fragment)})
    # Some Tuya cameras use an opaque credential-derived path and require no userinfo.
    host = f"{camera['host']}:{parts.port or 554}"
    if camera['username']:
        host = f"{quote(camera['username'], safe='')}:{quote(camera['password'], safe='')}@{host}"
    return urlunsplit(('rtsp', host, parts.path, parts.query, ''))


def camera_stream(camera):
    return (onvif_stream(camera) if camera['type'] == 'onvif' else checked_stream(camera,
            f"rtsp://{camera['host']}:{camera['port']}{camera['stream_path']}"))


def capture(camera):
    url = camera_stream(camera)
    try:
        result = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                                 '-rtsp_transport', 'tcp', '-i', url, '-an', '-frames:v', '1',
                                 '-vf', 'scale=1536:1536:force_original_aspect_ratio=decrease',
                                 '-f', 'image2pipe', '-vcodec', 'mjpeg', '-q:v', '3', 'pipe:1'],
                                capture_output=True, timeout=20, check=True)
        attachment = normalize_image(result.stdout, 'camera.jpg')
        return base64.b64decode(attachment['data'])
    except subprocess.TimeoutExpired as exc:
        raise CameraOperationError('Could not capture a frame from the camera stream.',
                                   _ffmpeg_debug('ffmpeg_snapshot', exc, 20)) from None
    except subprocess.CalledProcessError as exc:
        raise CameraOperationError('Could not capture a frame from the camera stream.',
                                   _ffmpeg_debug('ffmpeg_snapshot', exc)) from None
    except OSError as exc:
        raise CameraOperationError('Could not capture a frame from the camera stream.',
                                   _ffmpeg_debug('ffmpeg_snapshot', exc)) from None
    except (subprocess.SubprocessError, ValueError) as exc:
        raise CameraOperationError('Could not capture a frame from the camera stream.',
            {'stage': 'image_decode', 'error_type': type(exc).__name__}) from None


def record_motion_video(camera):
    """Record a browser-compatible clip in memory, without a named file on disk."""
    url = camera_stream(camera)
    duration = camera.get('video_duration', RULE_DEFAULTS['video_duration'])
    # Allow a full minute at the configured two-megabit peak bitrate, including
    # encoding/container overhead. Keep the existing limit for shorter clips.
    max_bytes = max(MAX_VIDEO_BYTES, duration * 300_000 + 2 * 1024 * 1024)
    audio_options = (['-map', '0:a:0?', '-c:a', 'aac', '-b:a', '96k', '-af', 'asetpts=PTS-STARTPTS']
                     if camera.get('record_audio', False) else ['-an'])
    try:
        # A seekable anonymous RAM file lets FFmpeg finalize a regular MP4 with
        # its index at the beginning, which supports browser and Telegram playback.
        with os.fdopen(os.memfd_create('camera-motion', os.MFD_CLOEXEC), 'w+b') as output:
            fd = output.fileno()
            subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                            '-rtsp_transport', 'tcp', '-timeout', '8000000', '-i', url,
                            '-map', '0:v:0', *audio_options, '-t', str(duration),
                            '-vf', "setpts=PTS-STARTPTS,scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=15",
                            '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '2',
                            '-pix_fmt', 'yuv420p', '-crf', '25', '-maxrate', '2000k',
                            '-bufsize', '2000k', '-movflags', '+faststart',
                            '-fs', str(max_bytes), '-f', 'mp4', '-y', f'/proc/self/fd/{fd}'],
                            pass_fds=(fd,), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           timeout=duration + 25, check=True)
            output.seek(0)
            video = output.read(max_bytes + 1)
            if len(video) < 1024 or len(video) > max_bytes:
                raise ValueError('Invalid recorded clip size')
            return video
    except subprocess.TimeoutExpired as exc:
        raise CameraOperationError('Could not record the camera video.',
                                   _ffmpeg_debug('ffmpeg_video', exc, duration + 25)) from None
    except subprocess.CalledProcessError as exc:
        raise CameraOperationError('Could not record the camera video.',
                                   _ffmpeg_debug('ffmpeg_video', exc)) from None
    except OSError as exc:
        raise CameraOperationError('Could not record the camera video.',
                                   _ffmpeg_debug('ffmpeg_video', exc)) from None
    except (subprocess.SubprocessError, ValueError, AttributeError) as exc:
        raise CameraOperationError('Could not record the camera video.',
            {'stage': 'video_validation', 'error_type': type(exc).__name__}) from None


def motion_image(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        return image.convert('L').resize((160, 90))


def motion_details(before, after, zones, sensitivity=6, ignore_timestamp=True):
    difference, broad_lighting, exposure = _lighting_compensated_difference(before, after)
    # This camera burns a changing date/time stamp into the upper-left corner.
    # It is not scene motion and otherwise creates a persistent local trigger.
    if ignore_timestamp:
        overlay_right, overlay_bottom = min(44, before.width), min(11, before.height)
        for y in range(overlay_bottom):
            for x in range(overlay_right):
                difference.putpixel((x, y), 0)
    zones = zones or [{'name': 'Full frame', 'rect': [0, 0, 100, 100]}]
    local_threshold = 4.5 - .4 * (sensitivity - 1)
    moved = []
    zone_details = []
    for zone in zones:
        x1, y1, x2, y2 = zone['rect']
        crop = difference.crop((int(x1 * 1.6), int(y1 * .9), max(int(x1 * 1.6) + 1, int(x2 * 1.6)),
                                max(int(y1 * .9) + 1, int(y2 * .9))))
        # Retain the strong whole-zone signal, and also look for a small moving
        # object anywhere in the zone. Overlapping windows keep this sensitive
        # to distant people without lowering the whole-frame threshold to noise.
        mean_change = ImageStat.Stat(crop).mean[0]
        local_motion = _local_motion_detected(crop, local_threshold)
        coherent_regions = _coherent_motion_regions(crop, local_threshold,
            offset=(int(x1 * 1.6), int(y1 * .9)))
        zone_details.append({'name': zone['name'], 'mean_change': round(mean_change, 2),
                             'local_motion': local_motion, 'coherent_regions': coherent_regions})
        if mean_change >= 4 or local_motion:
            moved.append(zone['name'])
    pixels = difference.get_flattened_data()
    diagnostics = {
        'sensitivity': sensitivity,
        'local_threshold': round(local_threshold, 2),
        'mean_change': round(ImageStat.Stat(difference).mean[0], 2),
        'changed_pixels_percent': round(100 * sum(value >= local_threshold for value in pixels) / len(pixels), 1),
        'broad_lighting_compensated': broad_lighting,
        'exposure_normalization': ({'gain': round(exposure['gain'], 3), 'offset': round(exposure['offset'], 2)}
                                   if broad_lighting else None),
        'zones': zone_details,
    }
    return moved, diagnostics, difference


def _motion_regions(diagnostics):
    return [{'zone': zone['name'], **region} for zone in diagnostics.get('zones', [])
            for region in zone.get('coherent_regions', [])]


def _motion_regions_track(previous, current):
    return any(first['zone'] == second['zone'] and _regions_track([first], [second])
               for first in previous for second in current)


def motion_zones(before, after, zones, sensitivity=6, ignore_timestamp=True):
    return motion_details(before, after, zones, sensitivity, ignore_timestamp)[0]


def motion_map_png_base64(difference):
    """Encode a tiny red heatmap of frame-to-frame pixel differences."""
    image = Image.new('RGB', difference.size)
    image.putdata([(min(255, value * 32), min(255, max(0, value - 4) * 18), 0)
                   for value in difference.get_flattened_data()])
    output = io.BytesIO()
    image.save(output, format='PNG', optimize=True)
    return base64.b64encode(output.getvalue()).decode('ascii')


def motion_sample_jpeg_base64(jpeg):
    """Keep a compact color frame for the short diagnostic sample sequence."""
    with Image.open(io.BytesIO(jpeg)) as source:
        image = source.convert('RGB')
        image.thumbnail((320, 180))
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=62, optimize=True)
    return base64.b64encode(output.getvalue()).decode('ascii')


def _lighting_compensated_difference(before, after):
    """Remove smooth frame-wide illumination changes without erasing local motion."""
    width, height = before.size
    before_pixels, after_pixels = before.get_flattened_data(), after.get_flattened_data()
    tile_width, tile_height = 40, 30
    offsets = []
    for top in range(0, height, tile_height):
        for left in range(0, width, tile_width):
            deltas = []
            for y in range(top, min(top + tile_height, height)):
                start = y * width + left
                end = y * width + min(left + tile_width, width)
                deltas.extend(after_pixels[index] - before_pixels[index] for index in range(start, end))
            offsets.append(median(deltas) if deltas else 0)
    positive = [value for value in offsets if value >= 1.5]
    negative = [value for value in offsets if value <= -1.5]
    broad_lighting = max(len(positive), len(negative)) >= math.ceil(len(offsets) * .58)
    residual = Image.new('L', before.size)
    exposure = {'gain': 1.0, 'offset': 0.0}
    if broad_lighting:
        # Match robust frame luminance percentiles first. Camera auto-exposure
        # can shift most pixels at once; a global affine correction removes that
        # shift while preserving small moving objects, which barely affect the
        # frame-wide percentiles.
        def percentile(histogram, fraction):
            target = sum(histogram) * fraction
            total = 0
            for value, count in enumerate(histogram):
                total += count
                if total >= target:
                    return value
            return 255

        before_histogram, after_histogram = before.histogram(), after.histogram()
        before_low, before_mid, before_high = (percentile(before_histogram, p) for p in (.1, .5, .9))
        after_low, after_mid, after_high = (percentile(after_histogram, p) for p in (.1, .5, .9))
        after_span = max(1, after_high - after_low)
        before_span = max(1, before_high - before_low)
        gain = max(.5, min(2, before_span / after_span))
        offset = before_mid - gain * after_mid
        exposure = {'gain': gain, 'offset': offset}
        corrected = [max(0, min(255, round(value * gain + offset))) for value in after_pixels]
        output = [abs(corrected[index] - before_pixels[index]) for index in range(width * height)]
    else:
        output = [abs(after_pixels[index] - before_pixels[index]) for index in range(width * height)]
    residual.putdata(output)
    return residual, broad_lighting, exposure


def _local_motion_detected(crop, threshold):
    window, stride = 8, 4
    width, height = crop.size
    if width < window or height < window:
        return ImageStat.Stat(crop).mean[0] >= threshold
    hits = []
    for top in range(0, height - window + 1, stride):
        for left in range(0, width - window + 1, stride):
            if ImageStat.Stat(crop.crop((left, top, left + window, top + window))).mean[0] >= threshold:
                hits.append((left, top))
    return any(abs(x1 - x2) <= window and abs(y1 - y2) <= window
               for index, (x1, y1) in enumerate(hits) for x2, y2 in hits[index + 1:])


def _coherent_motion_regions(crop, threshold, *, offset=(0, 0), min_pixels=8, max_pixels=1000):
    """Return compact, high-contrast changed blobs; ignore isolated codec specks and broad light fields."""
    cutoff = max(3, math.ceil(threshold * 1.6))
    pixels = crop.get_flattened_data()
    width, height = crop.size
    active = {index for index, value in enumerate(pixels) if value >= cutoff}
    regions = []
    while active:
        seed = active.pop()
        stack = [seed]
        component = [seed]
        while stack:
            index = stack.pop()
            x, y = index % width, index // width
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not dx and not dy:
                        continue
                    nx, ny = x + dx, y + dy
                    candidate = ny * width + nx
                    if 0 <= nx < width and 0 <= ny < height and candidate in active:
                        active.remove(candidate)
                        stack.append(candidate)
                        component.append(candidate)
        area = len(component)
        if min_pixels <= area <= max_pixels:
            xs = [index % width for index in component]
            ys = [index // width for index in component]
            regions.append({'x': min(xs) + offset[0], 'y': min(ys) + offset[1],
                            'right': max(xs) + offset[0], 'bottom': max(ys) + offset[1],
                            'pixels': area})
    return sorted(regions, key=lambda region: region['pixels'], reverse=True)[:8]


def _regions_track(previous, current, max_shift=24):
    for first in previous:
        x1 = (first['x'] + first['right']) / 2
        y1 = (first['y'] + first['bottom']) / 2
        for second in current:
            x2 = (second['x'] + second['right']) / 2
            y2 = (second['y'] + second['bottom']) / 2
            if math.hypot(x1 - x2, y1 - y2) <= max_shift:
                return True
    return False


class CameraMonitor:
    def __init__(self, registry, channels, analyze, logger):
        self.registry, self.channels, self.analyze, self.logger = registry, channels, analyze, logger
        self.lock = threading.Lock()
        self.states = {}
        self.manual = deque()
        self.jobs = deque()
        self.inflight = set()
        self.active = None
        self.active_status = ''
        self.wake = threading.Event()
        self.job_ready = threading.Event()
        self.thread = None
        self.previous = {}
        self.motion_candidates = {}
        self.motion_sample_history = {}
        self.due = {}
        self.cooldown = {}
        self.rule_settings = {}
        self.recordings = {}

    def status(self, identifier):
        with self.lock:
            pending = [key for key in self.inflight if key[0] == identifier and key != self.active]
            current = self.active and self.active[0] == identifier
            state = self.states.get(identifier, {})
            status = self.active_status if current else ('Analysis queued' if pending else state.get('status', 'Idle'))
            return {'status': status, 'busy': bool(current or pending or state.get('capturing') or self.recordings.get(identifier)),
                    'recording': bool(self.recordings.get(identifier)),
                    'queued': len(pending), 'testing': bool((current and self.active[2]) or any(key[2] for key in pending)),
                    'active_rule': self.active[1] if current else None, 'active_test': bool(current and self.active[2]),
                    'test_rules': [key[1] for key in self.inflight if key[0] == identifier and key[2]]}

    def update(self, identifier, **values):
        with self.lock:
            self.states.setdefault(identifier, {}).update(values)

    def queue(self, identifier, rule_id='default'):
        key = (identifier, rule_id, True)
        with self.lock:
            if key in self.inflight:
                raise CameraBusy('A test for this analysis rule is already queued.')
            if len(self.inflight) >= MAX_PENDING_ANALYSES:
                raise CameraBusy('The camera analysis queue is full.')
            self.inflight.add(key)
            self.manual.append(key)
        self.wake.set()

    def queue_saved_image(self, identifier, rule_id, settings, jpeg, zones, captured_at, prompt, source_event):
        key = (identifier, rule_id, True)
        with self.lock:
            if key in self.inflight:
                raise CameraBusy('A test for this analysis rule is already queued.')
            if len(self.inflight) >= MAX_PENDING_ANALYSES:
                raise CameraBusy('The camera analysis queue is full.')
            self.inflight.add(key)
            self.jobs.append((key, settings, jpeg, zones, captured_at, None, prompt, source_event, None, None))
        self.job_ready.set()

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self.run, daemon=True, name='camera-capture')
            self.thread.start()
            threading.Thread(target=self.process, daemon=True, name='camera-analysis').start()

    def record_error(self, key, settings, error, jpeg=None, captured_at=None, clip=None,
                     prompt_override=None, source_event=None, motion_debug=None, motion_samples=None):
        message = str(error) if isinstance(error, RuntimeError) else 'Camera operation failed.'
        debug = {
            'stage': 'analysis' if isinstance(error, CameraAnalysisError) else 'camera_pipeline',
            'error_type': type(error).__name__,
            'model': settings.get('model'),
            'notification_mode': settings.get('notification_mode'),
            'trigger': settings.get('trigger'),
            'output_tokens': settings.get('output_tokens'),
        }
        if isinstance(getattr(error, 'debug_info', None), dict):
            debug.update(error.debug_info)
        video = None
        if clip is not None and not key[2]:
            with self.lock:
                self.active_status = f"Finishing motion recording · {settings['rule_name']}"
            try:
                video = clip.result()
            except Exception as exc:
                debug['video_error'] = 'The motion video could not be finalized.'
                if isinstance(getattr(exc, 'debug_info', None), dict):
                    debug['video_debug'] = exc.debug_info
        result = {'error': message, 'debug': debug, 'delivery': [], 'test': key[2],
            'rule_id': key[1], 'rule_name': settings['rule_name'], 'model': settings.get('model'),
            'captured_at': captured_at or time.time()}
        if prompt_override is not None:
            result.update(prompt_override=prompt_override, retest_of=source_event)
        if motion_debug is not None:
            result['motion_debug'] = motion_debug
        if video is not None:
            result['video_duration'] = settings.get('video_duration', RULE_DEFAULTS['video_duration'])
            result['video_audio_requested'] = bool(settings.get('record_audio'))
        encoded_samples = (json.dumps(motion_samples, separators=(',', ':')).encode('utf-8')
                           if motion_samples else None)
        self.registry.add_event(key[0], result, jpeg, video=video, motion_samples=encoded_samples)
        self.update(key[0], status=message)

    def release(self, key):
        with self.lock:
            self.inflight.discard(key)
            if self.active == key:
                self.active = None
            self.active_status = '' if self.active is None else self.active_status

    def record_clip(self, camera, future):
        try:
            future.set_result(record_motion_video(camera))
        except CameraOperationError as exc:
            future.set_exception(exc)
        except Exception as exc:
            future.set_exception(CameraOperationError('Could not record the camera video.',
                                                       {'stage': 'video_recorder',
                                                        'error_type': type(exc).__name__}))
        finally:
            with self.lock:
                identifier = camera['id']
                count = self.recordings[identifier] - 1
                if count:
                    self.recordings[identifier] = count
                else:
                    del self.recordings[identifier]

    def enqueue_frame(self, key, settings, jpeg, zones, captured_at, recording=None, motion_debug=None,
                      motion_samples=None):
        with self.lock:
            if not key[2]:
                if key in self.inflight:
                    return True  # One outstanding automatic job per rule.
                if len(self.inflight) >= MAX_PENDING_ANALYSES:
                    return False
                self.inflight.add(key)
            clip = None
            if not key[2] and settings['trigger'] == 'motion' and settings.get('record_video'):
                clip = recording if recording is not None else Future()
                if not clip.running() and not clip.done():
                    if sum(self.recordings.values()) >= MAX_ACTIVE_RECORDINGS:
                        clip.set_exception(RuntimeError('Video recording capacity is busy.'))
                    else:
                        clip.set_running_or_notify_cancel()
                        identifier = key[0]
                        self.recordings[identifier] = self.recordings.get(identifier, 0) + 1
                        try:
                            threading.Thread(target=self.record_clip, args=(settings, clip),
                                             daemon=True, name='camera-video').start()
                        except RuntimeError:
                            self.recordings[identifier] -= 1
                            if not self.recordings[identifier]:
                                del self.recordings[identifier]
                            clip.set_exception(RuntimeError('Could not start camera video recording.'))
            self.jobs.append((key, settings, jpeg, zones, captured_at, clip, None, None, motion_debug,
                              motion_samples))
        self.job_ready.set()
        return True

    def sample_once(self):
        cameras = self.registry.list('camera')
        with self.lock:
            manual = list(self.manual)
            self.manual.clear()
        rules = {(camera['id'], rule['id']): analysis_settings(camera, rule)
                 for camera in cameras for rule in camera_rules(camera)}
        for key in list(self.rule_settings):
            if rules.get(key) != self.rule_settings[key]:
                self.previous.pop(key, None)
                self.motion_candidates.pop(key, None)
                self.due.pop(key, None)
                with self.lock:
                    self.cooldown.pop(key, None)
        for key in list(self.motion_candidates):
            if key not in rules:
                self.motion_candidates.pop(key, None)
        self.rule_settings = rules
        for key in manual[:]:
            if key[:2] not in rules:
                self.release(key)
                manual.remove(key)
        for camera in cameras:
            identifier = camera['id']
            now = time.monotonic()
            candidates = []
            for rule in camera_rules(camera):
                settings = rules[(identifier, rule['id'])]
                key = (identifier, rule['id'])
                if (*key, True) in manual:
                    candidates.append(((*key, True), settings))
                if not camera['enabled'] or not rule['enabled'] or rule['trigger'] == 'manual':
                    continue
                if now < self.due.get(key, 0):
                    continue
                with self.lock:
                    pending = (*key, False) in self.inflight
                    cooling = now < self.cooldown.get(key, 0)
                self.due[key] = now + rule['interval']
                # Motion sampling continues while an earlier event is analyzed,
                # so its baseline stays current. Periodic rules coalesce missed ticks.
                if rule['trigger'] == 'motion' or not (pending or cooling):
                    candidates.append(((*key, False), settings))
            if not candidates:
                automatic = camera['enabled'] and any(rule['enabled'] and rule['trigger'] != 'manual' for rule in camera_rules(camera))
                with self.lock:
                    if not automatic:
                        self.states.setdefault(identifier, {}).update(status='Ready' if camera['enabled'] else 'Disabled')
                    else:
                        self.states.setdefault(identifier, {'status': 'Watching'})
                continue
            self.update(identifier, status='Capturing photo', capturing=True)
            try:
                jpeg = capture(camera)
                captured_at = time.time()
                frame = motion_image(jpeg)
                sample_entry = {'captured_at': captured_at, 'image_base64': motion_sample_jpeg_base64(jpeg)}
                history = self.motion_sample_history.setdefault(identifier, deque(maxlen=MOTION_SAMPLE_HISTORY))
                history.append(sample_entry)
                recordings = {}
                for key, settings in candidates:
                    moved = []
                    motion_debug = None
                    if not key[2] and settings['trigger'] == 'motion':
                        before = self.previous.get(key[:2])
                        self.previous[key[:2]] = frame
                        motion_diagnostics = None
                        difference = None
                        if before is not None:
                            moved, motion_diagnostics, difference = motion_details(
                                before, frame, settings['zones'], settings.get('motion_sensitivity', 6),
                                settings.get('motion_ignore_timestamp', True))
                            sample_entry['detector'] = motion_diagnostics
                            sample_entry['motion_zones'] = moved
                        if not moved:
                            self.motion_candidates.pop(key[:2], None)
                            continue
                        with self.lock:
                            pending = key in self.inflight
                            cooling = time.monotonic() < self.cooldown.get(key[:2], 0)
                        if pending or cooling:
                            self.motion_candidates.pop(key[:2], None)
                            continue
                        regions = _motion_regions(motion_diagnostics)
                        if not regions:
                            self.motion_candidates.pop(key[:2], None)
                            continue
                        previous_candidate = self.motion_candidates.get(key[:2])
                        if (previous_candidate is None or
                                not _motion_regions_track(previous_candidate['regions'], regions)):
                            self.motion_candidates[key[:2]] = {'captured_at': captured_at, 'zones': moved,
                                                               'regions': regions}
                            continue
                        motion_debug = {
                            'confirmation_samples': MOTION_CONFIRMATION_SAMPLES,
                            'sample_gap_seconds': round(max(0, captured_at - previous_candidate['captured_at']), 1),
                            'zones': moved,
                            'detector': motion_diagnostics,
                            'map_png_base64': motion_map_png_base64(difference),
                        }
                        motion_samples = list(history)
                        self.motion_candidates.pop(key[:2], None)
                    else:
                        motion_samples = None
                    recording = None
                    if not key[2] and settings['trigger'] == 'motion' and settings['record_video']:
                        recording_options = (settings['video_duration'], settings['record_audio'])
                        if recording_options not in recordings:
                            recordings[recording_options] = Future()
                        recording = recordings[recording_options]
                    if not self.enqueue_frame(key, settings, jpeg, moved, captured_at, recording, motion_debug,
                                              motion_samples):
                        self.record_error(key, settings, RuntimeError('Camera analysis queue is full.'), jpeg,
                                          captured_at, motion_debug=motion_debug, motion_samples=motion_samples)
                self.update(identifier, status='Watching' if camera['enabled'] else 'Ready')
            except Exception as exc:
                for key, settings in candidates:
                    if not key[2] and settings['trigger'] == 'motion':
                        self.motion_candidates.pop(key[:2], None)
                    if key[2]:
                        self.release(key)
                    self.record_error(key, settings, exc)
            finally:
                self.update(identifier, capturing=False)

    def run(self):
        while True:
            try:
                self.sample_once()
            except Exception:
                self.logger.warning('Camera capture worker could not read settings.')
            self.wake.wait(2)
            self.wake.clear()

    def current_settings(self, key):
        camera = self.registry.get('camera', key[0])
        if camera:
            rule = next((rule for rule in camera_rules(camera) if rule['id'] == key[1]), None)
            if rule:
                return analysis_settings(camera, rule)
        return None

    def process_next(self):
        with self.lock:
            if not self.jobs:
                return False
            (key, settings, jpeg, zones, captured_at, clip, prompt_override, source_event,
             motion_debug, motion_samples) = self.jobs[0]
            self.active = key
            self.active_status = f"Analyzing {'test photo' if key[2] else 'photo'} · {settings['rule_name']}"
        waiting = False
        try:
            if self.current_settings(key) != settings:
                self.record_error(key, settings, RuntimeError('Analysis rule settings changed.'), jpeg, captured_at,
                                  clip, prompt_override, source_event, motion_debug, motion_samples)
            else:
                analysis = settings
                if settings['notification_mode'] == 'conditions' and any(
                        condition['operator'] == 'changed' for condition in settings['conditions']):
                    events = self.registry.events(key[0])
                    if source_event is not None:
                        source = next((event for event in events if event['id'] == source_event), None)
                        source_order = ((source or {}).get('captured_at', captured_at), source_event)
                        earlier = [event for event in events if not event.get('test') and not event.get('error')
                                   and event.get('rule_id', 'default') == key[1]
                                   and (event.get('captured_at', 0), event['id']) < source_order]
                        previous = max(earlier, key=lambda event: (event.get('captured_at', 0), event['id']),
                                       default=None)
                    else:
                        previous = next((event for event in events
                                         if not event.get('test') and not event.get('error')
                                         and event.get('rule_id', 'default') == key[1]), None)
                    observations = []
                    if previous and previous.get('notification_conditions') == settings['conditions']:
                        observations = previous.get('condition_results', [])
                    analysis = {**settings, 'previous_condition_results': observations}
                if prompt_override is not None:
                    analysis = {**analysis, 'prompt': prompt_override}
                if motion_debug is not None:
                    analysis = {**analysis, 'motion_debug': motion_debug}
                result = self.analyze(analysis, jpeg, zones)
                if self.current_settings(key) == settings:
                    deliveries = []
                    video = None
                    if not key[2] and result['notify'] and settings['enabled'] and settings['rule_enabled']:
                        if clip is not None:
                            try:
                                with self.lock:
                                    self.active_status = f"Finishing motion recording · {settings['rule_name']}"
                                video = clip.result()
                                result['video_duration'] = settings['video_duration']
                                result['video_audio_requested'] = settings['record_audio']
                            except RuntimeError as exc:
                                result['video_error'] = str(exc)
                        if self.current_settings(key) == settings:
                            text = f"{settings['name']} · {settings['rule_name']}: {result['message']}"
                            deliveries = self.channels.send(settings['destinations'], text, jpeg,
                                                            camera_name=settings['name'],
                                                            **({'video': video} if video else {}))
                        else:
                            video = None
                            self.record_error(key, settings, RuntimeError('Analysis rule settings changed.'), jpeg,
                                              captured_at, clip, prompt_override, source_event, motion_debug, motion_samples)
                            return True
                    encoded_samples = (json.dumps(motion_samples, separators=(',', ':')).encode('utf-8')
                                       if motion_samples else None)
                    self.registry.add_event(key[0], {**result, 'delivery': deliveries, 'test': key[2],
                        'rule_id': key[1], 'rule_name': settings['rule_name'], 'model': settings['model'],
                        **({'prompt_override': prompt_override, 'retest_of': source_event}
                           if prompt_override is not None else {}),
                        **({'motion_debug': motion_debug} if motion_debug is not None else {}),
                        'zones': zones, 'captured_at': captured_at},
                        jpeg, video=video, motion_samples=encoded_samples)
                    if not key[2]:
                        with self.lock:
                            self.cooldown[key[:2]] = time.monotonic() + settings['cooldown']
                    self.update(key[0], status='Watching' if settings['enabled'] else 'Analysis complete')
                else:
                    self.record_error(key, settings, RuntimeError('Analysis rule settings changed.'), jpeg,
                                      captured_at, clip, prompt_override, source_event, motion_debug, motion_samples)
        except CameraBusy:
            waiting = True
            with self.lock:
                self.active_status = f"{'Test waiting' if key[2] else 'Waiting'} for Ollama · {settings['rule_name']}"
            return False
        except Exception as exc:
            self.record_error(key, settings, exc, jpeg, captured_at, clip, prompt_override, source_event,
                              motion_debug, motion_samples)
        finally:
            if not waiting:
                with self.lock:
                    self.jobs.popleft()
                self.release(key)
        return True

    def process(self):
        while True:
            try:
                if self.process_next():
                    continue
            except Exception:
                self.logger.warning('Camera analysis worker could not complete its job.')
            self.job_ready.wait(2)
            self.job_ready.clear()
