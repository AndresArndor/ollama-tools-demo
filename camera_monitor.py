"""Local IP camera capture, motion sampling and bounded analysis jobs."""
import base64
import io
import ipaddress
import json
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future
from urllib.parse import quote, urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import requests
from PIL import Image, ImageChops, ImageStat
from requests.auth import HTTPDigestAuth

from image_inputs import normalize_image


class CameraBusy(RuntimeError):
    pass


DEFAULT_CAMERA = dict(name='', type='onvif', host='', port=8000, username='admin', password='',
                      stream_path='/live/channel0', model='', prompt='', enabled=False,
                      trigger='motion', interval=15, cooldown=120, destinations=[], zones=[])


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

    def soap(path, body):
        envelope = ('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
                    'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
                    'xmlns:tt="http://www.onvif.org/ver10/schema"><s:Body>' + body + '</s:Body></s:Envelope>')
        with session.post(base + path, data=envelope, headers={'Content-Type': 'application/soap+xml; charset=utf-8'},
                          timeout=(3, 5), allow_redirects=False, stream=True) as response:
            if response.status_code == 401:
                raise RuntimeError('Camera rejected the ONVIF credentials.')
            if response.status_code != 200:
                raise RuntimeError('Camera ONVIF request failed.')
            data = response.raw.read(1024 * 1024 + 1, decode_content=True)
            if len(data) > 1024 * 1024:
                raise RuntimeError('Camera response is too large.')
            return ET.fromstring(data)

    try:
        capabilities = soap('/onvif/device_service', '<GetCapabilities xmlns="http://www.onvif.org/ver10/device/wsdl"><Category>Media</Category></GetCapabilities>')
        media = capabilities.findtext('.//{*}Media/{*}XAddr')
        endpoint = urlsplit(media or base + '/onvif/media_service')
        if endpoint.scheme != 'http' or endpoint.hostname != camera['host'] or (endpoint.port or 80) != camera['port']:
            raise RuntimeError('ONVIF media endpoint does not match the camera.')
        path = endpoint.path
        profiles = soap(path, '<trt:GetProfiles/>')
        profile = profiles.find('.//{*}Profiles')
        if profile is None or not re.fullmatch(r'[\w.:-]{1,128}', profile.get('token', '')):
            raise RuntimeError('Camera did not provide a usable media profile.')
        token = profile.get('token')
        response = soap(path, '<trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream>'
                        '<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup>'
                        f'<trt:ProfileToken>{token}</trt:ProfileToken></trt:GetStreamUri>')
        return checked_stream(camera, response.findtext('.//{*}Uri') or '')
    except (requests.RequestException, ET.ParseError, ValueError):
        raise RuntimeError('Could not retrieve the camera stream through ONVIF.') from None
    finally:
        session.close()


def checked_stream(camera, url):
    parts = urlsplit(url)
    if parts.scheme != 'rtsp' or parts.hostname != camera['host']:
        raise RuntimeError('Camera returned an invalid RTSP address.')
    if not parts.path or parts.fragment:
        raise RuntimeError('Camera returned an invalid RTSP path.')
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
    except (OSError, subprocess.SubprocessError, ValueError):
        raise RuntimeError('Could not capture a frame from the camera stream.') from None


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
                           pass_fds=(fd,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=duration + 25, check=True)
            output.seek(0)
            video = output.read(max_bytes + 1)
            if len(video) < 1024 or len(video) > max_bytes:
                raise ValueError('Invalid recorded clip size')
            return video
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        raise RuntimeError('Could not record the camera video.') from None


def motion_image(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        return image.convert('L').resize((160, 90))


def motion_zones(before, after, zones):
    difference = ImageChops.difference(before, after)
    zones = zones or [{'name': 'Full frame', 'rect': [0, 0, 100, 100]}]
    moved = []
    for zone in zones:
        x1, y1, x2, y2 = zone['rect']
        crop = difference.crop((int(x1 * 1.6), int(y1 * .9), max(int(x1 * 1.6) + 1, int(x2 * 1.6)),
                                max(int(y1 * .9) + 1, int(y2 * .9))))
        if ImageStat.Stat(crop).mean[0] >= 4:
            moved.append(zone['name'])
    return moved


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

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self.run, daemon=True, name='camera-capture')
            self.thread.start()
            threading.Thread(target=self.process, daemon=True, name='camera-analysis').start()

    def record_error(self, key, settings, error, jpeg=None, captured_at=None):
        message = str(error) if type(error) is RuntimeError else 'Camera operation failed.'
        self.registry.add_event(key[0], {'error': message, 'delivery': [], 'test': key[2],
            'rule_id': key[1], 'rule_name': settings['rule_name'], 'captured_at': captured_at or time.time()}, jpeg)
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
        except Exception:
            future.set_exception(RuntimeError('Could not record the camera video.'))
        finally:
            with self.lock:
                identifier = camera['id']
                count = self.recordings[identifier] - 1
                if count:
                    self.recordings[identifier] = count
                else:
                    del self.recordings[identifier]

    def enqueue_frame(self, key, settings, jpeg, zones, captured_at, recording=None):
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
            self.jobs.append((key, settings, jpeg, zones, captured_at, clip))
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
                self.due.pop(key, None)
                with self.lock:
                    self.cooldown.pop(key, None)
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
                recordings = {}
                for key, settings in candidates:
                    moved = []
                    if not key[2] and settings['trigger'] == 'motion':
                        before = self.previous.get(key[:2])
                        self.previous[key[:2]] = frame
                        if before is not None:
                            moved = motion_zones(before, frame, settings['zones'])
                        if not moved:
                            continue
                    with self.lock:
                        cooling = time.monotonic() < self.cooldown.get(key[:2], 0)
                    if key[2] or not cooling:
                        recording = None
                        if not key[2] and settings['trigger'] == 'motion' and settings['record_video']:
                            recording_options = (settings['video_duration'], settings['record_audio'])
                            if recording_options not in recordings:
                                recordings[recording_options] = Future()
                            recording = recordings[recording_options]
                        if not self.enqueue_frame(key, settings, jpeg, moved, captured_at, recording):
                            self.record_error(key, settings, RuntimeError('Camera analysis queue is full.'), jpeg, captured_at)
                self.update(identifier, status='Watching' if camera['enabled'] else 'Ready')
            except Exception as exc:
                for key, settings in candidates:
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
            key, settings, jpeg, zones, captured_at, clip = self.jobs[0]
            self.active = key
            self.active_status = f"Analyzing {'test photo' if key[2] else 'photo'} · {settings['rule_name']}"
        waiting = False
        try:
            if self.current_settings(key) != settings:
                self.record_error(key, settings, RuntimeError('Analysis rule settings changed.'), jpeg, captured_at)
            else:
                analysis = settings
                if settings['notification_mode'] == 'conditions' and any(
                        condition['operator'] == 'changed' for condition in settings['conditions']):
                    previous = next((event for event in self.registry.events(key[0])
                                     if not event.get('test') and not event.get('error')
                                     and event.get('rule_id', 'default') == key[1]), None)
                    observations = []
                    if previous and previous.get('notification_conditions') == settings['conditions']:
                        observations = previous.get('condition_results', [])
                    analysis = {**settings, 'previous_condition_results': observations}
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
                            deliveries = (self.channels.send(settings['destinations'], text, jpeg, video=video)
                                          if video else self.channels.send(settings['destinations'], text, jpeg))
                        else:
                            video = None
                            self.record_error(key, settings, RuntimeError('Analysis rule settings changed.'), jpeg, captured_at)
                            return True
                    self.registry.add_event(key[0], {**result, 'delivery': deliveries, 'test': key[2],
                        'rule_id': key[1], 'rule_name': settings['rule_name'], 'zones': zones, 'captured_at': captured_at},
                        jpeg, video=video)
                    if not key[2]:
                        with self.lock:
                            self.cooldown[key[:2]] = time.monotonic() + settings['cooldown']
                    self.update(key[0], status='Watching' if settings['enabled'] else 'Analysis complete')
                else:
                    self.record_error(key, settings, RuntimeError('Analysis rule settings changed.'), jpeg, captured_at)
        except CameraBusy:
            waiting = True
            with self.lock:
                self.active_status = f"{'Test waiting' if key[2] else 'Waiting'} for Ollama · {settings['rule_name']}"
            return False
        except Exception as exc:
            self.record_error(key, settings, exc, jpeg, captured_at)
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
