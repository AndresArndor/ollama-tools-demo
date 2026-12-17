"""Local IP camera capture, motion sampling and bounded analysis jobs."""
import base64
import io
import ipaddress
import json
import re
import subprocess
import threading
import time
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
    if result['enabled'] and (not result['model'] or not result['prompt'].strip()):
        raise ValueError('Choose a vision model and prompt before enabling monitoring.')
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
            'password_saved': bool(camera.get('password'))}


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


def capture(camera):
    url = (onvif_stream(camera) if camera['type'] == 'onvif' else checked_stream(camera,
           f"rtsp://{camera['host']}:{camera['port']}{camera['stream_path']}"))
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
        self.pending = set()
        self.wake = threading.Event()
        self.thread = None

    def status(self, identifier):
        with self.lock:
            state = self.states.get(identifier, {})
            return {'status': state.get('status', 'Idle'), 'busy': state.get('busy', False)}

    def update(self, identifier, **values):
        with self.lock:
            self.states.setdefault(identifier, {}).update(values)

    def queue(self, identifier):
        with self.lock:
            if self.states.get(identifier, {}).get('busy') or identifier in self.pending:
                raise CameraBusy('An analysis is already pending.')
            self.pending.add(identifier)
            self.states.setdefault(identifier, {}).update(status='Waiting for analysis', busy=True)
        self.wake.set()

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self.run, daemon=True, name='camera-monitor')
            self.thread.start()

    def run(self):
        previous = {}
        due = {}
        cooldown = {}
        pending_frames = {}
        while True:
            try:
                cameras = self.registry.list('camera')
                ids = {camera['id'] for camera in cameras}
                for mapping in (previous, due, cooldown, pending_frames):
                    for identifier in set(mapping) - ids:
                        mapping.pop(identifier, None)
                for camera in cameras:
                    identifier = camera['id']
                    with self.lock:
                        manual = identifier in self.pending
                        self.pending.discard(identifier)
                    automatic = camera['enabled'] and camera['trigger'] != 'manual'
                    waiting_test = identifier in pending_frames and pending_frames[identifier][2]
                    if not automatic and not manual and not waiting_test:
                        pending_frames.pop(identifier, None)
                        previous.pop(identifier, None)
                        self.update(identifier, status='Disabled' if not camera['enabled'] else 'Ready', busy=False)
                        continue
                    now = time.monotonic()
                    if not manual and identifier not in pending_frames and now < due.get(identifier, 0):
                        continue
                    self.update(identifier, status='Capturing / analyzing', busy=True)
                    jpeg = None
                    try:
                        if manual or identifier not in pending_frames:
                            jpeg = capture(camera)
                            due[identifier] = now + camera['interval']
                            frame = motion_image(jpeg)
                            before = previous.get(identifier)
                            previous[identifier] = frame
                            moved = motion_zones(before, frame, camera['zones']) if before is not None else []
                            if not manual and (now < cooldown.get(identifier, 0) or
                                    (camera['trigger'] == 'motion' and not moved)):
                                self.update(identifier, status='Watching', busy=False)
                                continue
                            pending_frames[identifier] = (jpeg, moved, manual, camera, time.time())
                        jpeg, moved, test, saved, captured_at = pending_frames[identifier]
                        if saved != camera:
                            pending_frames.pop(identifier, None)
                            self.update(identifier, status='Settings changed', busy=False)
                            continue
                        result = self.analyze(camera, jpeg, moved)
                        pending_frames.pop(identifier, None)
                        cooldown[identifier] = time.monotonic() + camera['cooldown']
                        current = self.registry.get('camera', identifier)
                        if current != camera:
                            self.update(identifier, status='Settings changed', busy=False)
                            continue
                        deliveries = []
                        if not test and result['notify'] and camera['enabled']:
                            deliveries = self.channels.send(camera['destinations'],
                                f"{camera['name']}: {result['message']}", jpeg)
                        self.registry.add_event(identifier, {**result, 'delivery': deliveries, 'test': test,
                                                             'zones': moved, 'captured_at': captured_at}, jpeg)
                        self.update(identifier, status='Watching' if automatic else 'Analysis complete', busy=False)
                    except CameraBusy:
                        self.update(identifier, status='Waiting for Ollama', busy=True)
                    except Exception as exc:
                        pending_frames.pop(identifier, None)
                        due[identifier] = time.monotonic() + camera['interval']
                        # Exceptions from external tools can contain credentials. Only display known safe errors.
                        message = str(exc) if type(exc) is RuntimeError else 'Camera operation failed.'
                        self.registry.add_event(identifier, {'error': message, 'delivery': [], 'test': manual}, jpeg)
                        self.update(identifier, status=message, busy=False)
            except Exception:
                self.logger.warning('Camera monitor could not read settings.')
            self.wake.wait(2)
            self.wake.clear()
