"""Optional, best-effort generation alerts for the original Amazfit Bip."""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from queue import Full, Queue
import re
import sqlite3
import subprocess
import threading
import time


_BIP_LOCK = threading.Lock()


def bip_config():
    from device_registry import DeviceRegistry, registry_path
    path = registry_path()
    if not path.exists() and not os.getenv('OLLAMA_BIP_ADDRESS'):
        return None
    try:
        default = next((watch for watch in DeviceRegistry(path).list('watch') if watch.get('default')), None)
    except (OSError, ValueError, sqlite3.Error):
        return None
    if default:
        return default['address'], default['key_path']
    return None


def watch_tool(operation, argument=''):
    config = bip_config()
    if not config:
        return {'error': 'Amazfit Bip is not configured.'}
    if not _BIP_LOCK.acquire(blocking=False):
        return {'error': 'Another Bip operation is in progress.'}
    try:
        result = subprocess.run(
            ['/usr/bin/python3', str(Path(__file__).resolve()), '--tool',
             *config, operation, str(argument)],
            check=True, timeout=85, capture_output=True, text=True,
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {'error': 'The Bip timed out. Check the watch before retrying an alarm.'}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {'error': 'Could not communicate with the Bip. Check its Bluetooth connection.'}
    finally:
        _BIP_LOCK.release()


def deliver_bip_notification(address, key_path, message):
    message = message.replace('\0', ' ')[:120]
    with _BIP_LOCK:
        try:
            subprocess.run(
                ['/usr/bin/python3', str(Path(__file__).resolve()), address, key_path, message],
                check=True, timeout=35, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError('Bip delivery failed. Check the Bluetooth connection.') from None


WATCH_DRIVERS = {'bip': deliver_bip_notification}

def deliver_watch_notification(watch, message):
    driver = WATCH_DRIVERS.get(watch['type'])
    if not driver:
        raise RuntimeError('Unsupported watch type.')
    driver(watch['address'], watch['key_path'], message)


class WatchNotifications:
    def __init__(self, logger, registry=None):
        from device_registry import DeviceRegistry
        self.registry = registry or DeviceRegistry()
        self.queue = Queue(maxsize=8)
        self.logger = logger
        self.thread = None
        self.lock = threading.Lock()

    def send(self, message):
        if not self.registry.path.exists() and not os.getenv('OLLAMA_BIP_ADDRESS'):
            return
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self._deliver, name='watch-notifications', daemon=True)
                self.thread.start()
        try:
            self.queue.put_nowait(message)
        except Full:
            self.logger.warning('Watch alert skipped because the delivery queue is full.')

    def _deliver(self):
        while True:
            message = self.queue.get()
            try:
                for watch in self.registry.list('watch'):
                    if watch.get('completion_alerts'):
                        try:
                            deliver_watch_notification(watch, message)
                        except RuntimeError:
                            self.logger.warning('Watch alert could not be delivered.')
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                self.logger.warning('Watch settings could not be read.')


def send_bip_alert(address, key_path, message, *, operation="alert"):
    # Ubuntu supplies these libraries to its system Python.
    import dbus
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    key = Path(key_path).expanduser().read_bytes()
    if len(key) != 16:
        raise ValueError('Expected a 16-byte Bip key')
    DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    manager = dbus.Interface(bus.get_object('org.bluez', '/'), 'org.freedesktop.DBus.ObjectManager')
    device_iface = 'org.bluez.Device1'
    char_iface = 'org.bluez.GattCharacteristic1'
    devices = [(path, obj[device_iface]) for path, obj in manager.GetManagedObjects().items()
               if obj.get(device_iface, {}).get('Address') == address]
    if not devices:
        raise RuntimeError('Ubuntu cannot see the paired Bip.')
    device, properties = next((item for item in devices if item[1].get('Connected')), devices[0])
    if not properties.get('Connected'):
        try:
            dbus.Interface(bus.get_object('org.bluez', device), device_iface).Connect(timeout=12)
        except dbus.DBusException:
            pass

    proxy = dbus.Interface(bus.get_object('org.bluez', device), 'org.freedesktop.DBus.Properties')
    deadline = time.monotonic() + 5
    while not proxy.Get(device_iface, 'ServicesResolved', timeout=2):
        if time.monotonic() >= deadline:
            raise RuntimeError('Ubuntu could not connect to the Bip. Wake the watch and try again.')
        time.sleep(0.25)

    def characteristic(uuid):
        path, properties = next((path, obj[char_iface]) for path, obj in manager.GetManagedObjects().items()
                                if path.startswith(device + '/')
                                and obj.get(char_iface, {}).get('UUID') == uuid)
        return path, dbus.Interface(bus.get_object('org.bluez', path), char_iface), properties

    auth_path, auth, _ = characteristic('00000009-0000-3512-2118-0009af100700')

    loop = GLib.MainLoop()
    authenticated = False

    def write_auth(data):
        auth.WriteValue(dbus.ByteArray(data), {'type': 'command'}, timeout=2)

    def on_auth(interface, properties, invalidated):
        nonlocal authenticated
        value = bytes(properties.get('Value', []))
        if interface != char_iface or len(value) < 3 or value[0] != 0x10:
            return
        if value[:3] == b'\x10\x02\x01' and len(value) == 19:
            encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
            write_auth(b'\x03\x00' + encryptor.update(value[3:]) + encryptor.finalize())
        else:
            authenticated = value[:3] == b'\x10\x03\x01'
            loop.quit()

    def on_timeout():
        loop.quit()
        return False

    bus.add_signal_receiver(on_auth, signal_name='PropertiesChanged',
                            dbus_interface='org.freedesktop.DBus.Properties', path=auth_path)
    if operation == 'alarm':
        path, control, _ = characteristic('00000003-0000-3512-2118-0009af100700')
        target = alarm_target(datetime.now().astimezone(), message)
        command = bytes([2, 0x80, target.hour, target.minute, 0x80])

        def decode_alarm(value):
            if value[:2] == b'\x10\x02' and len(value) >= 3:
                return ({'alarm_time': target.isoformat(timespec='minutes'), 'slot': 1}
                        if value[2] == 1 else {'error': 'The Bip rejected the alarm.'})

        return bip_reply(bus, GLib, dbus, path, control, control, [command], 'command', decode_alarm, 6)

    auth.StartNotify(timeout=2)
    try:
        write_auth(b'\x02\x00')
        timer = GLib.timeout_add_seconds(5, on_timeout)
        loop.run()
        if not authenticated:
            raise RuntimeError('Bip authentication failed')
        GLib.source_remove(timer)
        if operation == 'weather':
            _, weather, _ = characteristic('00000020-0000-3512-2118-0009af100700')
            for record in json.loads(message):
                for chunk in bip_chunks(bytes.fromhex(record), kind=1):
                    weather.WriteValue(dbus.ByteArray(chunk), {'type': 'command'}, timeout=2)
                    time.sleep(0.15)
            return {'status': 'sent', 'display_confirmed': False}
        if operation == 'pulse':
            path, measurement, _ = characteristic('00002a37-0000-1000-8000-00805f9b34fb')
            _, control, _ = characteristic('00002a39-0000-1000-8000-00805f9b34fb')

            def decode_pulse(value):
                if value:
                    size = 1 + (value[0] & 1)
                    if len(value) >= 1 + size:
                        bpm = int.from_bytes(value[1:1 + size], 'little')
                        if bpm:
                            return {'heart_rate_bpm': bpm}

            commands = [b'\x15\x01\x00', b'\x15\x02\x00', b'\x15\x02\x01']
            return bip_reply(bus, GLib, dbus, path, measurement, control, commands,
                             'request', decode_pulse, 45)
        # Full Huami app notifications carry a sender, body and app name.
        # The older New Alert characteristic can produce a generic message only.
        _, notification, _ = characteristic('00000020-0000-3512-2118-0009af100700')
        for chunk in bip_chunks(bip_notification_payload(message), kind=0):
            notification.WriteValue(dbus.ByteArray(chunk), {'type': 'command'}, timeout=2)
            time.sleep(0.05)
    finally:
        auth.StopNotify(timeout=2)


def bip_notification_payload(message):
    # Limit the UTF-8 body without splitting a multibyte character.
    body = message.replace('\0', ' ')[:120].encode('utf-8', errors='replace')[:210]
    body = body.decode('utf-8', errors='ignore').encode('utf-8') or b' '
    return b'\xfa\x01\x0bOllama\x00' + body + b'\x00Ollama\x00'


def bip_chunks(record, kind):
    pieces = [record[offset:offset + 17] for offset in range(0, len(record), 17)]
    for index, piece in enumerate(pieces):
        if index == len(pieces) - 1:
            flags = 0x80 if index else 0xc0
        else:
            flags = 0x40 if index else 0
        yield bytes([0, flags | kind, index]) + piece


def alarm_target(now, argument):
    if ':' in argument:
        hour, minute = map(int, argument.split(':'))
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        return target if target > now else target + timedelta(days=1)
    target = now + timedelta(minutes=int(argument))
    if target.second or target.microsecond:
        target = target.replace(second=0, microsecond=0) + timedelta(minutes=1)
    return target


def bip_reply(bus, glib, dbus, path, notify, write, commands, write_type, decode, timeout):
    loop = glib.MainLoop()
    result = None
    timed_out = False

    def receive(interface, properties, invalidated):
        nonlocal result
        result = decode(bytes(properties.get('Value', [])))
        if result is not None:
            loop.quit()

    def expire():
        nonlocal timed_out
        timed_out = True
        loop.quit()
        return False

    bus.add_signal_receiver(receive, signal_name='PropertiesChanged',
                            dbus_interface='org.freedesktop.DBus.Properties', path=path)
    notify.StartNotify(timeout=3)
    try:
        for command in commands:
            write.WriteValue(dbus.ByteArray(command), {'type': write_type}, timeout=3)
        timer = glib.timeout_add_seconds(timeout, expire)
        loop.run()
        if not timed_out:
            glib.source_remove(timer)
        return result if result is not None else {'error': 'The Bip did not confirm the request.'}
    finally:
        notify.StopNotify(timeout=2)


if __name__ == '__main__':
    import sys

    if sys.argv[1] == '--tool':
        _, _, address, key_path, operation, argument = sys.argv
        try:
            print(json.dumps(send_bip_alert(address, key_path, argument, operation=operation)))
        except RuntimeError as exc:
            print(json.dumps({'error': str(exc)}))
    else:
        send_bip_alert(*sys.argv[1:])
