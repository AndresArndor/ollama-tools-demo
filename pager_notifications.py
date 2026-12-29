"""Persisted pager settings and serialized, best-effort RF notifications."""

import queue
import re
import threading
import unicodedata
import uuid

from pager_transport import PagerTransport, endpoint, fingerprint

_CYRILLIC = dict(
    zip(
        'абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ',
        (
            'a b v g d e yo zh z i y k l m n o p r s t u f kh ts ch sh shch'.split()
            + ['', 'y', '', 'e', 'yu', 'ya', 'i', 'yi', 'ye', 'g']
        ),
        strict=True,
    )
)
_EVENTS = {'web': 'OLLAMA REPLY READY', 'telegram': 'TELEGRAM REPLY READY', 'dialogue': 'DIALOGUE FINISHED'}


# Avoid broadcasting likely credentials or embedded model control text. This
# cannot detect all private content, so reply text always requires explicit opt-in.
_SENSITIVE = re.compile(
    r'<\s*/?\s*(?:think(?:ing)?|reasoning|analysis|tool_call)\b|<\|(?:channel|start|message)\|>'
    r'|\b(?:pass(?:word|phrase|wd)|api[ _-]?key|access[ _-]?token|secret|bearer|authorization|парол\w*|токен)\b'
    r'|-----BEGIN [^\n]*PRIVATE KEY|\b(?:sk-|gh[pousr]_)[\w-]{12,}|\b\d{5,}:[\w-]{20,}'
    r'|\b[a-z]{2,12}://[^\s/]+@|data:[^\s,]*;base64,',
    re.IGNORECASE,
)


def radio_text(callsign, message, *, preview=False):
    if not isinstance(message, str) or (not preview and len(message) > 1000):
        raise ValueError('Enter a short test message.')
    letters = []
    for char in message:
        value = _CYRILLIC.get(char.lower(), char)
        letters.append(value.upper() if char.isupper() else value)
    ascii_text = unicodedata.normalize('NFKD', ''.join(letters)).encode('ascii', 'ignore').decode()
    body = ' '.join(re.sub('[^ -~]', ' ', ascii_text).split())
    if not body:
        raise ValueError('Enter a printable test message.')
    text = f'{callsign} {body}'
    if preview and len(text) > 160:
        return text[:157].rstrip() + '...'
    return text[:160].rstrip()


def completion_text(callsign, notice, reply):
    # Only the final visible response is supplied. Keep work bounded even for
    # very long generations and fall back to the event label for unusable text.
    if isinstance(reply, str):
        excerpt = reply[:4096]
        if not _SENSITIVE.search(excerpt):
            try:
                return radio_text(callsign, excerpt, preview=True)
            except ValueError:
                pass
    return radio_text(callsign, notice)


def _name(data):
    name = data.get('name')
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
        raise ValueError('Enter a device name of up to 100 characters.')
    return name.strip()


def _switch(data, key):
    value = data.get(key, False)
    if type(value) is not bool:
        raise ValueError('Invalid switch setting.')
    return value


def transmitter_settings(data):
    host, port = data.get('host'), data.get('port', 22)
    endpoint(host, port)
    user, call = data.get('username'), data.get('callsign')
    if not isinstance(user, str) or not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_-]{0,31}', user):
        raise ValueError('Invalid SSH username.')
    if not isinstance(call, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9/-]{1,19}', call):
        raise ValueError('Enter the Pi-Star station callsign.')
    frequency = data.get('frequency_hz')
    if type(frequency) is not int or not 1 <= frequency <= 9999999999:
        raise ValueError('Enter the expected frequency.')
    key = data.get('host_key', '')
    if key != '':
        fingerprint(key)
    return dict(
        name=_name(data),
        host=host,
        port=port,
        username=user,
        callsign=call.upper(),
        frequency_hz=frequency,
        host_key=key,
        enabled=_switch(data, 'enabled'),
    )


def pager_settings(data):
    mode = data.get('completion_mode', 'notice')
    if mode not in ('notice', 'reply'):
        raise ValueError('Choose notification only or reply text.')
    ric = data.get('ric')
    if type(ric) is not int or not 1 <= ric <= 2097151:
        raise ValueError('Enter a RIC between 1 and 2097151.')
    if data.get('type', 'alphanumeric') != 'alphanumeric':
        raise ValueError('Only alphanumeric pagers are supported.')
    return dict(
        name=_name(data),
        ric=ric,
        type='alphanumeric',
        enabled=_switch(data, 'enabled'),
        completion_alerts=_switch(data, 'completion_alerts'),
        completion_mode=mode,
    )


class PagerNotifications:
    def __init__(self, registry, transport=None, capacity=16):
        self.registry = registry
        self.transport = transport or PagerTransport()
        self.queue = queue.Queue(maxsize=capacity)
        self.lock = threading.Lock()
        self.radio = threading.Lock()
        self.worker = None
        self.last_check = (None, {})

    def recover(self):
        # Never replay an interrupted submission after a process restart.
        for row in self.registry.recent_pages():
            if row['status'] == 'queued':
                self.registry.page_result(row['id'], row['recipient'], 'unconfirmed', 'Service restarted.')

    def transmitter(self):
        return next(iter(self.registry.list('transmitter')), None)

    def check(self):
        tx = self.transmitter()
        if not tx:
            raise ValueError('Save the transmitter first.')
        if not self.radio.acquire(blocking=False):
            raise ValueError('Transmitter busy. Try checking again shortly.')
        try:
            _, info = self._exchange(tx)
            return info
        finally:
            self.radio.release()

    def _exchange(self, tx, *args):
        try:
            status, info = self.transport.exchange(tx, *args)
        except (OSError, RuntimeError, ValueError):
            status, info = 'failed', dict(connected=False, error='Could not run the SSH check.')
        self.last_check = tx, info
        return status, info

    def completion(self, event, reply=None):
        try:
            pagers = self.registry.list('pager')
        except Exception:
            # A registry failure must never change a successfully generated reply.
            return
        for pager in pagers:
            if pager['enabled'] and pager['completion_alerts']:
                try:
                    self.enqueue(
                        pager['id'], _EVENTS[event], completion=True, reply=reply, expected_ric=pager['ric']
                    )
                except Exception:
                    continue

    def enqueue(self, identifier, message, *, completion=False, reply=None, expected_ric=None):
        tx = self.transmitter()
        pager = self.registry.get('pager', identifier)
        if not pager or not pager['enabled'] or (completion and not pager['completion_alerts']):
            return dict(status='failed', error='Pager removed or disabled.')
        if expected_ric is not None and expected_ric != pager['ric']:
            return dict(status='failed', error='The RIC changed. Refresh and confirm the new address.')
        if not tx or not tx['enabled']:
            return dict(status='failed', error='Transmitter unavailable or disabled.')
        if completion and pager.get('completion_mode') == 'reply':
            text = completion_text(tx['callsign'], message, reply)
        else:
            text = radio_text(tx['callsign'], message)
        page = f'page {pager["ric"]} {text}'
        ticket = uuid.uuid4().hex
        with self.lock:
            if self.worker is None or not self.worker.is_alive():
                self.worker = threading.Thread(target=self._deliver, name='pager-delivery', daemon=True)
                self.worker.start()
            if self.queue.full():
                self.registry.page_result(ticket, identifier, 'failed', 'Pager queue full.')
                return dict(status='failed', error='Pager queue full.')
            self.registry.page_result(ticket, identifier, 'queued')
            self.queue.put_nowait((ticket, tx, pager, page))
        return dict(ticket=ticket, status='queued')

    def _deliver(self):
        while True:
            ticket, tx, pager, page = self.queue.get()
            try:

                def current():
                    return self.transmitter() == tx and self.registry.get('pager', pager['id']) == pager

                with self.radio:
                    if current():
                        status, info = self._exchange(tx, page, current)
                    else:
                        status, info = 'failed', dict(error='Device changed before transmission.')
                self.registry.page_result(ticket, pager['id'], status, info.get('error'))
            except Exception:
                # Never resubmit, or log a subprocess exception containing user data.
                try:
                    self.registry.page_result(ticket, pager['id'], 'unconfirmed', 'Delivery interrupted.')
                except Exception:
                    pass
            finally:
                self.queue.task_done()


if __name__ == '__main__':
    import argparse
    import json
    import sys

    from device_registry import DeviceRegistry

    parser = argparse.ArgumentParser(description='Import a transmitter and pager once from local JSON on stdin.')
    parser.add_argument('--provision', action='store_true', required=True)
    parser.parse_args()
    data = json.load(sys.stdin)
    created = DeviceRegistry().provision_pagers(
        transmitter_settings(data['transmitter']), pager_settings(data['pager'])
    )
    print('Provisioned.' if created else 'Already configured. No changes.')
