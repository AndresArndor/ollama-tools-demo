"""One local MMDVM-Host, isolated from the Remote Agent and model tools."""

import base64
import hashlib
import ipaddress
import json
import re
import shlex
import subprocess
import tempfile
import threading
from pathlib import Path

SSH_TIMEOUT = 17


def fingerprint(key):
    if not isinstance(key, str) or not re.fullmatch(r'ssh-ed25519 [A-Za-z0-9+/]{68}', key):
        raise ValueError('Supply an Ed25519 host key.')
    blob = base64.b64decode(key.split()[1])
    if not blob.startswith(b'\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20'):
        raise ValueError('Invalid Ed25519 host key.')
    return 'SHA256:' + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip('=')


def endpoint(host, port):
    if (
        not isinstance(host, str)
        or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}', host)
        or type(port) is not int
        or not 1 <= port <= 65535
    ):
        raise ValueError('Enter a hostname or IPv4 address and SSH port.')


def scan_host(host, port):
    """Discovery only. The operator must verify the fingerprint out of band."""
    endpoint(host, port)
    try:
        addresses = subprocess.run(['getent', 'ahostsv4', host], timeout=5, capture_output=True, text=True)
        address = str(ipaddress.IPv4Address(addresses.stdout.split()[0]))
        scan = subprocess.run(
            ['ssh-keyscan', '-T', '4', '-p', str(port), '-t', 'ed25519', address],
            timeout=6,
            capture_output=True,
            text=True,
        )
        row = next((line for line in scan.stdout.splitlines() if not line.startswith('#')), '')
        key = ' '.join(row.split()[1:3])
        return dict(host_key=key, fingerprint=fingerprint(key))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        raise RuntimeError('No Ed25519 host key found. Check the hostname and port.') from None


# Read only the three non-secret fields from the running host's configuration.
# Keep the same pinned connection open until the local checks finish. EOF during
# a check (or timeout) must never publish anything except the modem query.
_REMOTE = r"""
set -eu
cfg=
for proc in /proc/[0-9]*/comm; do
    IFS= read -r name < "$proc" || continue
    case "$name" in MMDVM-Host|MMDVMHost) ;; *) continue ;; esac
    [ -z "$cfg" ] || exit 11
    cfg=$(tr '\000' '\n' < "${proc%/*}/cmdline" | awk 'NR>1 && /^\// {print; exit}')
    [ -n "$cfg" ] || exit 12
done
[ -n "$cfg" ] || exit 11
[ -r "$cfg" ] || exit 12
awk -F= '
  {gsub(/[ \t\r]/,"")}
  /^\[/ {section=$0}
  section=="[General]" && $1=="Callsign" {call=$2}
  section=="[POCSAG]" && $1=="Enable" {enabled=$2}
  section=="[POCSAG]" && $1=="Frequency" {freq=$2}
  END {print call, enabled, freq}
' "$cfg"
rr() { mosquitto_rr -h 127.0.0.1 -W 4 -t host/command -e host/response -m "$1"; }
rr modem
if IFS= read -r page; then
    rr "$page"
fi
"""
COMMAND = 'sh -c ' + shlex.quote(_REMOTE)


class PagerTransport:
    def __init__(self, directory=None):
        self.directory = directory or Path.home() / '.local/share/ollama-pager'
        self.key = self.directory / 'id_ed25519'
        self.key_lock = threading.Lock()

    def public_key(self, generate=False):
        with self.key_lock:
            try:
                if generate and not self.key.exists():
                    self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                    self.directory.chmod(0o700)
                    subprocess.run(
                        ['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', 'ollama-pager', '-f', str(self.key)],
                        timeout=10,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        check=True,
                    )
                if not self.key.exists():
                    return ''
                public = self.key.with_suffix('.pub').read_text().strip().split()
                key = ' '.join(public[:2])
                fingerprint(key)
                return key + ' ollama-pager'
            except (OSError, ValueError, subprocess.SubprocessError):
                raise RuntimeError('Cannot read or generate the dedicated pager key.') from None

    def exchange(self, tx, page=None, still_current=lambda: True):
        info = dict(connected=False, modem=None, pocsag=None, frequency_hz=None, error=None)
        if not tx['host_key']:
            info['error'] = 'Verify and pin the SSH host key first.'
            return 'failed', info
        if not self.key.is_file() or self.key.stat().st_mode & 0o077:
            info['error'] = 'Generate a dedicated key with owner-only permissions.'
            return 'failed', info
        fingerprint(tx['host_key'])
        with tempfile.NamedTemporaryFile(dir=self.directory, mode='w') as hosts:
            hosts.write('ollama-pager ' + tx['host_key'] + '\n')
            hosts.flush()
            args = [
                'ssh',
                '-F',
                '/dev/null',
                '-T',
                '-oBatchMode=yes',
                '-oIdentitiesOnly=yes',
                '-oIdentityAgent=none',
                '-oPreferredAuthentications=publickey',
                '-oConnectTimeout=5',
                '-oStrictHostKeyChecking=yes',
                '-oGlobalKnownHostsFile=/dev/null',
                '-oHostKeyAlias=ollama-pager',
                '-oUserKnownHostsFile=' + hosts.name,
                '-oHostKeyAlgorithms=ssh-ed25519',
                '-i',
                str(self.key),
                '-p',
                str(tx['port']),
                '-l',
                tx['username'],
                '--',
                tx['host'],
                COMMAND,
            ]
            with subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            ) as ssh:
                timer = threading.Timer(SSH_TIMEOUT, ssh.kill)
                timer.start()
                try:
                    return self._dialog(ssh, tx, page, info, still_current)
                finally:
                    timer.cancel()
                    if ssh.poll() is None:
                        ssh.kill()

    @staticmethod
    def _dialog(ssh, tx, page, info, still_current):
        submitted = False
        try:
            raw = ssh.stdout.readline(256)
            if not raw:
                # Never propagate or log raw process diagnostics.
                diagnostic = ssh.stderr.read(4096).lower()
                if b'permission denied' in diagnostic:
                    info['error'] = 'SSH authentication failed. Check the username and register the public key.'
                elif b'host key verification failed' in diagnostic:
                    info['error'] = 'SSH host identity mismatch. Verify the Pi fingerprint independently.'
                elif b'timed out' in diagnostic or ssh.poll() == -9:
                    info['error'] = 'SSH connection timed out.'
                elif ssh.poll() in (11, 12):
                    info['error'] = 'No running MMDVM-Host or readable configuration.'
                else:
                    info['error'] = 'Cannot reach the transmitter. Check SSH and MMDVM-Host.'
                return 'failed', info
            line = raw.decode('ascii').split()
            if len(line) != 3 or not line[2].isdigit():
                info['error'] = 'Check SSH authentication, pinned host, and running MMDVM-Host configuration.'
                return 'failed', info
            call, enabled, frequency = line
            info.update(connected=True, frequency_hz=int(frequency))
            modem = json.loads(ssh.stdout.readline(8192))
            if not isinstance(modem, dict) or not isinstance(modem.get('description'), str):
                raise ValueError
            info.update(
                modem=modem['description'][:160],
                pocsag=enabled == '1'
                and modem.get('open') is True
                and isinstance(modem.get('modes'), list)
                and 'POCSAG' in modem['modes'],
            )
            if call.upper() != tx['callsign']:
                info['error'] = 'Station callsign mismatch.'
            elif not info['pocsag']:
                info['error'] = 'POCSAG disabled or unsupported by the open modem.'
            elif info['frequency_hz'] != tx['frequency_hz']:
                info['error'] = 'POCSAG frequency mismatch. Check Pi-Star.'
            elif not still_current():
                info['error'] = 'Settings changed before transmission.'
            if info['error']:
                return 'failed', info
            if page is None:
                return 'connected', info
            submitted = True
            ssh.stdin.write(page.encode('ascii') + b'\n')
            ssh.stdin.flush()
            reply = ssh.stdout.readline(64).rstrip(b'\r\n')
            if reply == b'OK':
                return 'accepted', info
            if reply == b'KO':
                info['error'] = 'MMDVM-Host rejected the page.'
                return 'failed', info
        except (OSError, ValueError):
            pass
        if submitted:
            info['error'] = 'No definitive reply. The page may have aired. No retry.'
            return 'unconfirmed', info
        info['error'] = 'No valid modem response. Check MQTT, mosquitto_rr and MMDVM-Host.'
        return 'failed', info
