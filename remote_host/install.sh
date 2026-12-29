#!/bin/bash
# One-time setup on the REMOTE machine. Run from an administrator-owned directory.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
account=ollamaagent
root=/srv/ollama-agent
key=/etc/ssh/ollama-agent.pub
runner=/usr/local/libexec/ollama-agent.py
image=docker.io/library/python:3.12-slim
if [[ $EUID != 0 || $# != 1 || $1 != /* || ! -f $1 ]]; then
    echo 'Usage on a fresh Linux lab machine: sudo bash install.sh /absolute/path/to/remote.pub' >&2
    exit 2
fi
for bin in podman newuidmap newgidmap loginctl sshd ssh-keygen python3 runuser mountpoint; do
    command -v "$bin" >/dev/null
done
if id "$account" &>/dev/null || [[ -e $key || -e $runner || -e /etc/ollama-agent-image ]] ||
   grep -q 'ollamaagent' /etc/ssh/sshd_config || [[ ! -e /sys/fs/cgroup/cgroup.controllers ]]; then
    echo 'Requires a new service account, unused configuration paths and cgroup v2.' >&2
    exit 1
fi
for volume in work backups; do
    mountpoint -q "$root/$volume" || { echo "Missing dedicated mount $root/$volume"; exit 1; }
    [[ ! -e $root/$volume/data ]]
done
read -r kind data _ < "$1"
[[ $kind == ssh-ed25519 && $data =~ ^[A-Za-z0-9+/]+={0,2}$ ]]
printf '%s %s\n' "$kind" "$data" | ssh-keygen -lf - >/dev/null
useradd --create-home --user-group --shell /bin/sh "$account"
grep -q "^$account:" /etc/subuid
grep -q "^$account:" /etc/subgid
uid=$(id -u "$account")
loginctl enable-linger "$account"
systemctl start "user@$uid.service"
as_agent() {
    runuser -u "$account" -- env -i HOME="/home/$account" USER="$account" LOGNAME="$account" \
        PATH=/usr/bin:/bin XDG_RUNTIME_DIR="/run/user/$uid" \
        DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$uid/bus" "$@"
}
install -D -o root -g root -m 0755 runner.py "$runner"
for volume in work backups; do
    install -d -o "$account" -g "$account" -m 0700 "$root/$volume/data"
done
cd /
as_agent podman pull "$image"
as_agent podman image inspect --format '{{.Id}}' "$image" > /etc/ollama-agent-image
chmod 0644 /etc/ollama-agent-image
# Test the same framed protocol, file helpers, shell, and bind mount over
# private pipes before permitting logins. The workspace is newly created.
as_agent /usr/bin/python3 -I - "$runner" <<'PY'
import json
import os
import subprocess
import sys
import uuid

name = '.install-test-' + uuid.uuid4().hex
with subprocess.Popen([sys.executable, '-I', sys.argv[1]], env=dict(os.environ, SSH_ORIGINAL_COMMAND='false'),
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as runner:
    def request(action, **args):
        print(json.dumps(dict(action=action, **args)), file=runner.stdin, flush=True)
        return json.loads(runner.stdout.readline())

    assert json.loads(runner.stdout.readline()) == {'protocol': 1}
    assert request('open').get('ready'), 'Check Podman, cgroup delegation, mount sizes and sandbox limits'
    for step, (op, args) in enumerate([
            ('remote_write', dict(path=name, content='print(6*7)')),
            ('remote_exec', dict(command='python3 -I ' + name)),
            ('remote_delete', dict(path=name))], 1):
        result = request(op, step=step, **args)
        stdout = ''
        while 'stream' in result:
            if result['stream'] == 'stdout':
                stdout += result['text']
            else:
                print(result['text'], file=sys.stderr)
            result = json.loads(runner.stdout.readline())
        assert result['state'] == 'exited' and result['code'] == 0, op
        if op == 'remote_exec':
            assert stdout.strip() == '42'
    assert request('close') == {'closed': True}
    assert runner.wait(timeout=10) == 0
PY
# Keep the Match block at EOF, outside any distribution include directory.
sshd -t
cat >> /etc/ssh/sshd_config <<'SSHD'

# Ollama remote agent
Match User ollamaagent
    AuthenticationMethods publickey
    AuthorizedKeysFile /etc/ssh/ollama-agent.pub
    ForceCommand /usr/bin/python3 -I /usr/local/libexec/ollama-agent.py
    DisableForwarding yes
    PermitTTY no
    PermitTunnel no
    PermitUserRC no
SSHD
sshd -t
effective=$(sshd -T -C user="$account",host=localhost,addr=127.0.0.1)
grep -Fxq "forcecommand /usr/bin/python3 -I $runner" <<< "$effective"
grep -Fxq 'disableforwarding yes' <<< "$effective"
grep -Fxq "authorizedkeysfile $key" <<< "$effective"
printf 'restrict,command="/usr/bin/python3 -I %s" %s %s\n' "$runner" "$kind" "$data" > "$key"
chmod 0644 "$key"
echo 'Check the SSH configuration, then reload ssh.service. Compare this fingerprint on the laptop.'
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
