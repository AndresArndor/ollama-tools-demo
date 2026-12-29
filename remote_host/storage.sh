#!/bin/bash
# Optional fresh-host alternative to two existing, empty dedicated filesystems.
set -euo pipefail
umask 077
base=/srv/ollama-agent
if [[ $EUID != 0 || $# != 1 || $1 != --allocate-37-gib || -e $base ]] ||
   grep -q "$base" /etc/fstab; then
    echo 'Requires an unused /srv/ollama-agent. Run as root with --allocate-37-gib.' >&2
    exit 2
fi
available=$(df --output=avail -B1 /srv | tail -1)
((available >= 42*1024*1024*1024)) || { echo 'Need at least 42 GiB available on /srv'; exit 1; }
mkdir -m 0755 "$base"
for volume in work backups; do
    size=5G
    if [[ $volume == backups ]]; then size=32G; fi
    image="$base/$volume.img"
    mkdir -m 0755 "$base/$volume"
    fallocate -l "$size" "$image"
    mkfs.ext4 -q -m 0 -E nodiscard "$image"
    mount -o loop,nodev,nosuid "$image" "$base/$volume"
    printf '%s %s ext4 loop,nodev,nosuid,nofail 0 0\n' "$image" "$base/$volume" >> /etc/fstab
done
systemctl daemon-reload
