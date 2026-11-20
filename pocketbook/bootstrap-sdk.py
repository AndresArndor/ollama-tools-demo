#!/usr/bin/env python3
"""Download the pinned official SDK subset; never install system packages."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / 'sdk-files.json').read_text())
ROOT = Path(os.environ.get('POCKETBOOK_SDK_CACHE', Path.home() / '.cache/ollama-pocketbook-build/sdk-6.5'))

def digest(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()

def fetch(item):
    path = ROOT / item['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        current = os.readlink(path).encode()
    elif path.exists():
        current = path.read_bytes()
    else:
        current = b''
    if digest(current) == item['sha']:
        return
    url = f"https://raw.githubusercontent.com/{SPEC['repository']}/{SPEC['revision']}/{item['path']}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read(item['size'] + 1)
            if len(data) != item['size'] or digest(data) != item['sha']:
                raise ValueError(f"SDK checksum mismatch: {item['path']}")
            temporary = path.with_name(path.name + '.download')
            if item['mode'] == '120000':
                target = data.decode()
                if not (path.parent / target).resolve().is_relative_to(ROOT.resolve()):
                    raise ValueError('SDK link escapes its cache directory')
                if temporary.is_symlink() or temporary.exists():
                    temporary.unlink()
                temporary.symlink_to(target)
            else:
                temporary.write_bytes(data)
                temporary.chmod(0o755 if item['mode'] == '100755' else 0o644)
            temporary.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)

def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        for count, _ in enumerate(executor.map(fetch, SPEC['files']), 1):
            if count % 100 == 0:
                print(f"Verified {count}/{len(SPEC['files'])} SDK files", flush=True)
    print(ROOT / 'SDK-B288')

if __name__ == '__main__':
    main()
