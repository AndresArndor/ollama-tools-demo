"""Unprivileged GPU discovery and activity sampling on Linux."""
from copy import deepcopy
from pathlib import Path
import re
import subprocess
import threading
import time

_inventory_lock = threading.Lock()
_inventory_cache = None
_inventory_at = 0.0


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ''


def number(path):
    try:
        return int(read(path), 0)
    except ValueError:
        return None


def vulkan_inventory():
    """Metadata only: no model loads, system changes, or privileged counters."""
    global _inventory_cache, _inventory_at
    with _inventory_lock:
        now = time.monotonic()
        if _inventory_cache is not None and now - _inventory_at < 60:
            return deepcopy(_inventory_cache)
        devices = []
        try:
            result = subprocess.run(['vulkaninfo', '--summary'], capture_output=True, text=True, timeout=3)
            for block in re.split(r'(?m)^GPU\d+:', result.stdout)[1:]:
                fields = dict(re.findall(r'^\s*(\w+)\s*=\s*(.*?)\s*$', block, re.M))
                kind = fields.get('deviceType', '')
                if kind not in ('PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU', 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU'):
                    continue
                devices.append({'name': fields.get('deviceName', 'GPU'),
                                'vendor': int(fields['vendorID'], 0), 'device': int(fields['deviceID'], 0),
                                'integrated': kind.endswith('INTEGRATED_GPU')})
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            pass
        _inventory_cache, _inventory_at = devices, now
        return deepcopy(devices)


def shared_gpu_memory():
    devices = vulkan_inventory()
    if devices and all(d['integrated'] for d in devices):
        return True
    if devices and all(not d['integrated'] for d in devices):
        return False
    return None  # Mixed/unknown devices: do not assume a particular allocation.


class GpuMonitor:
    def __init__(self, sys_root=Path('/sys')):
        self.sys_root = sys_root
        self.previous = {}
        self.at = None

    def sample(self, now):
        inventory = vulkan_inventory()
        seconds = now - self.at if self.at is not None else 0
        previous = self.previous if 0 < seconds <= 5 else {}
        current, output = {}, []
        for card in sorted((self.sys_root / 'class/drm').glob('card*')):
            if not re.fullmatch(r'card\d+', card.name) or not (card / 'device').exists():
                continue
            device = card / 'device'
            vendor, device_id = number(device / 'vendor'), number(device / 'device')
            match = next((d for d in inventory if d['vendor'] == vendor and d['device'] == device_id), {})
            driver = (device / 'driver').resolve().name
            busy = number(device / 'gpu_busy_percent')
            estimated, source = False, 'driver busy counter'
            idle_values = {}
            if busy is None:
                source, estimated = 'unavailable', True
                for gt in sorted((card / 'gt').glob('gt*')):
                    if number(gt / 'rc6_enable') != 1:
                        continue
                    idle = number(gt / 'rc6_residency_ms')
                    if idle is not None:
                        idle_values[str(gt)] = idle
                old = previous.get(card.name, {})
                percentages = []
                for gt, idle in idle_values.items():
                    before = old.get(gt)
                    if before is not None and idle >= before:
                        percentages.append(max(0, min(100, 100 * (1 - (idle - before) / (seconds * 1000)))))
                if percentages:
                    busy = round(sum(percentages) / len(percentages), 1)
                if idle_values:
                    source = 'RC6 idle-residency estimate'
            current[card.name] = idle_values
            frequency = None
            for path in [card / 'gt/gt0/rps_act_freq_mhz', card / 'gt_cur_freq_mhz']:
                frequency = number(path)
                if frequency is not None:
                    break
            output.append({'name': match.get('name') or f'{card.name} ({driver})', 'card': card.name,
                           'driver': driver, 'integrated': match.get('integrated'),
                           'busy_percent': max(0, min(100, busy)) if busy is not None else None,
                           'estimated': estimated, 'source': source, 'frequency_mhz': frequency,
                           'vram_used_bytes': number(device / 'mem_info_vram_used'),
                           'vram_total_bytes': number(device / 'mem_info_vram_total')})
        self.previous, self.at = current, now
        return output
