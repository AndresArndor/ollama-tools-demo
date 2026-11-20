"""Read-only, cached host telemetry; no polling or background work while unused."""
from copy import deepcopy
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import threading
import time

import requests
from gpu_monitor import GpuMonitor

PROC = Path('/proc')
SYS = Path('/sys')


def read_text(path):
    try:
        return path.read_text()
    except (OSError, UnicodeError):
        return ''


def read_cpu():
    output = {}
    for line in read_text(PROC / 'stat').splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r'cpu\d*', fields[0]):
            continue
        try:
            counters = [int(value) for value in fields[1:9]]
            if len(counters) >= 5:
                output[fields[0]] = (sum(counters), counters[3] + counters[4], counters[4])
        except ValueError:
            continue
    return output


def cpu_delta(previous, current):
    if previous is None or current is None:
        return None, None
    total = current[0] - previous[0]
    if total <= 0 or any(current[i] < previous[i] for i in (0, 1, 2)):
        return None, None
    clamp = lambda value: round(max(0, min(100, value)), 1)
    return clamp(100 * (1 - (current[1] - previous[1]) / total)), clamp(100 * (current[2] - previous[2]) / total)


def memory_snapshot():
    values = {}
    for line in read_text(PROC / 'meminfo').splitlines():
        fields = line.split()
        try:
            if len(fields) >= 2:
                values[fields[0].rstrip(':')] = int(fields[1]) * 1024
        except ValueError:
            pass
    total, available = values.get('MemTotal'), values.get('MemAvailable')
    swap_total, swap_free = values.get('SwapTotal'), values.get('SwapFree')
    return {'total_bytes': total, 'available_bytes': available, 'free_bytes': values.get('MemFree'),
            'used_bytes': total - available if total is not None and available is not None else None,
            'cached_bytes': values.get('Cached'),
            'swap_total_bytes': swap_total,
            'swap_used_bytes': swap_total - swap_free if swap_total is not None and swap_free is not None else None}


def counters_snapshot():
    network = {}
    for line in read_text(PROC / 'net/dev').splitlines():
        if ':' not in line:
            continue
        name, data = line.split(':', 1)
        values = data.split()
        if name.strip() == 'lo' or len(values) < 9:
            continue
        try:
            network[name.strip()] = (int(values[0]), int(values[8]))
        except ValueError:
            pass
    disks = {}
    for line in read_text(PROC / 'diskstats').splitlines():
        fields = line.split()
        if len(fields) < 10 or not re.fullmatch(r'(?:sd[a-z]+|vd[a-z]+|nvme\d+n\d+|mmcblk\d+)', fields[2]):
            continue
        try:
            disks[fields[2]] = (int(fields[5]) * 512, int(fields[9]) * 512)
        except ValueError:
            pass
    swap = {}
    for line in read_text(PROC / 'vmstat').splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in ('pswpin', 'pswpout'):
            try:
                swap[fields[0]] = int(fields[1]) * os.sysconf('SC_PAGE_SIZE')
            except (ValueError, OSError):
                pass
    return {'network': network, 'disks': disks, 'swap': swap}


def rate(before, after, seconds):
    if before is None or after is None or seconds <= 0 or after < before:
        return None
    return round((after - before) / seconds, 1)


def temperatures():
    output = []
    for zone in sorted((SYS / 'class/thermal').glob('thermal_zone*')):
        name = read_text(zone / 'type').strip()
        if not any(word in name.lower() for word in ('cpu', 'pkg', 'k10', 'acpitz')):
            continue
        try:
            value = float(read_text(zone / 'temp')) / 1000
            if 0 < value < 150:
                output.append({'name': name, 'celsius': round(value, 1)})
        except ValueError:
            pass
    return output[:8]


def pressure():
    output = {}
    for name in ('cpu', 'memory', 'io'):
        for line in read_text(PROC / 'pressure' / name).splitlines():
            if line.startswith('some '):
                try:
                    output[name] = float(dict(field.split('=', 1) for field in line.split()[1:])['avg10'])
                except (KeyError, ValueError):
                    pass
    return output




class SystemMetrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.cached = None
        self.updated = 0.0
        self.previous = None
        self.models_cache = {}
        self.gpu = GpuMonitor()

    def running_models(self, ollama_url):
        now = time.monotonic()
        cached = self.models_cache.get(ollama_url)
        if cached and now - cached[0] < 3:
            return deepcopy(cached[1])
        try:
            response = requests.get(ollama_url.rsplit('/api/', 1)[0] + '/api/ps', timeout=(0.3, 0.7))
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or not isinstance(data.get('models'), list):
                raise ValueError('Invalid model list')
            models = []
            for item in data['models'][:16]:
                if not isinstance(item, dict):
                    continue
                details = item.get('details') or {}
                models.append({'name': str(item.get('name') or item.get('model') or 'Unknown model'),
                               'memory_bytes': item.get('size'), 'vram_bytes': item.get('size_vram'),
                               'context_tokens': item.get('context_length'),
                               'quantization': details.get('quantization_level') if isinstance(details, dict) else None})
            result = {'available': True, 'models': models}
        except (requests.RequestException, ValueError):
            result = {'available': False, 'models': [], 'error': 'Ollama model telemetry is unavailable.'}
        self.models_cache[ollama_url] = (now, result)
        return deepcopy(result)

    def sample(self, ollama_url, disk_path):
        with self.lock:
            now = time.monotonic()
            if self.cached and now - self.updated < 0.8:
                return deepcopy(self.cached)
            cpu = read_cpu()
            counters = counters_snapshot()
            previous = self.previous if self.previous and now - self.previous['at'] <= 5 else None
            seconds = now - previous['at'] if previous else 0
            prev_cpu = previous['cpu'] if previous else {}
            busy, iowait = cpu_delta(prev_cpu.get('cpu'), cpu.get('cpu'))
            cores = [{'name': name, 'busy_percent': cpu_delta(prev_cpu.get(name), value)[0]}
                     for name, value in cpu.items() if name != 'cpu']
            frequency = []
            for line in read_text(PROC / 'cpuinfo').splitlines():
                if line.startswith('cpu MHz'):
                    try:
                        frequency.append(float(line.split(':', 1)[1]))
                    except ValueError:
                        pass
            try:
                load = list(os.getloadavg())
            except (OSError, AttributeError):
                load = None
            old = previous['counters'] if previous else {'network': {}, 'disks': {}, 'swap': {}}
            network = [{'name': name, 'receive_bytes_per_second': rate(old['network'].get(name, (None, None))[0], data[0], seconds),
                        'send_bytes_per_second': rate(old['network'].get(name, (None, None))[1], data[1], seconds)}
                       for name, data in counters['network'].items()]
            disks = [{'name': name, 'read_bytes_per_second': rate(old['disks'].get(name, (None, None))[0], data[0], seconds),
                      'write_bytes_per_second': rate(old['disks'].get(name, (None, None))[1], data[1], seconds)}
                     for name, data in counters['disks'].items()]
            try:
                disk = shutil.disk_usage(disk_path)
                disk_space = {'total_bytes': disk.total, 'used_bytes': disk.used, 'free_bytes': disk.free}
            except OSError:
                disk_space = None
            try:
                uptime = float(read_text(PROC / 'uptime').split()[0])
            except (IndexError, ValueError):
                uptime = None
            result = {'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
                      'sample_seconds': round(seconds, 2) if previous else None,
                      'cpu': {'busy_percent': busy, 'iowait_percent': iowait, 'cores': cores,
                              'logical_cpus': os.cpu_count(), 'frequency_mhz': round(sum(frequency) / len(frequency)) if frequency else None,
                              'load_average': load},
                      'memory': memory_snapshot(),
                      'swap_io': {key: rate(old['swap'].get(key), counters['swap'].get(key), seconds) for key in ('pswpin', 'pswpout')},
                      'network': network, 'disks': disks, 'disk_space': disk_space,
                      'pressure': pressure(), 'temperatures': temperatures(), 'gpus': self.gpu.sample(now),
                      'uptime_seconds': uptime,
                      'ollama': self.running_models(ollama_url)}
            self.previous = {'at': now, 'cpu': cpu, 'counters': counters}
            self.cached = deepcopy(result)
            self.updated = now
            return result


METRICS = SystemMetrics()
