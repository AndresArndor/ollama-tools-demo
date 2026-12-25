"""CPU-first dispatch for independent Ollama requests sharing host memory."""
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import threading
import time

import requests

from context_memory import can_share_model_memory
from ollama_benchmark import placement

DEFAULTS = {'enabled': False, 'allow_screen_on': False, 'models': []}
LOG = logging.getLogger(__name__)


def screen_state(root=Path('/sys/class/drm')):
    """Read physical connector power, independent of which client sent the request."""
    states = []
    for connector in root.glob('card*-*'):
        try:
            status = (connector / 'status').read_text().strip()
            if status == 'disconnected':
                continue
            if status != 'connected':
                states.append('unknown')
                continue
            power = (connector / 'dpms').read_text().strip().lower()
            states.append(power if power in ('on', 'off') else 'unknown')
        except OSError:
            states.append('unknown')
    if 'on' in states:
        return 'on'
    return 'off' if states and all(s == 'off' for s in states) else 'unknown'


def model_key(name):
    return name if ':' in name.rsplit('/', 1)[-1] else name + ':latest'


def settings_valid(value):
    return (isinstance(value, dict) and value.keys() == DEFAULTS.keys()
            and all(type(value[k]) is bool for k in ('enabled', 'allow_screen_on'))
            and isinstance(value['models'], list) and len(value['models']) <= 256
            and all(isinstance(m, str) and 0 < len(m) <= 200 for m in value['models'])
            and len(set(value['models'])) == len(value['models']))


def records(manager):
    """Use the latest completed speed measurement and latest test per ordered pair."""
    speeds, pairs = {}, {}
    for _, report in manager._saved_reports():
        cfg = report['configuration']
        if cfg.get('parallel'):
            key = tuple(cfg.get(k) for k in ('cpu_model', 'gpu_model', 'cpu_workload', 'gpu_workload'))
            if all(isinstance(v, str) for v in key) and report['state'] != 'cancelled':
                pairs.setdefault(key, report)
            continue
        if report['state'] != 'complete':
            continue
        rows = report.get('comparisons') or {}
        if cfg.get('model') and report.get('summary'):
            rows = {cfg['model']: {'speed': {**report, 'status': 'complete'}}}
        for name, row in rows.items():
            speed = row.get('speed') or {}
            if name in speeds or speed.get('status') != 'complete':
                continue
            rate = (speed.get('summary', {}).get('gpu') or {}).get('generation_tokens_per_second')
            if isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0:
                verified = [sample for sample in speed.get('samples', [])
                            if sample.get('mode') == 'gpu' and sample.get('verified')]
                if verified:
                    digests = {sample['placement']['digest'] for sample in verified
                               if (sample.get('placement') or {}).get('digest')}
                    speeds[name] = (rate, digests)
    return speeds, pairs


@dataclass(eq=False)
class Job:
    source: str
    model: str
    context: int
    workload: str
    requested: str = 'auto'
    submitted: float = field(default_factory=time.monotonic)
    device: str = ''
    wait_seconds: float = 0
    fallback: bool = False
    preparing: bool = False
    overlapped: bool = False
    retry_after: float = 0

    def public(self):
        return dict(source=self.source, model=self.model, workload=self.workload,
                    device=self.device or None, wait_seconds=round(self.wait_seconds if self.device
                    else time.monotonic() - self.submitted, 2))


class ProcessorScheduler:
    def __init__(self, registry, benchmarks, url):
        self.registry, self.benchmarks, self.url = registry, benchmarks, url
        self.base = url.rsplit('/api/', 1)[0]
        self.condition = threading.Condition()
        self.active = {}
        self.waiting = []
        self._settings = None
        self._report_id = None
        self._pairs = {}
        self._speeds = {}
        self._catalog_lock = threading.Lock()

    def settings(self):
        with self.condition:
            if self._settings is None:
                with self.registry.database() as db:
                    row = db.execute("SELECT value FROM metadata WHERE key='processor_mode'").fetchone()
                try:
                    saved = json.loads(row[0]) if row else None
                except ValueError:
                    saved = None
                # Keep unrestricted setups unrestricted. The old restricted mode now requires displays off.
                if (isinstance(saved, dict) and 'allow_screen_on' not in saved
                        and type(saved.get('screen_on_only')) is bool):
                    saved['allow_screen_on'] = not saved.pop('screen_on_only')
                self._settings = saved if settings_valid(saved) else dict(DEFAULTS)
            return self._settings

    def save(self, data, catalog):
        if not settings_valid(data) or set(data['models']) - {r['name'] for r in catalog if r['compatible']}:
            raise ValueError('Choose installed generation models and valid processor switches.')
        with self.condition:
            with self.registry.database() as db:
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('processor_mode',?)", (json.dumps(data),))
            self._settings = data
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return {'screen': screen_state(), 'active': {k: job.public() for k, job in self.active.items()},
                    'waiting': [job.public() for job in self.waiting]}

    def _reports(self):
        with self._catalog_lock:
            with self.benchmarks.lock:
                job = self.benchmarks.job or {}
                key = (job.get('id'), job.get('state'))
            if key != self._report_id:
                self._speeds, self._pairs = records(self.benchmarks)
                self._report_id = key
            return self._speeds, self._pairs

    def inventory(self):
        def fetch(path):
            response = requests.get(self.base + '/api/' + path, timeout=(1, 3))
            response.raise_for_status()
            return response.json()
        return {tag['name']: tag for tag in fetch('tags')['models']}, fetch('version')['version']

    @staticmethod
    def current(report, tags, version):
        return (report['state'] == 'complete' and report.get('ollama_version') == version
                and all(tags.get(m, {}).get('digest') and tags[m]['digest'] == report.get('digests', {}).get(m)
                        for m in (report['configuration']['cpu_model'], report['configuration']['gpu_model'])))

    def catalog(self, capabilities):
        tags, version = self.inventory()
        speeds, pairs = self._reports()
        rows = []
        for name, tag in tags.items():
            try:
                caps = capabilities(name)
            except RuntimeError:
                caps = set()
            speed, digests = speeds.get(name, (None, set()))
            tests = []
            for (cpu, gpu, first, second), report in pairs.items():
                if gpu != name:
                    continue
                result = report.get('parallel_result', {})
                tests.append(dict(cpu_model=cpu, cpu_workload=first, gpu_workload=second,
                                  current=self.current(report, tags, version), passed=result.get('passed', False),
                                  verified=result.get('verified', False),
                                  cpu_slowdown_percent=result.get('cpu_slowdown_percent'),
                                  total_saved_seconds=result.get('total_saved_seconds')))
            rows.append(dict(name=name, size=tag.get('size'), compatible='completion' in caps,
                             vision='vision' in caps, tests=tests,
                             gpu_tps=speed if not digests or digests == {tag.get('digest')} else None))
        return sorted(rows, key=lambda r: (-(r['gpu_tps'] or 0), r['name']))

    def _pair_allowed(self, cpu, gpu):
        prefs = self.settings()
        a, b = model_key(cpu.model), model_key(gpu.model)
        if (a == b or not prefs['enabled'] or b not in prefs['models']
                or (not prefs['allow_screen_on'] and screen_state() != 'off')):
            return False
        report = self._reports()[1].get((a, b, cpu.workload, gpu.workload))
        return bool(report and report.get('parallel_result', {}).get('passed'))

    def _fits(self, cpu, gpu):
        a, b = model_key(cpu.model), model_key(gpu.model)
        report = self._reports()[1].get((a, b, cpu.workload, gpu.workload))
        if not report:
            return False
        try:
            tags, version = self.inventory()
            return (self.current(report, tags, version) and tags[a]['digest'] != tags[b]['digest']
                    and can_share_model_memory([(cpu.model, cpu.context), (gpu.model, gpu.context)], self.url))
        except (requests.RequestException, KeyError, TypeError, ValueError, OSError):
            return False

    def _next(self):
        if len(self.active) >= 2 or any(j.preparing or j.source == 'title' for j in self.active.values()):
            return None
        for job in self.waiting:
            if not self.active:
                return job, 'gpu' if job.requested == 'gpu' else 'cpu'
            if job.retry_after > time.monotonic():
                continue
            if 'cpu' in self.active:
                if job.requested != 'cpu' and not job.fallback and self._pair_allowed(self.active['cpu'], job):
                    return job, 'gpu'
            elif job.requested != 'gpu' and self._pair_allowed(job, self.active['gpu']):
                return job, 'cpu'
        return None

    def _requeue(self, job):
        with self.condition:
            self.release(job)
            job.device, job.preparing = '', False
            self.waiting.append(job)
            self.waiting.sort(key=lambda item: item.submitted)

    def _prepare_gpu(self, job):
        # Check offload before any user prompt, tool call or streamed output.
        response = requests.post(self.base + '/api/generate', json={
            'model': job.model, 'stream': False, 'keep_alive': '5m',
            'options': {'num_gpu': 999, 'num_ctx': job.context}}, timeout=(3, 90))
        response.raise_for_status()
        with requests.Session() as session:
            observed = placement(session, self.base, job.model, 'gpu', job.context)
            if observed['gpu_allocation_fraction'] != 1:
                raise RuntimeError('Partial GPU offload.')

    def acquire(self, job, cancel=None, status=None):
        announced = False
        with self.condition:
            self.waiting.append(job)
        try:
            while True:
                with self.condition:
                    if cancel and cancel.is_set():
                        raise InterruptedError('generation cancelled')
                    choice = self._next()
                    if not choice or choice[0] is not job:
                        if not announced and status:
                            status('processor_queued', job.public())
                            announced = True
                        self.condition.wait(.25 if cancel else 1)
                        continue
                    self.waiting.remove(job)
                    job.device = choice[1]
                    job.preparing = bool(self.active)
                    self.active[job.device] = job
                    self.condition.notify_all()
                if job.preparing:
                    # Reserve both positions before I/O. Stop, snapshots and releases must
                    # remain responsive even when Ollama takes seconds to answer.
                    with self.condition:
                        cpu, gpu = self.active.get('cpu'), self.active.get('gpu')
                    fits = cpu and gpu and self._fits(cpu, gpu)
                    with self.condition:
                        if (not fits or len(self.active) != 2 or not self._pair_allowed(cpu, gpu)
                                or (cancel and cancel.is_set())):
                            job.retry_after = time.monotonic() + 2
                            self._requeue(job)
                            continue
                if job.device == 'gpu' and job.requested == 'auto':
                    try:
                        if status:
                            status('processor_loading', job.public())
                        self._prepare_gpu(job)
                    except (requests.RequestException, RuntimeError, KeyError, ValueError, TypeError):
                        LOG.warning('GPU placement unavailable for %s, waiting for CPU', job.model)
                        job.fallback = True
                        self._requeue(job)
                        announced = False
                        continue
                with self.condition:
                    if cancel and cancel.is_set():
                        raise InterruptedError('generation cancelled')
                    if job.preparing:
                        for active in self.active.values():
                            active.overlapped = True
                    job.preparing = False
                    job.wait_seconds = time.monotonic() - job.submitted
                    self.condition.notify_all()
                if status:
                    status('processor_assigned', job.public())
                LOG.info('Assigned %s', job.public())
                return job.device
        except BaseException:
            self.release(job)
            raise

    def resize(self, job, context):
        with self.condition:
            if context > job.context and len(self.active) > 1:
                if any(j.preparing for j in self.active.values()):
                    return False
                allocations = [(j.model, context if j is job else j.context) for j in self.active.values()]
                if not can_share_model_memory(allocations, self.url):
                    return False
            job.context = context
            return True

    def try_title(self, job):
        with self.condition:
            if self.active or self.waiting:
                return False
            job.device = job.requested
            self.active[job.device] = job
            return True

    def release(self, job):
        with self.condition:
            if job in self.waiting:
                self.waiting.remove(job)
            if self.active.get(job.device) is job:
                del self.active[job.device]
            self.condition.notify_all()
