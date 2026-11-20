"""Controlled CPU/GPU comparisons, independent of chat history and tool routing."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import statistics
import threading
import time
import uuid

import requests
from context_memory import check_context_memory
from gpu_monitor import vulkan_inventory


class BenchmarkCancelled(Exception):
    pass


def throughput(count, nanoseconds):
    return count * 1_000_000_000 / nanoseconds if count and nanoseconds and nanoseconds > 0 else None


def summarize(samples):
    result = {}
    for mode in ('cpu', 'gpu'):
        rows = [s for s in samples if s['mode'] == mode and s.get('verified')]
        def median(key):
            values = [r[key] for r in rows if r.get(key) is not None]
            return round(statistics.median(values), 3) if values else None
        result[mode] = {'runs': len(rows), 'generation_tokens_per_second': median('generation_tokens_per_second'),
                        'prompt_tokens_per_second': median('prompt_tokens_per_second'),
                        'first_token_seconds': median('first_token_seconds'), 'wall_seconds': median('wall_seconds')}
    cpu, gpu = result['cpu']['generation_tokens_per_second'], result['gpu']['generation_tokens_per_second']
    result['gpu_speedup'] = round(gpu / cpu, 3) if cpu and gpu else None
    result['scope'] = 'Short text generation only; image processing and answer quality are not measured.'
    return result


def placement(session, base, model, mode, context=None):
    response = session.get(base + '/api/ps', timeout=(3, 10)); response.raise_for_status()
    names = {model, model + ':latest'}
    item = next((m for m in response.json().get('models', []) if m.get('name') in names or m.get('model') in names), None)
    if not item:
        raise RuntimeError('Could not verify the loaded model; no speed comparison will be claimed.')
    vram, size = int(item.get('size_vram') or 0), int(item.get('size') or 0)
    if context is not None and item.get('context_length') != context:
        raise RuntimeError('The requested context was not observed; the comparison would not be controlled.')
    if (mode == 'cpu' and vram != 0) or (mode == 'gpu' and vram <= 0):
        raise RuntimeError(f'{mode.upper()} placement was not observed. This Ollama build may not honor num_gpu; results are inconclusive.')
    return {'memory_bytes': size, 'gpu_memory_bytes': vram,
            'gpu_allocation_fraction': min(1, vram / size) if size else None,
            'context_tokens': item.get('context_length'), 'digest': item.get('digest')}


def generate(session, url, model, mode, prompt, context, tokens, cancel):
    if cancel.is_set():
        raise BenchmarkCancelled()
    started = time.monotonic(); first = None; final = None
    payload = {'model': model, 'raw': True, 'prompt': prompt, 'stream': True, 'think': False, 'keep_alive': '5m',
               'options': {'num_ctx': context, 'num_predict': tokens, 'temperature': 0, 'seed': 42,
                           'num_gpu': 0 if mode == 'cpu' else 999}}
    with session.post(url.rsplit('/api/', 1)[0] + '/api/generate', json=payload, stream=True, timeout=(3, 90)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if cancel.is_set():
                raise BenchmarkCancelled()
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get('error'):
                raise RuntimeError(str(chunk['error']))
            if first is None and (chunk.get('response') or chunk.get('thinking')):
                first = time.monotonic() - started
            if chunk.get('done'):
                final = chunk
    if not final:
        raise RuntimeError('Benchmark stream ended without final metrics.')
    count, duration = int(final.get('eval_count') or 0), int(final.get('eval_duration') or 0)
    if tokens >= 32 and count < 16:
        raise RuntimeError('The model stopped too early for a useful benchmark. No speedup will be claimed.')
    if not throughput(count, duration):
        raise RuntimeError('Ollama did not return usable token timing metrics.')
    return {'generated_tokens': count, 'generation_seconds': duration / 1e9,
            'generation_tokens_per_second': throughput(count, duration),
            'prompt_tokens': final.get('prompt_eval_count'),
            'prompt_tokens_per_second': throughput(final.get('prompt_eval_count'), final.get('prompt_eval_duration')),
            'prompt_seconds': (final.get('prompt_eval_duration') or 0) / 1e9,
            'load_seconds': (final.get('load_duration') or 0) / 1e9,
            'first_token_seconds': first, 'wall_seconds': time.monotonic() - started}


def run_comparison(config, url, cancel, update):
    model, context, tokens, repeats = (config[k] for k in ('model', 'context_tokens', 'tokens', 'repeats'))
    report = {'configuration': config, 'samples': [], 'warmups': [], 'devices': vulkan_inventory(),
              'notes': ['Identical model, prompts, context, temperature, seed and output allowance in both modes.',
                        'Mode order alternates by trial. Warm-ups are excluded from the speed summary.',
                        'GPU placement is verified using Ollama allocation; activity/engine utilization is a separate measurement.',
                        'System load and thermal changes can affect results; short prefill measurements are noisy.']}
    base = url.rsplit('/api/', 1)[0]
    with requests.Session() as session:
        version = session.get(base + '/api/version', timeout=(3, 10)); version.raise_for_status()
        report['ollama_version'] = version.json().get('version')
        changed = False
        try:
            for trial in range(repeats):
                for mode in (('cpu', 'gpu') if trial % 2 == 0 else ('gpu', 'cpu')):
                    if cancel.is_set():
                        raise BenchmarkCancelled()
                    check = check_context_memory(model, context, url)
                    if not check['allowed']:
                        raise RuntimeError(check['reason'])
                    update(f'Trial {trial + 1}/{repeats}: warming {mode.upper()}')
                    changed = True
                    warm = generate(session, url, model, mode, f'Warm-up {trial}. Count steadily: 1, 2, 3,', context, 8, cancel)
                    observed = placement(session, base, model, mode, context)
                    report['warmups'].append({'mode': mode, 'trial': trial + 1, **warm, 'placement': observed})
                    update(f'Trial {trial + 1}/{repeats}: measuring {mode.upper()}')
                    prompt = (f'Trial {trial + 1}. Write a numbered list of at least 100 short practical tips '
                              'for organizing a workspace. Continue the list without a conclusion.\n1.')
                    sample = generate(session, url, model, mode, prompt, context, tokens, cancel)
                    observed = placement(session, base, model, mode, context)
                    report['samples'].append({'mode': mode, 'trial': trial + 1, 'verified': True,
                                              'placement': observed, **sample})
                    update(f'Trial {trial + 1}/{repeats}: {mode.upper()} recorded', deepcopy(report['samples']))
        finally:
            # Restore automatic GPU selection, including after cancellation in a
            # CPU leg. This is a load-only request, not a chat/model answer.
            if changed:
                update('Restoring automatic GPU selection…')
                try:
                    restore_check = check_context_memory(model, context, url)
                    if not restore_check['allowed']:
                        raise RuntimeError(restore_check['reason'])
                    restored = session.post(base + '/api/generate', json={'model': model, 'prompt': '', 'stream': False,
                        'keep_alive': '5m', 'options': {'num_ctx': context, 'num_gpu': -1}}, timeout=(3, 90))
                    restored.raise_for_status()
                except (requests.RequestException, RuntimeError):
                    report['notes'].append('Automatic GPU reload failed. The next normal chat request uses its own default placement.')
    report['summary'] = summarize(report['samples'])
    return report


class BenchmarkManager:
    def __init__(self, directory=Path(__file__).parent / 'benchmark_results'):
        self.directory = directory
        self.lock = threading.Lock()
        self.job = None
        self.cancel = None
        # Keep the latest result visible in the dashboard after an ordinary app
        # restart. Never restore a running job or restart inference automatically.
        try:
            candidates = sorted(self.directory.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
        except OSError:
            candidates = []
        for path in candidates:
            try:
                if path.stat().st_size > 1024 * 1024:
                    continue
                report = json.loads(path.read_text(encoding='utf-8'))
                identifier = report['id']
                if uuid.UUID(identifier).hex != path.stem or report['state'] not in ('complete', 'cancelled', 'failed'):
                    continue
                self.job = {'id': identifier, 'state': report['state'], 'message': report.get('message', report['state']),
                            'configuration': report['configuration'], 'samples': report.get('samples', []),
                            'report': report, 'report_file': path.name}
                break
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue

    def running(self):
        with self.lock:
            return bool(self.job and self.job['state'] == 'running')

    def snapshot(self):
        with self.lock:
            return deepcopy(self.job) if self.job else {'state': 'idle'}

    def start(self, config, url):
        with self.lock:
            if self.job and self.job['state'] == 'running':
                raise RuntimeError('A benchmark is already running.')
            cancel = threading.Event(); self.cancel = cancel
            job = {'id': uuid.uuid4().hex, 'state': 'running', 'configuration': dict(config), 'samples': [],
                   'message': 'Starting CPU/GPU benchmark…', 'started_at': datetime.now().astimezone().isoformat()}
            self.job = job
        def update(message, samples=None):
            with self.lock:
                job['message'] = message
                if samples is not None:
                    job['samples'] = samples
        def worker():
            state = 'complete'
            try:
                report = run_comparison(config, url, cancel, update)
                message = 'Benchmark complete.'
            except BenchmarkCancelled:
                state, message = 'cancelled', 'Benchmark cancelled. Recorded partial results are not a complete comparison.'
                report = {'configuration': config, 'samples': job['samples'], 'summary': summarize(job['samples'])}
            except Exception as exc:
                state, message = 'failed', str(exc)
                report = {'configuration': config, 'samples': job['samples'], 'summary': summarize(job['samples'])}
            report.setdefault('configuration', dict(config))
            if state != 'complete':
                report['summary']['gpu_speedup'] = None
            report.update(id=job['id'], state=state, message=message,
                          completed_at=datetime.now().astimezone().isoformat())
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / (job['id'] + '.json')
                path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
                filename = path.name
            except OSError:
                filename = None
                message += ' Could not save the report file.'
            with self.lock:
                job.update(state=state, message=message, report=report, report_file=filename)
        threading.Thread(target=worker, daemon=True, name='ollama-benchmark').start()
        return self.snapshot()

    def stop(self, identifier):
        with self.lock:
            if not self.job or self.job['id'] != identifier or self.job['state'] != 'running':
                return False
            self.cancel.set()
            self.job['message'] = 'Stopping benchmark and restoring automatic GPU selection…'
            return True
