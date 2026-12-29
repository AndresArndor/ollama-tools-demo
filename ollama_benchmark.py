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

OUTPUT_TAIL_CHARS = 64 * 1024


def model_output_writer(on_output, heading):
    """Label each generation and distinguish its thinking from answer text."""
    channel = None

    def write(kind, text):
        nonlocal channel
        if not on_output or not text:
            return
        prefix = ''
        if channel is None:
            prefix = f'\n\n{heading}\n'
        if kind != channel:
            prefix += ('\n' if channel else '') + f'{kind}\n'
            channel = kind
        on_output(prefix + text)

    return write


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
    timed = {(s['trial'], s['mode']): s['generation_tokens_per_second'] for s in samples
             if s.get('verified') and 'trial' in s and s.get('generation_tokens_per_second')}
    if timed:
        pairs = [(rate, timed[trial, 'gpu']) for (trial, mode), rate in timed.items()
                 if mode == 'cpu' and (trial, 'gpu') in timed]
        result['paired_runs'] = len(pairs)
        cpu = statistics.median(pair[0] for pair in pairs) if pairs else None
        gpu = statistics.median(pair[1] for pair in pairs) if pairs else None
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


def generate(session, url, model, mode, prompt, context, tokens, cancel, *, on_output=None, images=None):
    if cancel.is_set():
        raise BenchmarkCancelled()
    started_at = datetime.now().astimezone().isoformat()
    boot_clock = getattr(time, 'CLOCK_BOOTTIME', None)
    boot_start = time.clock_gettime(boot_clock) if boot_clock is not None else None
    started = time.monotonic(); first = None; final = None
    payload = {'model': model, 'raw': True, 'prompt': prompt, 'stream': True, 'think': False, 'keep_alive': '5m',
               'options': {'num_ctx': context, 'num_predict': tokens, 'temperature': 0, 'seed': 42,
                           'num_gpu': 0 if mode == 'cpu' else 999}}
    endpoint = url.rsplit('/api/', 1)[0] + '/api/generate'
    if images:
        endpoint = url
        payload.pop('raw')
        payload['messages'] = [{'role': 'user', 'content': payload.pop('prompt'), 'images': images}]
    with session.post(endpoint, json=payload, stream=True, timeout=(3, 180 if images else 90)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if cancel.is_set():
                raise BenchmarkCancelled()
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get('error'):
                raise RuntimeError(str(chunk['error']))
            if images:
                chunk['response'] = chunk.get('message', {}).get('content')
                chunk['thinking'] = chunk.get('message', {}).get('thinking')
            if on_output:
                on_output('Thinking', chunk.get('thinking'))
                on_output('Response', chunk.get('response'))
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
    wall_seconds = time.monotonic() - started
    suspended_seconds = (max(0, time.clock_gettime(boot_clock) - boot_start - wall_seconds)
                         if boot_start is not None else None)
    return {'generated_tokens': count, 'generation_seconds': duration / 1e9,
            'generation_tokens_per_second': throughput(count, duration),
            'prompt_tokens': final.get('prompt_eval_count'),
            'prompt_tokens_per_second': throughput(final.get('prompt_eval_count'), final.get('prompt_eval_duration')),
            'prompt_seconds': (final.get('prompt_eval_duration') or 0) / 1e9,
            'load_seconds': (final.get('load_duration') or 0) / 1e9,
            'first_token_seconds': first, 'wall_seconds': wall_seconds, 'started_at': started_at,
            'suspended_seconds': suspended_seconds}


def unload_benchmark_model(session, url, model):
    response = session.post(url.rsplit('/api/', 1)[0] + '/api/generate', json={
        'model': model, 'prompt': '', 'stream': False, 'keep_alive': 0,
    }, timeout=(3, 30))
    response.raise_for_status()


def wait_for_benchmark_memory(url, model, context, cancel, update):
    """Ollama can drop a runner from /api/ps before the OS reclaims its RAM."""
    deadline = time.monotonic() + 10
    waiting = False
    while True:
        if cancel.is_set():
            raise BenchmarkCancelled()
        check = check_context_memory(model, context, url)
        if check['allowed'] or time.monotonic() >= deadline:
            return check
        if check.get('model_max_context_tokens') and context > check['model_max_context_tokens']:
            return check
        if not waiting:
            update(f'Waiting for available RAM for {model}…')
            waiting = True
        if cancel.wait(0.5):
            raise BenchmarkCancelled()


def benchmark_memory_check(session, url, model, context, cancel, update):
    check = check_context_memory(model, context, url)
    if check['allowed'] or (check.get('model_max_context_tokens') and context > check['model_max_context_tokens']):
        return check
    # The benchmark has reserved Ollama access. A previously cached model
    # can otherwise prevent a new model from reaching its first request.
    response = session.get(url.rsplit('/api/', 1)[0] + '/api/ps', timeout=(3, 10))
    response.raise_for_status()
    names = {model, model + ':latest'}
    for entry in response.json().get('models', []):
        resident = entry.get('name') or entry.get('model')
        if not resident or resident in names:
            continue
        if cancel.is_set():
            raise BenchmarkCancelled()
        update(f'Releasing cached benchmark model {resident}…')
        unload_benchmark_model(session, url, resident)
    return wait_for_benchmark_memory(url, model, context, cancel, update)


def restore_automatic(session, url, model, context):
    if not check_context_memory(model, context, url)['allowed']:
        raise RuntimeError('The benchmark context no longer fits in memory.')
    base = url.rsplit('/api/', 1)[0]
    restored = session.post(base + '/api/generate', json={
        'model': model, 'prompt': '', 'stream': False, 'keep_alive': '5m',
        'options': {'num_ctx': context, 'num_gpu': -1},
    }, timeout=(3, 90))
    restored.raise_for_status()


def run_comparison(config, url, cancel, update, *, on_output=None):
    model, context, tokens, repeats = (config[k] for k in ('model', 'context_tokens', 'tokens', 'repeats'))
    report = {'configuration': config, 'samples': [], 'warmups': [], 'devices': vulkan_inventory(),
              'notes': ['Identical model, prompts, context, temperature, seed and output allowance in both modes.',
                        'Mode order alternates by trial. Warm-ups are excluded from the speed summary.',
                        'GPU placement is verified using Ollama allocation; activity/engine utilization is a separate measurement.',
                        'System load and thermal changes can affect results; short prefill measurements are noisy.']}
    base = url.rsplit('/api/', 1)[0]
    interrupted = set()

    def exclude_interrupted(row):
        if (row.get('suspended_seconds') or 0) >= 1:
            interrupted.add(row['trial'])
        for sample in report['samples']:
            if sample['trial'] in interrupted:
                sample.update(verified=False, excluded_reason='System suspended during this trial pair.')

    with requests.Session() as session:
        version = session.get(base + '/api/version', timeout=(3, 10)); version.raise_for_status()
        report['ollama_version'] = version.json().get('version')
        changed = False
        try:
            for trial in range(repeats):
                for mode in (('cpu', 'gpu') if trial % 2 == 0 else ('gpu', 'cpu')):
                    if cancel.is_set():
                        raise BenchmarkCancelled()
                    if mode in report.get('mode_errors', {}):
                        continue
                    try:
                        check = benchmark_memory_check(session, url, model, context, cancel, update)
                        if not check['allowed'] and changed and config.get('suite_owns_model'):
                            unload_benchmark_model(session, url, model)
                            check = wait_for_benchmark_memory(url, model, context, cancel, update)
                        if not check['allowed']:
                            raise RuntimeError(check['reason'])
                        update(f'Trial {trial + 1}/{repeats}: warming {mode.upper()}')
                        changed = True
                        heading = f'{model} · {mode.upper()} · Trial {trial + 1}'
                        warm_options = {'on_output': model_output_writer(on_output, f'{heading} warm-up')} if on_output else {}
                        warm = generate(session, url, model, mode, f'Warm-up {trial}. Count steadily: 1, 2, 3,', context, 8, cancel, **warm_options)
                        observed = placement(session, base, model, mode, context)
                        report['warmups'].append({'mode': mode, 'trial': trial + 1, **warm, 'placement': observed})
                        exclude_interrupted(report['warmups'][-1])
                        update(f'Trial {trial + 1}/{repeats}: measuring {mode.upper()}')
                        prompt = (f'Trial {trial + 1}. Write a numbered list of at least 100 short practical tips '
                                  'for organizing a workspace. Continue the list without a conclusion.\n1.')
                        sample_options = {'on_output': model_output_writer(on_output, heading)} if on_output else {}
                        sample = generate(session, url, model, mode, prompt, context, tokens, cancel, **sample_options)
                        observed = placement(session, base, model, mode, context)
                        report['samples'].append({'mode': mode, 'trial': trial + 1, 'verified': True,
                                                  'placement': observed, **sample})
                        exclude_interrupted(report['samples'][-1])
                        update(f'Trial {trial + 1}/{repeats}: {mode.upper()} recorded', deepcopy(report['samples']))
                    except BenchmarkCancelled:
                        raise
                    except (requests.RequestException, ValueError, RuntimeError) as exc:
                        if not config.get('continue_modes_on_error'):
                            raise
                        report.setdefault('mode_errors', {})[mode] = str(exc)[:300]
        finally:
            # Restore automatic GPU selection, including after cancellation in a
            # CPU leg. This is a load-only request, not a chat/model answer.
            if changed and not config.get('suite_owns_model'):
                update('Restoring automatic GPU selection…')
                try:
                    restore_automatic(session, url, model, context)
                except (requests.RequestException, RuntimeError):
                    report['notes'].append('Automatic GPU reload failed. The next normal chat request uses its own default placement.')
    if interrupted:
        report['notes'].append('Trial pairs interrupted by system suspend were excluded.')
    report['summary'] = summarize(report['samples'])
    return report


class BenchmarkManager:
    def __init__(self, directory=Path(__file__).parent / 'benchmark_results'):
        self.directory = directory
        self.lock = threading.Lock()
        self.job = None
        self.cancel = None
        self._retained_job = None
        self._retained_results = {}
        # Keep the latest result visible after a restart without restarting inference.
        for path, report in self._saved_reports():
            self.job = {'id': report['id'], 'state': report['state'],
                        'message': report.get('message', report['state']),
                        'configuration': report['configuration'], 'samples': report.get('samples', []),
                        'report': report, 'report_file': path.name}
            break
        checkpoint = self.directory / 'suite.checkpoint'
        try:
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding='utf-8'))
                final = self.directory / (uuid.UUID(saved['id']).hex + '.json')
                if not final.exists():
                    saved.update(state='interrupted', message='Benchmark interrupted. Resume to continue.')
                    self.job = {**saved, 'report': saved, 'samples': []}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def _saved_reports(self):
        try:
            candidates = sorted(self.directory.glob('*.json'),
                                key=lambda path: path.stat().st_mtime, reverse=True)
        except OSError:
            return
        for path in candidates:
            try:
                if path.stat().st_size > 4 * 1024 * 1024:
                    continue
                report = json.loads(path.read_text(encoding='utf-8'))
                if (uuid.UUID(report['id']).hex != path.stem
                        or report['state'] not in ('complete', 'cancelled', 'failed')
                        or not isinstance(report['configuration'], dict)):
                    continue
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            yield path, report

    def _previous_results(self, job):
        if self._retained_job != job['id']:
            retained = {}
            for _, report in self._saved_reports():
                if report['id'] == job['id'] or report['state'] != 'complete':
                    continue
                rows = report.get('comparisons')
                if not isinstance(rows, dict):
                    model, summary = report['configuration'].get('model'), report.get('summary')
                    if not isinstance(model, str) or not isinstance(summary, dict):
                        continue
                    rows = {model: {'speed': {'status': 'complete', 'summary': summary,
                                             'samples': report.get('samples', []),
                                             'warmups': report.get('warmups', [])}}}
                for model, row in rows.items():
                    if not isinstance(row, dict):
                        continue
                    for category, result in row.items():
                        if category in retained.get(model, {}):
                            continue
                        if not isinstance(result, dict) or result.get('status') != 'complete':
                            continue
                        if category == 'speed':
                            if not any(isinstance(measurement, dict) and measurement.get('runs', 0) > 0
                                       for mode, measurement in (result.get('summary') or {}).items()
                                       if mode in ('cpu', 'gpu')):
                                continue
                        elif not isinstance(result.get('score'), (int, float)):
                            continue
                        retained.setdefault(model, {})[category] = {
                            'result': result, 'report_id': report['id'],
                            'version': result.get('suite_version') or report.get('suite_version'),
                            'completed_at': report.get('completed_at'),
                        }
            self._retained_job = job['id']
            self._retained_results = retained

        report = job.get('report') or {}
        current = report.get('comparisons', job.get('comparisons', {}))
        if not current and report.get('summary') and job['configuration'].get('model'):
            current = {job['configuration']['model']: {'speed': {'status': job['state']}}}
        return {model: missing for model, row in self._retained_results.items()
                if (missing := {category: source for category, source in row.items()
                                if current.get(model, {}).get(category, {}).get('status')
                                in (None, 'skipped')})}

    def running(self):
        with self.lock:
            return bool(self.job and self.job['state'] == 'running')

    def snapshot(self, *, compact=False):
        with self.lock:
            if not self.job:
                return {'state': 'idle'}
            if compact and 'models' in self.job['configuration']:
                keys = ('id', 'state', 'message', 'configuration')
                return {**deepcopy({key: self.job[key] for key in keys}), 'compact': True}
            snapshot = deepcopy(self.job)
            if not compact:
                snapshot['previous_results'] = deepcopy(self._previous_results(self.job))
            return snapshot

    def start(self, config, url, *, retry_from=None, resume_from=None):
        with self.lock:
            if self.job and self.job['state'] == 'running':
                raise RuntimeError('A benchmark is already running.')
            baseline = None
            resume = None
            mixed_coverage = False
            if config.get('category'):
                report = (self.job or {}).get('report') or {}
                if not isinstance(report.get('comparisons'), dict):
                    report = next((saved for _, saved in self._saved_reports()
                                   if isinstance(saved.get('comparisons'), dict)), {})
                baseline = deepcopy(report.get('comparisons', {}))
                for row in baseline.values():
                    for result in row.values():
                        result.setdefault('suite_version', report.get('suite_version'))
                mixed_coverage = bool(baseline)
            if retry_from is not None:
                from benchmark_suites import VERSION
                report = self.job.get('report') if self.job and self.job['id'] == retry_from else None
                if (not report or report.get('suite_version') != VERSION or report.get('state') != 'complete'
                        or not isinstance(report.get('comparisons'), dict)
                        or any(config[key] != report['configuration'].get(key)
                               for key in ('context_tokens', 'tokens', 'repeats'))):
                    raise RuntimeError('The retry must use the latest completed suite and its settings.')
                baseline = deepcopy(report['comparisons'])
                coverage_changed = config.get('new_only', False) != report['configuration'].get('new_only', False)
                if coverage_changed and set(config['models']).intersection(baseline):
                    raise RuntimeError('Use the same case coverage when retrying models in the comparison.')
                mixed_coverage = bool(baseline and coverage_changed) or report.get('mixed_coverage', False)
            if resume_from is not None:
                from benchmark_suites import VERSION
                report = self.job.get('report') if self.job and self.job['id'] == resume_from else None
                if (not report or report.get('suite_version') != VERSION
                        or report.get('state') not in ('interrupted', 'cancelled', 'failed')
                        or config != report.get('configuration')
                        or not isinstance(report.get('comparisons'), dict)):
                    raise RuntimeError('Resume the latest interrupted suite with its original settings.')
                resume = deepcopy(report['comparisons'])
                mixed_coverage = report.get('mixed_coverage', False)
            cancel = threading.Event(); self.cancel = cancel
            job = {'id': uuid.uuid4().hex, 'state': 'running', 'configuration': dict(config), 'samples': [],
                   'model_output': '',
                   'message': 'Starting benchmark suite…' if 'models' in config else 'Starting CPU/GPU benchmark…', 'started_at': datetime.now().astimezone().isoformat()}
            if baseline is not None:
                job['comparisons'] = deepcopy(baseline)
            if resume is not None:
                job['comparisons'] = resume
            if mixed_coverage:
                job['mixed_coverage'] = True
            self.job = job
        def update(message, samples=None, *, comparisons=None):
            with self.lock:
                job['message'] = message
                if samples is not None:
                    job['samples'] = samples
                if comparisons is not None:
                    job['comparisons'] = comparisons
            if comparisons is not None and 'models' in config:
                from benchmark_suites import VERSION, QUALITY_OUTPUT_TOKENS
                try:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    path = self.directory / 'suite.checkpoint'
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(json.dumps({
                        'id': job['id'], 'configuration': config, 'comparisons': comparisons,
                        'suite_version': VERSION, 'quality_output_tokens': QUALITY_OUTPUT_TOKENS,
                        'mixed_coverage': mixed_coverage, 'started_at': job['started_at'],
                    }, ensure_ascii=False), encoding='utf-8')
                    temporary.replace(path)
                except OSError:
                    with self.lock:
                        job['checkpoint_warning'] = 'Unable to save benchmark progress to disk.'
        def append_output(text):
            with self.lock:
                job['model_output'] = (job.get('model_output', '') + text)[-OUTPUT_TAIL_CHARS:]

        def worker():
            state = 'complete'
            suite = 'models' in config
            try:
                if config.get('parallel'):
                    from parallel_benchmark import run_parallel
                    report = run_parallel(config, url, cancel, update)
                elif suite:
                    from benchmark_suites import run_suite
                    options = {'resume': resume} if resume is not None else {}
                    report = run_suite(config, url, cancel, update, baseline=baseline, on_output=append_output, **options)
                else:
                    report = run_comparison(config, url, cancel, update, on_output=append_output)
                message = 'Benchmark complete.'
            except BenchmarkCancelled:
                state, message = 'cancelled', 'Benchmark cancelled. Partial results are available.'
            except Exception as exc:
                state, message = 'failed', str(exc)
            if state != 'complete':
                if config.get('parallel'):
                    report = {'samples': job['samples']}
                elif suite:
                    from benchmark_suites import VERSION
                    report = {'suite_version': VERSION, 'comparisons': job.get('comparisons', {})}
                else:
                    report = {'samples': job['samples'], 'summary': summarize(job['samples'])}
                    report['summary']['gpu_speedup'] = None
            report.setdefault('configuration', dict(config))
            if retry_from is not None:
                report['retry_from'] = retry_from
            if resume_from is not None:
                report['resume_from'] = resume_from
            if mixed_coverage:
                report['mixed_coverage'] = True
            report.update(id=job['id'], state=state, message=message,
                          completed_at=datetime.now().astimezone().isoformat())
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / (job['id'] + '.json')
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
                temporary.replace(path)
                filename = path.name
                if suite:
                    try:
                        (self.directory / 'suite.checkpoint').unlink(missing_ok=True)
                    except OSError:
                        pass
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
