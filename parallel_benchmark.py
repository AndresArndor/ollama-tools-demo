"""Paired, placement-verified tests of two independent Ollama jobs."""
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import threading
import time

import requests

from context_memory import can_share_model_memory
from ollama_benchmark import (BenchmarkCancelled, generate, placement, unload_benchmark_model)
from system_metrics import counters_snapshot, memory_snapshot, temperatures


def configuration(body, installed, capabilities):
    models = [body.get(k + '_model') for k in ('cpu', 'gpu')]
    kinds = [body.get(k + '_workload') for k in ('cpu', 'gpu')]
    if (set(body) != {'parallel', 'cpu_model', 'gpu_model', 'cpu_workload', 'gpu_workload'}
            or body.get('parallel') is not True or any(not isinstance(m, str) or m not in installed for m in models)
            or models[0] == models[1]):
        raise ValueError('Choose two different installed models.')
    for model, kind in zip(models, kinds):
        caps = capabilities(model)
        if (kind not in ('text', 'vision') or 'completion' not in caps
                or (kind == 'vision' and 'vision' not in caps)):
            raise ValueError('Choose compatible text or vision models.')
    return dict(parallel=True, cpu_model=models[0], gpu_model=models[1],
                cpu_workload=kinds[0], gpu_workload=kinds[1],
                context_tokens=4096, tokens=96, repeats=3)


def telemetry():
    return {**memory_snapshot(), 'swap_io': counters_snapshot()['swap'], 'temperatures': temperatures()}


def summarize_pairs(samples):
    pairs = []
    for trial in range(1, 4):
        a, b = (next(row for row in samples if row['trial'] == trial and row['parallel'] == mode)
                for mode in (False, True))
        pairs.append({
            'trial': trial, 'cold': b['cold'],
            'cpu_slowdown_percent': round(100 * (b['first']['wall_seconds'] / a['first']['wall_seconds'] - 1), 6),
            'total_saved_seconds': a['seconds'] - b['seconds'],
            'overlap_seconds': b['overlap_seconds'],
            'comparable': all(a[key]['generated_tokens'] == b[key]['generated_tokens']
                              and not any(row[key]['suspended_seconds'] and row[key]['suspended_seconds'] > 1
                                          for row in (a, b)) for key in ('first', 'second')),
        })
    slowdown = median(p['cpu_slowdown_percent'] for p in pairs)
    saved = median(p['total_saved_seconds'] for p in pairs)
    valid = all(p['comparable'] and p['overlap_seconds'] > 0 for p in pairs)
    return dict(pairs=pairs, verified=valid, cpu_slowdown_percent=round(slowdown, 2),
                total_saved_seconds=round(saved, 2),
                passed=valid and all(p['cpu_slowdown_percent'] <= 10 and p['total_saved_seconds'] > 0
                                     for p in pairs))


def run_parallel(config, url, cancel, update):
    base = url.rsplit('/api/', 1)[0]
    models = [config[k + '_model'] for k in ('cpu', 'gpu')]
    kinds = [config[k + '_workload'] for k in ('cpu', 'gpu')]
    context = config['context_tokens']
    samples = []
    images = [base64.b64encode((Path(__file__).parent / 'benchmark_fixtures' / name).read_bytes()).decode()
              for name in ('hard-cross-table.png', 'diagram.png')]
    with requests.Session() as admin, ThreadPoolExecutor(max_workers=2) as pool:
        tags = admin.get(base + '/api/tags', timeout=5).json()['models']
        digests = {m['name']: m['digest'] for m in tags if m['name'] in models}
        if len(set(digests.values())) != 2:
            raise RuntimeError('Two distinct model digests are required.')
        version = admin.get(base + '/api/version', timeout=5).json()['version']

        def check(wait_for_release=False):
            # A successful unload can precede the runner actually freeing shared RAM.
            deadline = time.monotonic() + (10 if wait_for_release else 0)
            while not cancel.is_set():
                if can_share_model_memory([(m, context) for m in models], url):
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError('Cannot verify shared memory capacity for both models.')
                cancel.wait(.25)
            raise BenchmarkCancelled()

        def verify(i, mode):
            observed = placement(admin, base, models[i], mode, context)
            if (observed['digest'] != digests[models[i]] or
                    (mode == 'gpu' and observed['gpu_allocation_fraction'] != 1)):
                raise RuntimeError('Model changed or GPU offload was incomplete.')
            return observed

        def warm(i, mode):
            check()
            generate(admin, url, models[i], mode, 'Warm up. Count: 1, 2,', context, 4, cancel)
            verify(i, mode)

        def measure(i, mode, trial, ready):
            def output(_, text):
                if text:
                    ready.set()
            vision = kinds[i] == 'vision'
            prompt = (f'Frame {trial}. Inspect both images. Give a detailed numbered inventory of every '
                      'visible object, color, layout and text. Write at least 300 words.' if vision else
                      f'Trial {trial}, task {i}. List 100 practical organization tips. Continue without stopping.\n1.')
            with requests.Session() as session:
                start = time.monotonic()
                result = generate(session, url, models[i], mode, prompt, context, config['tokens'],
                                  cancel, on_output=output, images=images if vision else None)
                end = time.monotonic()
            return dict(result, start=start, end=end, mode=mode, model=models[i])

        def leg(trial, parallel):
            cold = trial == 1
            second_mode = 'gpu' if parallel else 'cpu'
            update(f'Trial {trial}/3 · {"CPU + GPU" if parallel else "sequential CPU"} · '
                   f'{"cold" if cold else "warm"} second model', list(samples))
            check(wait_for_release=True)
            unload_benchmark_model(admin, url, models[1])
            if kinds[0] == 'vision':
                # A text warm-up alone can leave the previous image prompt cached.
                # Start both CPU legs with a fresh runner and then warm its weights.
                unload_benchmark_model(admin, url, models[0])
            check(wait_for_release=True)
            warm(0, 'cpu')
            if not cold:
                warm(1, second_mode)
            check()
            before = telemetry()
            ready = threading.Event()
            first = pool.submit(measure, 0, 'cpu', trial, ready)
            while not ready.wait(.05):
                if first.done():
                    first.result()
                    raise RuntimeError('No first token from CPU.')
            arrival = time.monotonic()
            if not parallel:
                first.result()
            check()
            second = pool.submit(measure, 1, second_mode, trial, threading.Event())
            readings = [before]
            while not (first.done() and second.done()):
                if cancel.wait(.5):
                    raise BenchmarkCancelled()
                readings.append(telemetry())
            a, b = first.result(), second.result()
            a['placement'] = verify(0, 'cpu')
            b['placement'] = verify(1, second_mode)
            # Require actual simultaneous token generation, not just two open connections.
            overlap = min(a['end'], b['end']) - max(r['start'] + r['first_token_seconds'] for r in (a, b))
            readings.append(telemetry())
            samples.append(dict(trial=trial, parallel=parallel, cold=cold, first=a, second=b,
                                seconds=max(a['end'], b['end']) - a['start'],
                                second_response_seconds=b['end'] - arrival,
                                overlap_seconds=max(0, overlap), before=before, after=readings[-1],
                                peak_ram_bytes=max((r['used_bytes'] or 0 for r in readings)),
                                peak_temperature_c=max((t['celsius'] for r in readings
                                                        for t in r['temperatures']), default=None)))
            update(f'Trial {trial}/3 · measurement complete', list(samples))

        check()
        try:
            for trial in range(1, 4):
                for parallel in (False, True) if trial % 2 else (True, False):
                    leg(trial, parallel)
        finally:
            # Drain both requests before releasing the benchmark reservation or unloading.
            pool.shutdown(wait=True)
            for model in reversed(models):
                unload_benchmark_model(admin, url, model)
    return dict(samples=samples, digests=digests, ollama_version=version,
                parallel_result=summarize_pairs(samples))
