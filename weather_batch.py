"""Fetch independent, validated weather calls concurrently, preserving transcript order."""
from concurrent.futures import ThreadPoolExecutor, wait
import json
import time


def signature(arguments):
    return 'weather_forecast:' + json.dumps(arguments, sort_keys=True, ensure_ascii=False)


def fetch_weather_batch(calls, execute, schema, validate, prepare, cached, cancel_event=None):
    jobs = {}
    for call in calls:
        try:
            function = call['function']
            if function['name'] != 'weather_forecast':
                continue
            args = function.get('arguments') or {}
            if isinstance(args, str):
                args = json.loads(args)
            validate(schema, args)
            args = prepare(args)
            key = signature(args)
            if key not in cached and key not in jobs and len(jobs) < 8:
                jobs[key] = args
        except (AttributeError, KeyError, TypeError, ValueError):
            continue  # Normal dispatcher reports invalid calls.
    if not jobs:
        return {}

    def fetch(args):
        started = time.monotonic()
        try:
            return execute(**args), None, time.monotonic() - started
        except Exception as exc:
            return None, exc, time.monotonic() - started

    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix='weather')
    futures = {key: pool.submit(fetch, args) for key, args in jobs.items()}
    try:
        pending = set(futures.values())
        while pending:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError('generation cancelled')
            _, pending = wait(pending, timeout=0.1)
        return {key: future.result() for key, future in futures.items()}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
