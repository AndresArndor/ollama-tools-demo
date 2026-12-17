"""Conservative host-RAM preflight for Ollama context allocations."""
from collections import OrderedDict
import threading

import requests
from context_runtime import memory_usage
from gpu_monitor import shared_gpu_memory

GIB = 1024 ** 3
FALLBACK_CONTEXT_TOKENS = 16384
MIN_CONTEXT_TOKENS = 2048


_METADATA = OrderedDict()
_METADATA_LOCK = threading.Lock()


def _read_model_metadata(base, model):
    show = requests.post(base + '/api/show', json={'model': model}, timeout=(1, 3))
    show.raise_for_status()
    info = show.json()['model_info']; arch = info['general.architecture']
    layers = int(info[arch + '.block_count'])
    kv_heads = info[arch + '.attention.head_count_kv']
    if isinstance(kv_heads, list):
        if len(kv_heads) != layers or any(type(heads) is not int or heads < 0 for heads in kv_heads):
            raise ValueError('Invalid per-layer KV head counts')
        # Budget like a dense model at the largest layer width. Hybrid models
        # report zero for recurrent layers, which still consume runtime memory.
        heads = max(kv_heads, default=0)
    else:
        heads = int(kv_heads)
    key = int(info.get(arch + '.attention.key_length') or
              int(info[arch + '.embedding_length']) // int(info[arch + '.attention.head_count']))
    value = int(info.get(arch + '.attention.value_length', key))
    model_max = int(info.get(arch + '.context_length') or
                    info.get('general.context_length') or FALLBACK_CONTEXT_TOKENS)
    kv_per_token = layers * heads * (key + value) * 2  # FP16 K/V estimate.
    if min(layers, heads, key, value, model_max, kv_per_token) <= 0:
        raise ValueError('Missing model architecture data')
    return model_max, kv_per_token


def _model_metadata(base, model, names):
    tags = requests.get(base + '/api/tags', timeout=(1, 3))
    tags.raise_for_status()
    tag = next(m for m in tags.json()['models'] if m.get('name') in names or m.get('model') in names)
    weights = int(tag['size'])
    if weights <= 0:
        raise ValueError('Missing model weight size')
    digest = tag.get('digest')
    if not digest:
        return (*_read_model_metadata(base, model), weights)
    key = (base, digest)
    with _METADATA_LOCK:
        if key in _METADATA:
            _METADATA.move_to_end(key)
            return (*_METADATA[key], weights)
    values = _read_model_metadata(base, model)
    with _METADATA_LOCK:
        _METADATA[key] = values
        _METADATA.move_to_end(key)
        if len(_METADATA) > 64:
            _METADATA.popitem(last=False)
    return (*values, weights)


def context_memory_plan(model, ollama_url):
    """Calculate the model maximum and largest currently RAM-safe context."""
    memory = memory_usage()
    available, total = memory['free_bytes'], memory['total_bytes']
    base = ollama_url.rsplit('/api/', 1)[0]
    names = {model, model + ':latest'}
    try:
        # Keep residency live. Key architecture data by the current model tag digest.
        loaded = requests.get(base + '/api/ps', timeout=(1, 3)); loaded.raise_for_status()
        entries = [m for m in loaded.json()['models'] if m.get('name') in names or m.get('model') in names]
        model_max, kv_per_token, weights = _model_metadata(base, model, names)
        resident_contexts = {}
        for entry in entries:
            limit = entry.get('context_length')
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
                device = 'gpu' if entry.get('size_vram', 0) else 'cpu'
                resident_contexts.setdefault(device, []).append(limit)
        shared = shared_gpu_memory() if any(m.get('size_vram', 0) for m in entries) else None
        # Integrated GPU VRAM is system RAM. Count the existing allocation once,
        # not as both extra RAM and separate VRAM; never bypass the RAM guard.
        reclaim = sum(max(0, int(m.get('size', 0)) - (0 if shared is True else int(m.get('size_vram', 0))))
                      for m in entries)
        if available is None or total is None:
            raise ValueError('Missing memory or architecture data')
        # The tag size is the best unloaded-model estimate available. Allow a
        # modest amount for runtime expansion, and use a separate workspace for
        # inference. Keep the OS reserve independent but do not make both margins
        # two GiB: that previously withheld roughly four GiB and rejected an 8B
        # model even with almost ten GiB of MemAvailable.
        observed_allocation = max((int(m.get('size', 0)) for m in entries), default=0)
        model_ram = max(int(weights * 1.1), observed_allocation)
        workspace = 1 * GIB
        reserve = max(1 * GIB, int(total * .05))
        budget = min(total, available + reclaim) - reserve
        safe_tokens = int((budget - model_ram - workspace) // kv_per_token)
        safe_tokens = max(0, min(model_max, safe_tokens))
        useful = (safe_tokens // 1024) * 1024
        if safe_tokens >= model_max:
            useful = model_max
        useful = max(MIN_CONTEXT_TOKENS, useful) if safe_tokens >= MIN_CONTEXT_TOKENS else 0
        return {'estimated': True, 'model_max_context_tokens': model_max,
                'ram_safe_context_tokens': safe_tokens, 'useful_context_tokens': useful,
                'shared_gpu_memory': shared, 'kv_bytes_per_token': kv_per_token,
                'resident_contexts': resident_contexts,
                'budget_bytes': max(0, budget),
                'reclaimable_model_bytes': reclaim,
                'available_bytes': available, 'reserve_bytes': reserve,
                'model_ram_bytes': model_ram, 'workspace_bytes': workspace,
                'reason': (('Shared CPU/GPU RAM. ' if shared is True else '') +
                           f'Model maximum: {model_max:,} tokens; RAM-safe estimate: {safe_tokens:,}; '
                           f'useful limit: {useful:,}. Budget after system reserve: {max(0,budget)/GIB:.1f} GiB.')}
    except (requests.RequestException, KeyError, ValueError, TypeError, StopIteration):
        return {'estimated': True, 'model_max_context_tokens': None,
                'ram_safe_context_tokens': FALLBACK_CONTEXT_TOKENS,
                'useful_context_tokens': FALLBACK_CONTEXT_TOKENS,
                'reason': 'Cannot verify model/RAM requirements; using the conservative 16,384-token limit.'}


def check_context_memory(model, context_tokens, ollama_url):
    plan = context_memory_plan(model, ollama_url)
    useful = int(plan.get('useful_context_tokens') or 0)
    maximum = plan.get('model_max_context_tokens')
    kv = int(plan.get('kv_bytes_per_token') or 0) * context_tokens
    needed = int(plan.get('model_ram_bytes') or 0) + kv + int(plan.get('workspace_bytes') or 0)
    allowed = context_tokens >= MIN_CONTEXT_TOKENS and context_tokens <= useful
    suggested = useful if 0 < useful < context_tokens else None
    if not useful:
        reason = (plan['reason'] + f' Even the minimum context of {MIN_CONTEXT_TOKENS:,} tokens exceeds '
                  'the current RAM estimate. Choose a smaller model or free memory and try again.')
    elif not allowed:
        if maximum and context_tokens > maximum:
            reason = f'The model supports at most {maximum:,} context tokens.'
        elif context_tokens < MIN_CONTEXT_TOKENS:
            reason = f'The minimum supported context is {MIN_CONTEXT_TOKENS:,} tokens.'
            suggested = MIN_CONTEXT_TOKENS
        else:
            reason = plan['reason'] + ' The requested context is likely to exhaust RAM.'
        if suggested:
            reason += f' Use {suggested:,} tokens.'
    else:
        reason = plan['reason'] + ' Memory check passed.'
    return {**plan, 'allowed': allowed, 'context_tokens': context_tokens,
            'estimated_ram_bytes': needed or None, 'kv_bytes': kv or None,
            'suggested_context_tokens': suggested,
            'reason': reason}


def can_share_model_memory(allocations, ollama_url):
    """Admit overlapping requests only when both model allocations fit."""
    plans = [check_context_memory(model, context, ollama_url) for model, context in allocations]
    if any(not plan['allowed'] or not plan['estimated_ram_bytes'] for plan in plans):
        return False
    available = min(plan['available_bytes'] for plan in plans)
    reserve = max(plan['reserve_bytes'] for plan in plans)
    # Sample MemAvailable before crediting any resident allocation. Credit only
    # these models, since Ollama might need other resident allocations too.
    needed = sum(max(0, plan['estimated_ram_bytes'] - plan['reclaimable_model_bytes'])
                 for plan in plans)
    return needed + reserve <= available
