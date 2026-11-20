"""Conservative host-RAM preflight for Ollama context allocations."""
import requests
from context_runtime import memory_usage
from gpu_monitor import shared_gpu_memory

GIB = 1024 ** 3


def check_context_memory(model, context_tokens, ollama_url):
    memory = memory_usage()
    available, total = memory['free_bytes'], memory['total_bytes']
    base = ollama_url.rsplit('/api/', 1)[0]
    try:
        show = requests.post(base + '/api/show', json={'model': model}, timeout=(1, 3))
        show.raise_for_status()
        info = show.json()['model_info']; arch = info['general.architecture']
        layers = int(info[arch + '.block_count'])
        heads = int(info[arch + '.attention.head_count_kv'])
        key = int(info.get(arch + '.attention.key_length') or
                  int(info[arch + '.embedding_length']) // int(info[arch + '.attention.head_count']))
        value = int(info.get(arch + '.attention.value_length', key))
        kv = layers * heads * (key + value) * 2 * context_tokens  # FP16 K/V estimate.
        tags = requests.get(base + '/api/tags', timeout=(1, 3)); tags.raise_for_status()
        models = tags.json()['models']
        names = {model, model + ':latest'}
        weights = next(int(m['size']) for m in models if m.get('name') in names or m.get('model') in names)
        loaded = requests.get(base + '/api/ps', timeout=(1, 3)); loaded.raise_for_status()
        entries = [m for m in loaded.json()['models'] if m.get('name') in names or m.get('model') in names]
        shared = shared_gpu_memory() if any(m.get('size_vram', 0) for m in entries) else None
        # Integrated GPU VRAM is system RAM. Count the existing allocation once,
        # not as both extra RAM and separate VRAM; never bypass the RAM guard.
        reclaim = sum(max(0, int(m.get('size', 0)) - (0 if shared is True else int(m.get('size_vram', 0))))
                      for m in entries)
        if available is None or total is None or min(layers, heads, key, value, weights) <= 0:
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
        needed = model_ram + kv + workspace
        budget = min(total, available + reclaim) - reserve
        allowed = needed <= budget
        smaller = [n for n in (16384, 8192, 4096, 2048) if n < context_tokens
                   and model_ram + kv * n / context_tokens + workspace <= budget]
        return {'allowed': allowed, 'estimated': True, 'context_tokens': context_tokens,
                'shared_gpu_memory': shared, 'estimated_ram_bytes': needed, 'kv_bytes': kv, 'budget_bytes': max(0, budget),
                'available_bytes': available, 'reserve_bytes': reserve,
                'model_ram_bytes': model_ram, 'workspace_bytes': workspace,
                'suggested_context_tokens': smaller[0] if smaller else None,
                'reason': (('Shared CPU/GPU RAM. ' if shared is True else '') + f'Estimated model/context RAM: {needed/GIB:.1f} GiB; '
                           f'budget after system reserve: {max(0,budget)/GIB:.1f} GiB. '
                           + ('Memory check passed.' if allowed else
                              'This context is likely to exhaust RAM. Use a smaller context or model.'))}
    except (requests.RequestException, KeyError, ValueError, TypeError, StopIteration):
        return {'allowed': context_tokens <= 16384, 'estimated': True,
                'reason': 'Cannot verify RAM requirements for this model. Use a context of 16,384 tokens or less, or retry when Ollama is available.'}
