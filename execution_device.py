"""Per-request Ollama placement, matching the benchmark controls."""


def gpu_layers(device="cpu"):
    if device not in ("cpu", "gpu"):
        raise ValueError("device must be cpu or gpu")
    return 0 if device == "cpu" else 999
