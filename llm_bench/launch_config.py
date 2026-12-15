"""Validate the server options exposed by the Iris launchers."""

from pathlib import Path


def launch_options(model, model_path):
    """Return (max_num_batched_tokens, prefix-cache flag, max_num_seqs)."""
    configured = model.get("path") or model_path
    if not model_path or Path(configured).resolve() != Path(model_path).resolve():
        raise ValueError("model path mismatch")
    fixed = {"alias": "bench-model", "max_model_len": 2048, "dtype": "half",
             "gpu_memory_utilization": 0.85}
    if any(model.get(key) != value for key, value in fixed.items()):
        raise ValueError("launcher flags differ from config")
    seqs = model.get("max_num_seqs")
    batched = model.get("max_num_batched_tokens")
    enabled = model.get("enable_prefix_caching", False)
    if type(seqs) is not int or not 1 <= seqs <= 1024:
        raise ValueError("max_num_seqs must be an integer from 1 to 1024")
    if type(batched) is not int or batched < model["max_model_len"]:
        raise ValueError("max_num_batched_tokens must cover max_model_len with the unchunked prefill setup")
    if type(enabled) is not bool:
        raise ValueError("enable_prefix_caching must be a boolean")
    return batched, "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching", seqs
