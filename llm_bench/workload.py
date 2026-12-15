"""Build repeatable token-id workloads using a staged tokenizer."""

import hashlib
import json
import random
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def generate(vocabulary, special_ids, count, length, seed):
    allowed = sorted(set(vocabulary) - set(special_ids))
    if not allowed or count < 1 or length < 1:
        raise ValueError("empty vocabulary or invalid workload dimensions")
    rng = random.Random(seed)
    seen = set()
    rows = []
    for i in range(count):
        ids = [rng.choice(allowed) for _ in range(length)]
        key = digest(ids)
        if key in seen:
            raise ValueError("duplicate prompt; choose a larger vocabulary or length")
        seen.add(key)
        rows.append({"request_id": i, "prompt_ids": ids, "prompt_hash": key})
    return rows


def generate_shared_prefix(vocabulary, special_ids, count, length, prefix_length, seed, prefix_seed):
    allowed = sorted(set(vocabulary) - set(special_ids))
    if not allowed or not 0 < prefix_length < length:
        raise ValueError("shared prefix must leave a nonempty suffix and vocabulary")
    rng = random.Random(prefix_seed)
    prefix = [rng.choice(allowed) for _ in range(prefix_length)]
    suffixes = generate(allowed, [], count, length - prefix_length, seed)
    rows = []
    for row in suffixes:
        ids = prefix + row["prompt_ids"]
        rows.append({"request_id": row["request_id"], "prompt_ids": ids, "prompt_hash": digest(ids)})
    return prefix, rows


def create_manifest(config, output, count, seed, shared_prefix_tokens=0, prefix_seed=None):
    from transformers import AutoTokenizer

    model_path = config["model"]["path"]
    if not model_path or not Path(model_path).is_dir():
        raise ValueError("model.path must be an existing, pinned local snapshot")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    snapshot = Path(model_path).resolve()
    if snapshot.parent.name != "snapshots" or len(snapshot.name) != 40:
        raise ValueError("model.path must resolve to an immutable 40-character snapshot revision")
    vocab = tokenizer.get_vocab()
    if shared_prefix_tokens:
        if prefix_seed is None:
            raise ValueError("shared-prefix workloads require an explicit prefix seed")
        prefix, rows = generate_shared_prefix(
            vocab.values(), tokenizer.all_special_ids, count, config["workload"]["input_tokens"],
            shared_prefix_tokens, seed, prefix_seed)
    else:
        if prefix_seed is not None:
            raise ValueError("prefix seed requires a shared-prefix workload")
        rows = generate(vocab.values(), tokenizer.all_special_ids, count,
                        config["workload"]["input_tokens"], seed)
    result = {
        "schema_version": 1,
        "model": config["model"]["name"],
        "revision": snapshot.name,
        "seed": seed,
        "input_tokens": config["workload"]["input_tokens"],
        "output_tokens": config["workload"]["output_tokens"],
        "rows": rows,
    }
    if shared_prefix_tokens:
        result["shared_prefix"] = {"length": shared_prefix_tokens, "seed": prefix_seed,
                                   "prefix_hash": digest(prefix)}
    result["manifest_hash"] = digest(result)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)
        handle.write("\n")
    return result["manifest_hash"]


def read_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = data.pop("manifest_hash")
    actual = digest(data)
    data["manifest_hash"] = expected
    if actual != expected:
        raise ValueError("manifest hash mismatch")
    if any(digest(row["prompt_ids"]) != row["prompt_hash"] for row in data["rows"]):
        raise ValueError("prompt hash mismatch")
    if len({row["request_id"] for row in data["rows"]}) != len(data["rows"]):
        raise ValueError("duplicate request ID")
    if len({row["prompt_hash"] for row in data["rows"]}) != len(data["rows"]):
        raise ValueError("duplicate prompt")
    if any(len(row["prompt_ids"]) != data["input_tokens"] for row in data["rows"]):
        raise ValueError("manifest prompt length mismatch")
    if "shared_prefix" in data:
        profile = data["shared_prefix"]
        length = profile.get("length")
        if (type(length) is not int or not 0 < length < data["input_tokens"]
                or not data["rows"]
                or any(digest(row["prompt_ids"][:length]) != profile.get("prefix_hash")
                       for row in data["rows"])):
            raise ValueError("invalid shared-prefix manifest")
    return data
