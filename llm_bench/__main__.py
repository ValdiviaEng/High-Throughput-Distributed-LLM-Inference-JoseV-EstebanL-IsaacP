import argparse
import json
import os
import tomllib
from pathlib import Path

from .workload import create_manifest


def load_config(path):
    with open(path, "rb") as handle:
        cfg = tomllib.load(handle)
    if os.environ.get("MODEL_DIR"):
        cfg["model"]["path"] = os.environ["MODEL_DIR"]
    w, m = cfg["workload"], cfg["model"]
    for key in ("input_tokens", "output_tokens", "requests", "repeats", "weak_requests",
                "weak_concurrency", "warmup_concurrency", "warmup_requests"):
        if key in w and (type(w[key]) is not int or w[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if type(w.get("weak", True)) is not bool:
        raise ValueError("weak must be a boolean")
    if w["input_tokens"] + w["output_tokens"] > m["max_model_len"]:
        raise ValueError("workload exceeds model context")
    for key in ("tp", "concurrency"):
        values = w[key]
        if (not values or any(type(v) is not int or v < 1 for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{key} must contain distinct positive integers")
    return cfg


def plan(cfg):
    w = cfg["workload"]
    weak_requests = w.get("weak_requests", w["requests"])
    weak_concurrency = w.get("weak_concurrency", 4)
    cells = []
    for tp in w["tp"]:
        for repeat in range(1, w["repeats"] + 1):
            for concurrency in w["concurrency"]:
                cells.append({"tp": tp, "repeat": repeat, "concurrency": concurrency,
                              "requests": w["requests"], "comparison": "strong"})
            if w.get("weak", True) and (tp != 1 or weak_requests != w["requests"]
                                        or weak_concurrency not in w["concurrency"]):
                cells.append({"tp": tp, "repeat": repeat, "concurrency": weak_concurrency * tp,
                              "requests": weak_requests * tp, "comparison": "weak"})
    return cells


def main():
    parser = argparse.ArgumentParser(prog="python -m llm_bench")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--config", required=True)
    m.add_argument("--output", required=True)
    m.add_argument("--count", type=int, required=True)
    m.add_argument("--seed", type=int, required=True)
    m.add_argument("--shared-prefix-tokens", type=int, default=0,
                   help="generate prompts sharing this many initial token IDs")
    m.add_argument("--prefix-seed", type=int, help="seed for shared prefix; required for shared-prefix mode")
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--manifest", required=True)
    r.add_argument("--warmup-manifest", required=True)
    r.add_argument("--url", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--tp", type=int, required=True)
    r.add_argument("--concurrency", type=int, required=True)
    r.add_argument("--count", type=int, required=True)
    r.add_argument("--repeat", type=int, required=True)
    r.add_argument("--scope", choices=("smoke", "pilot", "final"), required=True)
    r2 = sub.add_parser("run-replicas", help="experimental two-server runner")
    r2.add_argument("--config", required=True)
    r2.add_argument("--manifest", required=True)
    r2.add_argument("--warmup-manifest", required=True)
    r2.add_argument("--urls", nargs=2, required=True)
    r2.add_argument("--output", required=True)
    r2.add_argument("--concurrency", type=int, required=True)
    r2.add_argument("--count", type=int, required=True)
    r2.add_argument("--repeat", type=int, required=True)
    r2.add_argument("--scope", choices=("smoke", "pilot", "final"), required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--results", required=True)
    a.add_argument("--campaign")
    a.add_argument("--output", required=True)
    a.add_argument("--same-node", action="store_true",
                   help="only pair runs with matching recorded node and warmup provenance")
    placement = sub.add_parser("verify-placement", help="check raw TP=2/4 rank/PID/PCI/UUID evidence")
    placement.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "analyse":
        from .analysis import analyse_tree
        print(json.dumps(analyse_tree(args.results, args.output, args.campaign, same_node=args.same_node), indent=2))
        return
    if args.command == "verify-placement":
        from .placement import verify
        print(json.dumps({"run": str(args.run), "rank_placement": verify(args.run)}, indent=2))
        return
    cfg = load_config(args.config)
    if args.command == "plan":
        print(json.dumps(plan(cfg), indent=2))
    elif args.command == "manifest":
        print(create_manifest(cfg, args.output, args.count, args.seed,
                              args.shared_prefix_tokens, args.prefix_seed))
    elif args.command == "run":
        import asyncio
        from .campaign import run_cell
        raise SystemExit(asyncio.run(run_cell(cfg, args)))
    else:
        import asyncio
        from .replica_campaign import run_replica_cell
        raise SystemExit(asyncio.run(run_replica_cell(cfg, args)))


if __name__ == "__main__":
    main()
