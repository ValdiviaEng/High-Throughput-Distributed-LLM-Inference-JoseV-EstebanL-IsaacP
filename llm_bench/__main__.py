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
    if w["input_tokens"] + w["output_tokens"] > m["max_model_len"]:
        raise ValueError("workload exceeds model context")
    if any(int(v) < 1 for v in (w["requests"], w["repeats"], *w["tp"], *w["concurrency"])):
        raise ValueError("positive request, repeat, TP, and concurrency required")
    return cfg


def plan(cfg):
    w = cfg["workload"]
    cells = []
    for tp in w["tp"]:
        for repeat in range(1, w["repeats"] + 1):
            for concurrency in w["concurrency"]:
                cells.append({"tp": tp, "repeat": repeat, "concurrency": concurrency,
                              "requests": w["requests"], "comparison": "strong"})
            if tp != 1:
                cells.append({"tp": tp, "repeat": repeat, "concurrency": 4 * tp,
                              "requests": w["requests"] * tp, "comparison": "weak"})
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
    a = sub.add_parser("analyse")
    a.add_argument("--results", required=True)
    a.add_argument("--campaign")
    a.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "analyse":
        from .analysis import analyse_tree
        print(json.dumps(analyse_tree(args.results, args.output, args.campaign), indent=2))
        return
    cfg = load_config(args.config)
    if args.command == "plan":
        print(json.dumps(plan(cfg), indent=2))
    elif args.command == "manifest":
        print(create_manifest(cfg, args.output, args.count, args.seed))
    else:
        import asyncio
        from .campaign import run_cell
        raise SystemExit(asyncio.run(run_cell(cfg, args)))


if __name__ == "__main__":
    main()
