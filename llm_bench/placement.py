"""Check NCCL rank, PID, GPU UUID and PCI evidence for one TP attempt."""

import csv
import json
import re


def pci_number(value):
    domain, bus, devfn = value.strip().split(":")
    dev, function = devfn.split(".")
    return (int(domain, 16) << 20) | (int(bus, 16) << 12) | (int(dev, 16) << 4) | int(function, 16)


def verify(run):
    status = json.loads((run / "cell/status.json").read_text())
    tp = status["tp"]
    if type(tp) is not int or tp not in (2, 4):
        raise ValueError("this verifier supports TP=2 or TP=4")
    log = (run / "server.log").read_text(errors="replace")
    matches = re.findall(
        r"^[^:\n]+:(\d+):\d+ \[\d+\] NCCL INFO ncclCommInitRank "
        rf"comm 0x[0-9a-f]+ rank (\d+) nranks {tp} cudaDev (\d+) nvmlDev \d+ "
        r"busId ([0-9a-f]+) commId (0x[0-9a-f]+) - Init START", log, re.M | re.I)
    if (len(matches) != tp or {int(x[1]) for x in matches} != set(range(tp))
            or len({x[0] for x in matches}) != tp or len({x[4] for x in matches}) != 1):
        raise ValueError("missing or ambiguous NCCL rank initialization")
    devices = {}
    for line in (run / "environment.txt").read_text().splitlines():
        match = re.fullmatch(r"\s*\d+,\s*(GPU-[\da-f-]+),\s*([\da-fA-F:.]+)\s*", line)
        if match:
            devices[match[1]] = pci_number(match[2])
    with (run / "gpu-processes.csv").open(newline="") as handle:
        rows = list(csv.reader(handle, skipinitialspace=True))
    processes = {}
    for row in rows:
        if len(row) != 2:
            raise ValueError("invalid GPU process snapshot")
        processes.setdefault(row[0].strip(), []).append(row[1].strip())
    if len(devices) != tp or len(processes) != tp:
        raise ValueError("GPU inventory or process scope contains unexpected devices/processes")
    result = []
    for pid, rank, cuda, bus, comm in matches:
        uuids = processes.get(pid, [])
        if len(uuids) != 1 or uuids[0] not in devices or devices[uuids[0]] != int(bus, 16):
            raise ValueError(f"NCCL/PID/UUID/PCI mismatch for rank {rank}")
        if not re.search(rf"rank {rank} in world size {tp} .* TP rank {rank}\b", log):
            raise ValueError(f"TP rank {rank} log missing")
        result.append({"rank": int(rank), "pid": int(pid), "cuda_device": int(cuda),
                       "uuid": uuids[0], "nccl_bus_hex": bus, "communicator": comm})
    if len({r["uuid"] for r in result}) != tp:
        raise ValueError("ranks do not map to distinct GPUs")
    return sorted(result, key=lambda x: x["rank"])
