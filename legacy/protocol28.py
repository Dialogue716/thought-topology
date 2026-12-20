"""Reconstruct AC28 request order and settings without running a solver.

AC28 reuses both recorded A responses for each AC27R family, one per round.
Call protocol.user with the corresponding original A text to render BF.
That quotation is unavailable in the compact release.
"""
import hashlib
import json

from dataset import read
from protocol import CAP, ENGINE, EOS, MODEL, REVISION, need, spec_for

SHORT, LONG, BUDGET = 1536, 2048, 3072
CELLS = (("B0", SHORT), ("B0", LONG), ("BF", SHORT), ("BF", LONG))
ORDER_SHA256 = "02bd966a3fe01292aa9af17bc40d73f7b4f471cab0978dc06c5a640a0508f1d7"


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def key(*parts):
    # The string is part of the original seed derivation.
    return digest(["AC28-proposed-v1", *parts])


def request(event):
    """The historical B sampling specification with the scheduled cap."""
    need((event["role"], event["cap"]) in CELLS, "unknown AC28 condition")
    return dict(spec_for(event), max_tokens=event["cap"])


def settings():
    base = request(dict(role="B0", cap=SHORT, seed=0))
    shared = {k: v for k, v in base.items() if k not in ("max_tokens", "seed")}
    return dict(model=MODEL, revision=REVISION, engine=ENGINE, eos=EOS, sampling=shared,
                execution="serial", device="NVIDIA L4", vllm="0.10.2", sessions=1,
                reference="AC27R", order_sha256=ORDER_SHA256)


def schedule():
    """Return ordered jobs, source tasks and paired AC27R records."""
    panel, _, triples = read(27)
    tasks = panel["tasks"]
    need(CAP == SHORT and len({t["source"] for t in tasks}) == 16, "reference panel")
    used = {e["seed"] for v in (25, 26, 27) for e in read(v)[0]["events"]}
    group = {}
    for near in (False, True):
        ids = [t["i"] for t in tasks if t["near"] is near]
        need(len(ids) == 8, "stratum size")
        for rank, i in enumerate(sorted(ids, key=lambda j: key("block", j))):
            group[i] = rank % 4

    jobs = []
    for fold in (0, 1):
        order = sorted(group, key=lambda i: key("order", fold, i))
        for block, i in enumerate(order):
            old = triples[i, fold]
            a = old["A"]
            need(a["hit"] == 1 and a["finish"] == "stop", "shared A result")
            need(min(LONG, BUDGET - a["output_tokens"]) == LONG, "long cap changed")
            seed = int(key("B", i, fold)[:8], 16) & 0x7fffffff
            need(seed not in used, "reused B seed")
            used.add(seed)
            # Balance positions and ordered neighbours within each stratum.
            cells = [(group[i] + offset) % 4 for offset in (0, 1, 3, 2)]
            if fold:
                cells.reverse()
            for slot, cell in enumerate(cells):
                role, cap = CELLS[cell]
                jobs.append(dict(index=len(jobs), family=i, round=fold, block=block,
                                 slot=slot, source_A_index=a["index"],
                                 source_prompt_index=old[role]["index"],
                                 role=role, cap=cap, seed=seed, cell=cell))
    need(len(jobs) == 128 and digest(jobs) == ORDER_SHA256, "AC28 schedule digest")
    return jobs, tasks, triples
