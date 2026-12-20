"""Frozen AC31 serial triplets. No model, file, or network access."""
import hashlib
import json
import re

import protocol


ROLES = ("B0", "BL", "BF")
ORDER_SHA256 = "ee240f6e6f051acfc69a16893845e85bea3a8231c9a910f067bb1b2a623f2dec"
_NAMESPACE = "COMP4901B-AC31-v1"
_FINAL = re.compile(r"[ \t]*FINAL[ \t]*=[ \t]*(?:0|-?[1-9][0-9]{0,63})")
_MARK = re.compile(r"^\s*FINAL\s*=", re.IGNORECASE)


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _key(*parts):
    return _digest([_NAMESPACE, *parts])


def _rotate(order, n):
    return order[n:] + order[:n]


def _build():
    # Pair a cyclic and an anticyclic order for each of 15 families. Rotating
    # each order for replicate 1 changes all three positions in those 30 pairs.
    # The final family adds all three cyclic orders plus one anticyclic order.
    # This attains 10/11 per order and 21/22 per position overall. Each family
    # receives four distinct orders. One position count reaches 12 in replicate 1.
    # Two extras in a replicate can avoid sharing a position only by having
    # equal parity. Two such disjoint pairs would leave out opposite-parity
    # orders sharing a position, giving a pooled position count of only 20.
    families = sorted(range(16), key=lambda i: _key("family", i))
    orders = {}
    for rank, family in enumerate(families):
        rounds = sorted(range(2), key=lambda r: _key("round", family, r))
        for side, slot in enumerate(rounds):
            for rep in range(2):
                if rank == 15:
                    order = ((ROLES, _rotate(ROLES, 1)),
                             (ROLES[::-1], _rotate(ROLES, 2)))[rep][side]
                else:
                    base = ROLES if side == 0 else ROLES[::-1]
                    order = _rotate(base, (rank + rep) % 3)
                orders[family, slot, rep] = order

    events = []
    seeds = set()
    # Hash-sort all 64 units jointly, independent of order assignments.
    blocks = sorted(orders, key=lambda k: _key("dispatch", *k))
    for block, key in enumerate(blocks):
        family, slot, rep = key
        seed = int(_key("B", *key)[:8], 16) & 0x7fffffff
        protocol.need(seed > 0 and seed not in seeds, "AC31 seed collision")
        seeds.add(seed)
        for position, role in enumerate(orders[key]):
            events.append(dict(index=len(events), family=family, round=slot,
                               replicate=rep, role=role, cap=protocol.CAP,
                               seed=seed, position=position, block=block))
    return events


def schedule():
    """The pinned list was checked against all AC25–28 solver and probe seeds."""
    events = _build()
    protocol.need(len(events) == 192 and _digest(events) == ORDER_SHA256,
                  "AC31 schedule digest")
    return events


def _terminal(text):
    protocol.need(type(text) is str and text.strip(), "missing A text")
    lines = text.rstrip().splitlines()
    protocol.need(_FINAL.fullmatch(lines[-1]) and
                  sum(bool(_MARK.match(row)) for row in lines) == 1,
                  "invalid or ambiguous A terminal")
    return lines[-1]


def prompt(task, event, a_text):
    """Return the unrendered user message. Only A and B are visible task fields.

    Both quotes use the historical BF wrapper. BL copies the observed terminal
    line verbatim after trimming end-of-response whitespace. No key is read.
    """
    protocol.need(type(task) is dict and {"A", "B"} <= task.keys(), "task fields")
    protocol.need(type(event) is dict and event.get("role") in ROLES, "AC31 role")
    role = event["role"]
    if role == "B0" and a_text is None:
        return protocol.user(task, {"role": "B0"})
    line = _terminal(a_text)
    if role == "B0":
        return protocol.user(task, {"role": "B0"})
    return protocol.user(task, {"role": "BF"}, line if role == "BL" else a_text)
