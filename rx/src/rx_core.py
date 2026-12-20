"""RX34 shared definitions: a fresh-seed repeat of the three conditions for task B.

B0: no first answer shown. BL: only the last line of the first answer shown. BF: the full first answer shown.

Pure functions for the archival replay.
"""
import math
import re

from rx_forced import (CHUNK, EOS, FORCED_SPEC, NATURAL, PARENT27, PARENT31, RESERVE, SUFFIX, dig, forced_input, natural_cut,
                     raw, read_forced, sha)

TAG = 'RX34'
BASE = 1536                              # the project's output cap; every primary outcome is read at this cap
CAPS = {'A100': 4096, 'L4': 1536}        # output cap used for the new calls, by GPU type
GRID_T = [256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096]
ROUNDS = 5
PARENT26 = dict(name='COMP4901B_AC26_receipts.json',
                sha256='dd2aedbf809ea9cd800cdc2406bae312209fdadf04ce6002ce7858c35bda4295')
PARENT25 = dict(folder='COMP4901B_AC25R',
                complete_sha256='c426a17b6a752bc8ae928a00b32e434fb14b63b8a186ff60da73d196c5efafe5',
                root='1dedc57b837421cca4b1354f836783b0ff5c5a59a80e8a9359acdf3eb0eac119')
ARMS = {'RXGO': ['B0', 'BL', 'BF']}
PRIMARY = [('sooner', 'BF', 'B0'), ('correct', 'BF', 'B0'), ('correct', 'BF', 'BL')]   # three primary tests, Holm at 0.05
ALPHA = 0.05


def need(ok, reason):
    if not ok:
        raise ValueError('RX34 HOLD: ' + str(reason))


def gpu_kind(name, capability):
    """'L4', 'A100' or None. name as nvidia-smi or torch reports it; capability as a (major, minor) tuple."""
    name, capability = str(name).strip(), tuple(capability)
    if name in ('NVIDIA L4', 'L4') and capability == (8, 9):
        return 'L4'
    if re.fullmatch(r'(?:NVIDIA )?A100(?:[- ](?:SXM4|SXM|PCIE|PCIe|40GB|80GB))*', name) and capability == (8, 0):
        return 'A100'
    return None


def finished_by(tokens, finish, t):
    """True if the answer ended by itself within t output tokens. This reads one recorded trajectory without assuming cross-cap replay."""
    return finish == 'stop' and tokens <= t


def time_to_finish(tokens, finish, t):
    """Output tokens used when the answer finished within t; t + 1 when it did not (counts as longer than any finished one)."""
    return tokens if finished_by(tokens, finish, t) else t + 1


def sign_p(a, b):
    """Exact two-sided sign test for a wins against b wins (ties already dropped)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    """Holm step-down adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    adj, running = [0.0] * len(ps), 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = running
    return adj

FORMAT = 'RX34-v3'
PLAN_SHA = '3861d746805c5c9ada56f04a8f43406fbdeb818ff21a57c1e94938e04567ed77'


def read_plan(path):
    blob = path.read_bytes()
    need(sha(blob) == PLAN_SHA, 'frozen plan digest')
    import json
    plan = json.loads(blob)
    for k, value in [('tag', TAG), ('base', BASE), ('caps', CAPS), ('suffix', SUFFIX), ('natural', NATURAL),
                     ('forced_spec', FORCED_SPEC), ('reserve', RESERVE), ('arms', ARMS), ('alpha', ALPHA)]:
        need(plan[k] == value, 'constant differs: ' + k)
    return plan


def probe_kinds(finish, valid, length, cap):
    kinds = ['own'] if finish == 'stop' and valid else []
    if not finished_by(length, finish, BASE):
        kinds.append('base')
    if finish == 'length' and cap > BASE:
        kinds.append('cap')
    return kinds
