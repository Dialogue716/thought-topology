"""Forced read-out support for the three-condition replay."""
import hashlib
import json
import re

RESERVE = 16                         # output tokens kept for a forced final line: 4 suffix + at most 12 generated
SUFFIX = [271, 98848, 284, 220]      # "\n\nFINAL = " in the model's own tokens
NATURAL = [98848, 284, 220]          # "FINAL = " (prefix already ends at the model's own blank line)
FINAL_TOKEN, EOS = 98848, 151645
INTEGER = r'(?:0|-?[1-9][0-9]{0,63})'
FORCED_SPEC = dict(temperature=0.0, top_p=1.0, seed=33, max_tokens=12, skip_special_tokens=False,
                   include_stop_str_in_output=False, spaces_between_special_tokens=False,
                   ignore_eos=False, n=1, repetition_penalty=1.0)
PARENT27 = dict(name='COMP4901B_AC27R_receipts.json',
                sha256='1ac7af7ca154fe3d8d963c5c066e001acb5980e5d3da97d69e078595be173d8c')
PARENT31 = dict(name='COMP4901B_AC31_receipts.json',
                sha256='f36228f0e89fc4b29d34293712d1a047726ad88cb92abbd3610c30e9ab25be9e')
CHUNK = 64
_END = ('<|im_end|>', '<|endoftext|>')


def need(ok, reason):
    if not ok:
        raise ValueError('RX34 HOLD: ' + str(reason))


def raw(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dig(x):
    return sha(raw(x))


def read_forced(text):
    """Read the integer that follows a forced 'FINAL = '. strict: the first line is exactly one integer."""
    t = text
    for marker in _END:
        t = t.split(marker)[0]
    first = t.split('\n')[0].strip()
    strict = first if re.fullmatch(INTEGER, first) else None
    m = re.match(r'\s*(' + INTEGER + r')(?![0-9])', t)
    return dict(strict=strict, lenient=m.group(1) if m else None)


def forced_input(inputs, ids, w):
    need(0 <= w <= len(ids), 'prefix length')
    return list(inputs) + list(ids[:w]) + SUFFIX


def natural_cut(ids):
    """Index of the model's own last FINAL token in a finished answer."""
    k = len(ids) - 1 - ids[::-1].index(FINAL_TOKEN)
    need(ids[k:k + 3] == NATURAL and ids[-1] == EOS, 'final line tokens')
    return k
