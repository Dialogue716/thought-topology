"""Strict scoring functions from the AC25–27 terminal integer verifier."""
import re

INTEGER = r'(?:0|-?[1-9][0-9]{0,63})'
_FINAL = re.compile(r'[ \t]*FINAL\s*=\s*(' + INTEGER + ')')
_MARK = re.compile(r'(?i)^\s*FINAL\s*=')
_OTHER_LABEL = (r'(?im)^[ \t*#_\-]*(?:(?:answer|solution)[ \t]+(?:to|for)[ \t]+)?'
                r'(?:subtask|task)[ \t]+%s\b[ \t*_]*(?:(?:answer|solution)[ \t*_]*(?:is\b|[:=：]|$)'
                r'|[:=：]|$|is[ \t]+(?=[-+0-9]|UNKNOWN\b|[A-Z]{2}[0-9]))')
_NOT_WORK = re.compile(r'<(?:/?[a-zA-Z]+|[|][^<>]+[|])>|\[\s*[SFsf]\d+(?:[\s,;，、]+[SFsf]\d+)*\s*\]')
_END = ('<|im_end|>', '<|endoftext|>', '<|eot_id|>')
def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _gold(truth):
    _require(type(truth) is str and re.fullmatch(INTEGER, truth),
             'Expected a canonical base-10 integer string')


def _input(text, finish_reason, arm):
    _require(type(text) is str, 'Missing response. Reject the record')
    _require(type(finish_reason) is str and finish_reason in ('length','stop'), 'Unrecorded termination')
    _require(type(arm) is str and re.fullmatch('[AB][A-Za-z_0-9]*', arm), 'Missing target label')


def _clean(text):
    pos = len(text.rstrip())
    while pos:
        for marker in _END:
            if text.endswith(marker, 0, pos):
                pos -= len(marker)
                while pos and text[pos - 1].isspace():
                    pos -= 1
                break
        else:
            break
    return text[:pos]


def _strict_parts(text, finish, arm):
    _input(text, finish, arm)
    body = _clean(text)
    lines = body.splitlines()
    last = lines[-1] if lines else ''
    m = _FINAL.fullmatch(last)
    valid = finish == 'stop' and m is not None and sum(bool(_MARK.match(row)) for row in lines) == 1
    other = 'B' if arm[0] == 'A' else 'A'
    cross = re.search(_OTHER_LABEL % other, text) is not None
    rest = _NOT_WORK.sub('', body[:-len(last)]) if valid else ''
    usable = valid and not cross and any(x.isalnum() for x in rest)
    return dict(valid=valid, value=m[1] if valid else None, truncated=finish == 'length',
                terminal=last if valid else None, cross=cross, usable=usable)


def strict_score(text, truth, finish_reason, arm):
    """TT19 exact integer scoring. A valid terminal alone can score, even with no usable work."""
    _gold(truth)
    row = _strict_parts(text, finish_reason, arm)
    return dict(row, correct=(row['value'] == truth))
