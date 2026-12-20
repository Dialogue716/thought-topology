"""External, six-parameter binary control head. No model calls or file access.

Inputs are pre-decision task texts, optional fixed logit offsets, and *only*
the rewards visible to the chosen training condition. One row, one weight.
"""
import hashlib
import math
import re

VERSION = "external_policy_v25_2"
NAMES = ("bias", "load_A", "load_B", "cue_overlap", "adjacent_overlap", "bigram_overlap")
STEPS, LEARNING_RATE, SHRINK = 96, 0.8, 0.04
# Fixed English cues, no fitted vocabulary or numerical value comparisons.
_CUES = {
    "add": "+ add adds added plus sum sums total together increase increases",
    "sub": "- − subtract subtracts minus difference decrease decreases reduce reduces",
    "mul": "* × multiply multiplied product times double doubles twice triple triples",
    "divide": "/ ÷ divide divides divided division divisible quotient ratio fraction",
    "mod": "% mod modulo remainder remainders congruent",
    "power": "^ power square squared cube cubed exponent",
    "count": "count counts many ways number possible probability chance",
    "select": "choose chooses select selects pick picks subset subsets group groups distinct",
    "order": "arrange arrangements order ordered permutations rank first last adjacent consecutive",
    "bound": "minimum maximum smallest largest shortest longest least most minimize maximize",
    "step": "repeat repeated iteration iterations rounds steps sequence next update updates move moves",
    "shape": "distance area perimeter length width height angle volume radius",
    "logic": "exactly either neither both except excluding without different equal equals =",
}
_CODE = {t: name for name, terms in _CUES.items() for t in terms.split()}
_TOKEN = re.compile(r"[a-z]+|[0-9]+(?:[.,][0-9]+)*|[+*/%×÷−=^]|(?<![a-z])-(?![a-z])")
_BAD = re.compile(
    r"(?im)^\s*(?:final|gold|answer|solution|source|split|variant|seed|label|reward|"
    r"ga|gb|trace|target|difficulty|metadata|task_id)\s*[:=]"
)


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _profile(text):
    _need(type(text) is str and text.strip() and not _BAD.search(text),
          "supply the plain pre-decision problem text only")
    tokens = _TOKEN.findall(text.lower())
    _need(tokens, "expected English math problem")
    # A numeric literal counts as a token, regardless of its value.
    load = (len(tokens) - 32) / (len(tokens) + 32)
    cues = [_CODE[w] for w in tokens if w in _CODE]
    words = [w for w in tokens if len(w) >= 2 and w.isalpha()]
    return load, set(cues), set(zip(cues, cues[1:])), set(zip(words, words[1:]))


def _overlap(a, b):
    return 2.0 * len(a & b) / len(a | b) - 1.0 if a and b else 0.0


def features(A, B):
    """Six coordinates in [-1,1]; lexical proxies, not an algorithm oracle."""
    a, c, e, wa = _profile(A)
    b, d, f, wb = _profile(B)
    j = _overlap(c, d)
    return [1.0, a, b, j, _overlap(e, f), _overlap(wa, wb)]


def _number(v):
    _need(type(v) in (float, int), "expected an offset or weight, not a flag")
    try:
        n = float(v)
    except OverflowError as exc:
        raise ValueError("out-of-range scalar") from exc
    _need(math.isfinite(n), "nonfinite scalar")
    return n


def _binary(v):
    _need(type(v) is int and v in (0, 1), "expected integer 0 or 1")
    return v


def _paired(x, y):
    return _binary(x) - _binary(y)


def _outcome(s, r):
    # q=1/2, c=1/2 fixed before sampling. No input for the unobserved return.
    return (2 * _binary(s) - 1) * (2 * _binary(r) - 1)


def _batch(rows, mode, offsets):
    _need(type(mode) is str and mode in ("paired", "outcome"), "unknown supervision")
    _need(type(rows) is list and rows, "nonempty list of complete records required")
    if offsets is None:
        offsets = [0.0] * len(rows)
    _need(type(offsets) in (list, tuple) and len(offsets) == len(rows), "offset alignment")
    keys = {"A", "B", "x", "y"} if mode == "paired" else {"A", "B", "s", "r"}
    result = []
    for row, base in zip(rows, offsets):
        _need(type(row) is dict and all(type(k) is str for k in row) and set(row) == keys,
              "wrong keys for this training condition")
        d = _paired(row["x"], row["y"]) if mode == "paired" else _outcome(row["s"], row["r"])
        result.append((features(row["A"], row["B"]), _number(base), d))
    return result


def _init(seed):
    _need(type(seed) is int and 0 <= seed < 2**63, "expected a nonnegative 63-bit seed")
    def one(name):
        digest = hashlib.sha256(f"{VERSION}/{seed}/{name}".encode("ascii")).digest()
        return ((int.from_bytes(digest[:8], "big") >> 11) / 2**53 - 0.5) * 0.02
    return [one(name) for name in NAMES]


def _prob(weights, feats, offset):
    z = offset + math.fsum(a * b for a, b in zip(weights, feats))
    t = math.exp(-abs(z))
    u = 1.0 + t
    # Computing the derivative directly avoids p=1 rounding at moderately large z.
    return (1.0 / u if z >= 0.0 else t / u), t / (u * u)


def _value_gradient(weights, data):
    """Centered gain minus L2/2, gradient for ascent, and data-only gradient."""
    n = len(data)
    terms, columns = [], [[] for _ in NAMES]
    for vec, offset, d in data:
        p, h = _prob(weights, vec, offset)
        terms.append((p - 0.5) * d)
        for col, v in zip(columns, vec):
            col.append(d * h * v)
    raw = [math.fsum(col) / n for col in columns]
    value = math.fsum(terms) / n - 0.5 * SHRINK * math.fsum(w * w for w in weights)
    return value, [g - SHRINK * w for g, w in zip(raw, weights)], raw


def fit(rows, mode, seed, offsets=None):
    """Return JSON-safe parameters and synthetic-or-real provenance-neutral diagnostics.

    Caller authenticates inputs, action randomization and fixed offset provenance.
    With offsets, supply the corresponding new offset at prediction as well.
    """
    data = _batch(rows, mode, offsets)
    weights = _init(seed)
    start, grad, raw = _value_gradient(weights, data)
    norm0 = math.hypot(*raw)
    for _ in range(STEPS):
        weights = [w + LEARNING_RATE * g for w, g in zip(weights, grad)]
        value, grad, raw = _value_gradient(weights, data)
    return dict(version=VERSION, kind="external_binary_head", solver_training=False,
                status="no_signal" if all(d == 0 for _, _, d in data) else "fitted",
                mode=mode, seed=seed, count=len(data), uses_offsets=offsets is not None,
                feature_names=list(NAMES), weights=weights, updates=STEPS,
                initial_weights=_init(seed), learning_rate=LEARNING_RATE, l2=SHRINK,
                objective_initial=start, objective_final=value,
                data_gradient_norm_initial=norm0, data_gradient_norm_final=math.hypot(*raw))


def predict(model, A, B, offset=None):
    """Probability of fork. Supply the same kind of pre-decision offset as in fit."""
    _need(type(model) is dict and model.get("version") == VERSION and
          model.get("kind") == "external_binary_head" and model.get("solver_training") is False
          and model.get("feature_names") == list(NAMES)
          and type(model.get("weights")) is list and len(model["weights"]) == len(NAMES)
          and type(model.get("uses_offsets")) is bool, "incompatible head")
    weights = [_number(w) for w in model["weights"]]
    _need(all(abs(w) <= 0.25 / SHRINK + 1e-10 for w in weights), "impossible fitted weight")
    if offset is None:
        _need(not model["uses_offsets"], "frozen offset required for this anchored head")
        offset = 0.0
    base = _number(offset)
    _need(model["uses_offsets"] or base == 0.0, "unanchored head expects zero offset")
    return _prob(weights, features(A, B), base)[0]
