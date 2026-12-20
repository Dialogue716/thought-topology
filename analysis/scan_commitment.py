"""Audit the first-match index using original AC31 receipts.

Run from the repository root:
    python3 -B analysis/scan_commitment.py COMP4901B_AC31_receipts.json rescanned.json --check

By default, align every ASCII digit in the saved response to its single-digit
token. An optional local vocabulary enables the original byte-count method.
The normal score replay uses data/commit_records.json directly. This utility
exports neither raw text nor token IDs. A regex match uses the answer key
and does not show whether the solver had settled on the value.
"""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .commitment import category
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.commitment import category

DATA = Path(__file__).resolve().parents[1] / "data"
CUE = (r"(?:=|is|are|equals|gives|total|answer|sum|count|result|minimum|there are|we get|we have)"
       r"\s*:?\s*\$?\s*(?:\\boxed\{)?\s*\**")
SPECIALS = {151643: b"<|endoftext|>", 151644: b"<|im_start|>", 151645: b"<|im_end|>", 151673: b"<step>"}


def byte_decoder():
    """Invert the byte-to-printable-Unicode map of byte-level BPE."""
    literal = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
    chars = {chr(b): b for b in literal}
    for index, b in enumerate(b for b in range(256) if b not in literal):
        chars[chr(256+index)] = b
    return chars


def load_vocabulary(path):
    """Accept a base64/rank .tiktoken table or byte-level tokenizer/vocab JSON."""
    vocab = {}
    if path.suffix == ".json":
        obj = json.loads(path.read_bytes())
        ranks = obj["model"]["vocab"] if isinstance(obj.get("model"), dict) else obj
        inverse = byte_decoder()
        for text, index in ranks.items():
            vocab[index] = bytes(inverse[ch] for ch in text)
        if ranks is not obj:
            for row in obj.get("added_tokens", []):
                vocab[row["id"]] = row["content"].encode()
    else:
        for line in path.read_bytes().splitlines():
            if line.strip():
                token, rank = line.split()
                vocab[int(rank)] = base64.b64decode(token, validate=True)
    vocab.update(SPECIALS)
    return vocab


def locate(text, key, finish):
    """Return the strict hit and character offset after the earliest match.

    Preserve the original rule. Ignore the final line for natural stops only.
    A digit, period, comma or slash immediately after the key prevents a match.
    """
    if finish not in ("stop", "length"):
        raise ValueError("unexpected termination")
    lines = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].rstrip().splitlines()
    last = lines[-1] if lines else ""
    final = re.fullmatch(r"[ \t]*FINAL\s*=\s*(0|-?[1-9][0-9]{0,63})", last)
    marks = sum(bool(re.match(r"(?i)^\s*FINAL\s*=", row)) for row in lines)
    hit = int(finish == "stop" and final is not None and marks == 1 and final.group(1) == str(key))
    search = text[:text.rstrip().rfind("\n")+1] if finish == "stop" else text
    m = re.search(CUE + re.escape(str(key)) + r"(?![\d.,/])", search, flags=re.I)
    return hit, m.end() if m else None


def scan_bytes(tokens, key, finish):
    text = b"".join(tokens).decode("utf-8","replace")
    hit, end = locate(text,key,finish)
    if end is not None:
        target, pos = len(text[:end].encode()), 0
        for k, t in enumerate(tokens, start=1):
            pos += len(t)
            if pos >= target:
                return hit, k
        raise ValueError("could not locate match in token bytes")
    return hit, None


def scan_digits(text, ids, key, finish):
    """NPR-4B uses IDs 15 through 24 for digits 0 through 9, respectively.

    Validate the entire digit stream, even for misses. Each integer ends in a
    digit, so its final character maps to the corresponding one-based token.
    """
    positions = [i for i, t in enumerate(ids, start=1) if 15 <= t <= 24]
    digits = re.findall(r"[0-9]", text)
    if digits != [str(ids[i-1] - 15) for i in positions]:
        raise ValueError("unaligned text and token digits")
    hit, end = locate(text,key,finish)
    first = None
    if end is not None:
        if text[end-1] not in "0123456789":
            raise ValueError("non-digit match endpoint")
        ordinal = len(re.findall(r"[0-9]", text[:end]))
        first = positions[ordinal-1]
    return hit, first, len(digits)


def extract(receipts, tasks, events, vocab=None):
    records, digits = [], 0
    for n, saved in enumerate(events):
        event = receipts[f"i{n:03d}.json"]["data"]["ask"]["event"]
        response = receipts[f"o{n:03d}.json"]["data"]["response"]
        if any(event[k] != saved[k] for k in ("role", "family", "round", "replicate")):
            raise ValueError(f"schedule mismatch at {n}")
        task, finish, ids = tasks[event["family"]], response["finish"], response["ids"]
        if not all(type(i) is int and i >= 0 for i in ids):
            raise ValueError(f"non-integer token at {n}")
        hit, first, count = scan_digits(response["text"], ids, task["gb"], finish)
        digits += count
        if vocab is not None:
            pair = scan_bytes([vocab[i] for i in ids], task["gb"], finish)
            if pair != (hit, first):
                raise ValueError(f"token alignment disagreement at {n}")
        if (hit, len(ids), finish) != (saved["hit"], saved["output_tokens"], saved["finish"]):
            raise ValueError(f"grade, length or termination mismatch at {n}")
        records.append(dict(n=n, arm=event["role"], family=event["family"], round=event["round"],
                            replicate=event["replicate"], cat=category(hit, finish, first), first=first,
                            L=len(ids), hit=hit, finish=finish, near=bool(task["near"])))
    return records, digits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vocabulary", type=Path, help="also check positions by decoded byte offsets")
    parser.add_argument("--check", action="store_true",
                        help="require field and byte agreement with the distributed first-match records")
    args = parser.parse_args()
    records, digits = extract(json.loads(args.receipts.read_bytes()),
                              json.loads((DATA/"ac27.json").read_bytes())["tasks"],
                              json.loads((DATA/"ac31.json").read_bytes())["events"],
                              load_vocabulary(args.vocabulary) if args.vocabulary else None)
    blob = json.dumps(records).encode("utf-8")
    if args.check:
        reference = (DATA/"commit_records.json").read_bytes()
        if records != json.loads(reference):
            raise ValueError("first-match fields disagree")
        if blob != reference:
            raise ValueError("first-match bytes disagree")
        print("Stored fields and bytes agree.")
    with args.output.open("xb") as f:
        f.write(blob)
    print(f"Aligned {digits} digits in {len(records)} responses.")
    print("SHA-256", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
