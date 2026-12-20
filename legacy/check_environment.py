"""Compare the active GPU environment against the recorded dependency set."""
from importlib import metadata
from pathlib import Path
import re
import sys


def key(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def check():
    pins = (Path(__file__).resolve().parents[1] / 'pins.txt').read_text(encoding='ascii')
    expected = {key(name): v for name, v in (s.split('==') for s in pins.splitlines())}
    current = {key(d.metadata['Name']): d.version for d in metadata.distributions()}
    changes = sorted(k for k in set(current) | set(expected) if current.get(k) != expected.get(k))
    for k in changes:
        print(k, 'expected', expected.get(k, '-'), 'found', current.get(k, '-'))
    print(f'{len(expected)} pinned distributions, {len(changes)} differences.')
    return int(bool(changes))


if __name__ == '__main__':
    sys.exit(check())
