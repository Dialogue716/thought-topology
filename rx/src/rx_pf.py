"""RX34 device and isolation checks. Importing this module runs no system probes.

Use the frozen AC31 setup, marker, CUDA kernel and model checks. Accept just one
full A100 or L4. Check the whole pinned environment before a model download.
"""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rx_core as c
from scripts import preflight as pf


def check_gpu(device, sm, dtype):
    pf.need(dtype == 'bfloat16', 'RX34 requires bfloat16')
    kind = c.gpu_kind(device, sm)
    pf.need(kind in ('A100', 'L4') and 'MIG' not in device.upper(),
            'RX34 requires one full A100 (SM 8.0) or L4 (SM 8.9): %r %r' % (device, sm))
    return kind


def check_memory(kind, total, free):
    """Arguments in bytes. The engine is configured to use 90% of a full device."""
    floor = {'A100': 36, 'L4': 20}[kind] * pf.GiB
    pf.need(total >= floor and 9 * total <= 10 * free <= 10 * total,
            'Insufficient free GPU memory or partial GPU. Use a fresh dedicated runtime.')


def probe_gpu():
    """Resolve one GPU using the host driver BEFORE creating the isolated environment."""
    for key in ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES'):
        pf.need('MIG' not in os.environ.get(key, '').upper(), 'MIG slice not allowed')
    fields = 'name,compute_cap,memory.total,memory.free,mig.mode.current'
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.DEVNULL, timeout=12)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('Cannot confirm RX34 GPU with nvidia-smi') from exc
    rows = list(csv.reader(out.strip().splitlines(), skipinitialspace=True))
    pf.need(len(rows) == 1 and len(rows[0]) == 5, 'Expected exactly one GPU with memory and MIG state')
    name, cap, total, free, mig = (s.strip() for s in rows[0])
    kind = check_gpu(name, tuple(map(int, cap.split('.'))), 'bfloat16')
    mode = mig.lower().strip('[]')
    pf.need(mode == 'disabled' or (kind == 'L4' and mode in ('n/a', 'not supported')),
            'MIG enabled or full-device status unconfirmed')
    check_memory(kind, int(total) * 1024**2, int(free) * 1024**2)
    return name, kind


def pick_python(hostcheck):
    """Prefer exact 3.12.3, then another stable 3.12 with a working isolated venv."""
    found = []
    errors = (ValueError, OSError, subprocess.SubprocessError, TypeError)
    for exe in hostcheck.candidates():
        try:
            if not os.path.isabs(exe) or '\n' in exe:
                continue
            major_minor, impl, free_threaded, *_ = json.loads(hostcheck.call(exe, '-c', hostcheck.IDENTITY))
            if major_minor != [3, 12] or impl != 'cpython' or free_threaded:
                continue
            version = hostcheck.call(exe, '-c', 'import platform;print(platform.python_version())')
            if re.fullmatch(r'3\.12\.[0-9]+', version):
                found.append((exe, version))
        except errors:
            continue
    for exe, version in sorted(found, key=lambda item: item[1] != '3.12.3'):
        try:
            hostcheck.probe(exe, Path('/content'))
            return exe, version
        except errors:
            continue
    raise ValueError('No working isolated CPython 3.12 environment with pip')


def _pins(lines):
    pins = {}
    for text in lines:
        m = re.fullmatch(r'([A-Za-z0-9._-]+)==([A-Za-z0-9._+-]+)', text.strip())
        pf.need(m is not None, 'Expected frozen registry versions only')
        name = re.sub(r'[-_.]+', '-', m[1]).lower()
        pf.need(name not in pins, 'Duplicate distribution in freeze: ' + name)
        pins[name] = m[2]
    return pins


def check_freeze(work):
    """The AC31 shell only compares its v11 profile automatically. Cover pins.txt too."""
    expected = _pins((pf.PROJECT / 'pins.txt').read_text().splitlines())
    actual = _pins((Path(work) / 'provenance' / 'pip-freeze.txt').read_text().splitlines())
    diff = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
    pf.need(expected and not diff, 'Installed packages differ from frozen AC31: ' + ', '.join(diff[:10]))
    return actual


_ac31_hardware = pf.hardware


def hardware(dtype):
    pf.need(sys.version_info[:2] == (3, 12), 'RX34 requires CPython 3.12')
    check_freeze(os.environ['TT_WORKSPACE'])
    name, kind = probe_gpu()
    result = _ac31_hardware(dtype)
    pf.need(name == result['device'] and kind == check_gpu(result['device'], result['capability'], dtype),
            'Driver and CUDA report different devices')
    check_memory(kind, result['gpu_memory_total'], result['gpu_memory_free'])
    return result


pf.check_l4 = check_gpu
pf.hardware = hardware

if __name__ == '__main__':
    pf.main()
