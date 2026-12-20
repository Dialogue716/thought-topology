"""Assemble the RX34 v3.2 archival replay from sources, with no model or network access."""
from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = 'RX34_v3.2_replay'
SCHEDULE_SHA = '3861d746805c5c9ada56f04a8f43406fbdeb818ff21a57c1e94938e04567ed77'


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as package:
        for name, data in sorted(files.items()):
            package.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


def base_payload():
    """Reuse the repository's shared modules and data in the original flat layout."""
    files = {}
    for name in ('dataset.py', 'design31.py', 'protocol.py', 'scoring.py'):
        data = (ROOT / 'legacy' / name).read_bytes()
        if name == 'dataset.py':
            data = data.replace(b".parent.parent / 'data'", b".parent / 'data'")
        files[name] = data
    for name in ('pins.txt', 'requirements-gpu.txt'):
        files[name] = (ROOT / name).read_bytes()
    for name in ('__init__.py', 'hostcheck.py', 'preflight.py', 'setup_gpu.sh'):
        files['scripts/' + name] = (HERE / 'setup' / name).read_bytes()
    for name in ('lab/__init__.py', 'lab/design.py', 'lab/backend.py'):
        files[name] = (HERE / 'setup' / name).read_bytes()
    # NumPy is already pinned in requirements-gpu.txt. The preflight reads both files.
    files['requirements-analysis.txt'] = b''
    for panel in (25, 26, 27):
        name = f'data/ac{panel}.json'
        files[name] = (ROOT / name).read_bytes()
    files['data/SHA256SUMS'] = ''.join(
        f'{sha256(data).hexdigest()}  {Path(name).name}\n'
        for name, data in sorted(files.items()) if name.startswith('data/')
    ).encode()
    expected = json.loads((HERE / 'setup/base_files.json').read_bytes())
    if {k: sha256(v).hexdigest() for k, v in files.items()} != expected:
        raise ValueError('AC31 setup, protocol, dependencies or task records changed')
    return archive(files)


def payload():
    plan = (HERE / 'rx_plan.json').read_bytes()
    if sha256(plan).hexdigest() != SCHEDULE_SHA:
        raise ValueError('schedule changed')
    files = {'rx_plan.json': plan}
    for m in ('rx_forced', 'rx_core', 'rx_store', 'rx_worker', 'rx_pf'):
        name = m + '.py'
        files[name] = (HERE / 'src' / name).read_bytes()
    return archive(files)


def render():
    source = (HERE / 'src/rx_cell.py').read_text(encoding='utf-8')
    for label, data in [('AC31', base_payload()), ('RX34', payload())]:
        source += f'\nBINDING_{label} = {sha256(data).hexdigest()!r}\n'
        source += f'PAYLOAD_{label} = {base64.b64encode(data).decode("ascii")!r}\n'
    source += "\nif __name__ == '__main__':\n    run_rx34()\n"
    compile(source, NAME + '_cell.py', 'exec')
    md = """# RX34 v3.2 archival replay
The code below accesses a dedicated GPU and a mounted data drive, then requests release.
The original calendar cutoff and single-run safeguards apply. For offline analysis use the
separate Python scripts described in rx/README.md. Do not use this notebook in an existing session.
"""
    book = dict(
        nbformat=4, nbformat_minor=2,
        metadata=dict(accelerator='GPU', colab=dict(name=NAME + '.ipynb', gpuType='A100'),
                      kernelspec=dict(display_name='Python 3', name='python3', language='python')),
        cells=[dict(cell_type='markdown', metadata={}, source=md.splitlines(True)),
               dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=source.splitlines(True))])
    return source, book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New external folder. Without it, validate only.')
    dest = parser.parse_args().output
    source, book = render()
    if dest:
        if dest.resolve().is_relative_to(ROOT):
            parser.error('Choose a new folder outside the code archive.')
        dest.mkdir(exist_ok=False)
        (dest / (NAME + '_cell.py')).write_bytes(source.encode())
        (dest / (NAME + '.ipynb')).write_bytes((json.dumps(book, ensure_ascii=False, indent=1) + '\n').encode())
    print('Replay assembled offline. No notebook code executed.')


if __name__ == '__main__':
    main()
