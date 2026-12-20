"""Offline host inventory. Creates only temporary, empty venvs. Never installs packages."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __name__ == '__main__':
    sys.dont_write_bytecode = True
if __package__:
    from . import preflight as gpu
else:
    import preflight as gpu

# Run the candidate itself. Names in PATH and notebook kernel versions can be misleading.
IDENTITY = """
import json, os, sys, sysconfig
print(json.dumps([sys.version_info[:2], sys.implementation.name,
    bool(sysconfig.get_config_var("Py_GIL_DISABLED")), os.path.realpath(sys._base_executable),
    os.path.realpath(sys.prefix), sys.prefix != sys.base_prefix]))
"""
# Check that pip can actually start from its local wheel, without invoking an install.
BUNDLED = """
import ensurepip, pathlib, runpy, sys, sysconfig
dirs = [pathlib.Path(ensurepip.__file__).parent / '_bundled']
if sysconfig.get_config_var('WHEEL_PKG_DIR'):
    dirs.append(pathlib.Path(sysconfig.get_config_var('WHEEL_PKG_DIR')))
wheel = next(w for d in dirs for w in d.glob('pip-' + ensurepip.version() + '-*.whl'))
sys.path.insert(0, str(wheel))
sys.argv = ['pip', '--version']
runpy.run_module('pip', run_name='__main__')
"""


def call(py, *args):
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON', 'PIP_'))}
    env.update(PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_CONFIG_FILE=os.devnull)
    return subprocess.check_output([str(py), '-I', '-B', *map(str, args)], text=True,
                                   env=env, timeout=20, stderr=subprocess.DEVNULL).strip()


def can_run(py, *args):
    try:
        return call(py, *args).startswith('pip ')
    except (OSError, subprocess.SubprocessError):
        return False


def bootstrap(base, child):
    if can_run(child, '-m', 'pip', '--version'):
        return 'installed pip'
    if can_run(child, '-c', BUNDLED):
        return 'ensurepip'
    for runner in dict.fromkeys([base, sys.executable]):
        if can_run(runner, '-m', 'pip', '--python', child, '--version'):
            return 'pip --python'
    raise ValueError('No working pip wheel or launcher supporting pip --python')


def probe(base, dest):
    with tempfile.TemporaryDirectory(prefix='tt-host-', dir=dest) as temp:
        venv = Path(temp)/'test'
        call(base, '-m', 'venv', '--without-pip', venv)
        child = venv/'bin/python'
        info = json.loads(call(child, '-c', IDENTITY))
        gpu.need(info[4:] == [str(venv.resolve()), True], 'Inconsistent temporary venv')
        return bootstrap(base, child)


def candidates():
    override = os.environ.get('TT_BASE_PYTHON')
    if override:
        return [shutil.which(override) or override]
    paths = {}
    for name in ('python3.12', 'python3.11', 'python3', sys.executable, 'python3.13'):
        for folder in os.get_exec_path():
            p = shutil.which(name, path=folder)
            if p:
                paths.setdefault(os.path.realpath(p), os.path.abspath(p))
            if os.path.isabs(name):
                break
    return list(paths.values())


def inspect_host(work):
    result = gpu.inventory(work)
    result.update(ready=False, selected=None, bootstrap=None, candidates=[], guidance='')
    parent = next(p for p in (work, *work.parents) if p.exists())
    writable = parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)
    pending = []
    for base in candidates():
        item = dict(path=base)
        result['candidates'].append(item)
        try:
            gpu.need(os.path.isabs(base) and '\n' not in base, 'Choose an executable absolute path')
            version, impl, free_threaded, real, _, _ = json.loads(call(base, '-c', IDENTITY))
            item['version'] = '.'.join(map(str, version))
            gpu.python_version(tuple(version), impl, free_threaded)
            pending.append(([(3,12), (3,11), (3,13)].index(tuple(version)), item, real))
        except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
            item['error'] = str(exc) if isinstance(exc, ValueError) else 'Cannot run interpreter'
    try:
        gpu.workspace(work)
        gpu.need(writable, 'Workspace path is not writable. Set TT_WORKSPACE to a local absolute path.')
        gpu.need(result['platform'] == 'Linux' and result['machine'] == 'x86_64', 'Use Linux x86_64')
        venv = work/'venv'
        if venv.exists():
            child = venv/'bin/python'
            gpu.isolation_config(venv)
            ident = json.loads(call(child, '-c', IDENTITY))
            gpu.need(ident[4:] == [str(venv.resolve()), True], 'Damaged workspace venv')
            gpu.python_version(tuple(ident[0]), ident[1], ident[2])
        for _, item, real in sorted(pending, key=lambda row: row[0]):
            base = item['path']
            try:
                if venv.exists():
                    gpu.need(ident[3] == real and ident[0] == list(map(int, item['version'].split('.'))),
                             'Different base interpreter from workspace venv')
                    method = bootstrap(base, child)
                else:
                    method = probe(base, parent)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                item['error'] = str(exc) if isinstance(exc, ValueError) else 'Cannot create or run venv'
                continue
            item['bootstrap'] = method
            result.update(ready=True, selected=base, bootstrap=method,
                          experimental=item['version']=='3.13',
                          guidance='Host only. Recheck GPU, precision, free space and CU before --install.')
            break
        if not result['ready']:
            result['guidance'] = ('Check TT_BASE_PYTHON or use a clean workspace with CPython 3.12/3.11, '
                                  'venv and ensurepip or a pip --python launcher. If only 3.13 is available, '
                                  'TT_ALLOW_PY313=1 permits an experimental attempt. Do not relax the pins.')
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result['guidance'] = str(exc) if isinstance(exc, ValueError) else 'Cannot inspect workspace venv. Use a clean workspace.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--select', action='store_true', help='Print selected interpreter or fail')
    args = parser.parse_args()
    report = inspect_host(Path(os.getenv('TT_WORKSPACE', gpu.DEFAULT_WORK)))
    if args.select:
        if not report['ready']:
            print(json.dumps(report, indent=2), file=sys.stderr)
            return 2
        print(report['selected'])
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
