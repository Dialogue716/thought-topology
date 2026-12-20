"""Immutable two-copy ledger. No inference or network client. Only a single writer may own a run."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
import rx_core as c

NAME = re.compile(r'(?:R_[io]\d{3}|F_[in]\d{3}|load_[1-9]\d*|pre|run|review|complete)\.json')


def retry(action):
    for wait in (1, 2, 4, 8, 15, None):
        try:
            return action()
        except (FileExistsError, PermissionError):
            raise
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def read(path):
    return retry(Path(path).read_bytes)


def present(path):
    def check():
        try:
            Path(path).stat()
            return True
        except FileNotFoundError:
            return False
    return retry(check)


def save(path, data, *, owner=None, trace=lambda step: None):
    """A visible destination is never truncated or unlinked, even on a retry."""
    path = Path(path)
    def write():
        if owner:
            owner()
        trace('lookup')
        if not present(path):
            tmp = path.with_name('.tmp-' + uuid.uuid4().hex)
            trace('open')
            with tmp.open('xb') as out:
                trace('write')
                out.write(data)
                out.flush()
                trace('fsync')
                os.fsync(out.fileno())
            trace('staged')
            c.need(tmp.read_bytes() == data, 'staging read-back: ' + path.name)
            # Each destination belongs to the one run lock holder.
            if owner:
                owner()
            trace('publish')
            if not present(path):
                tmp.rename(path)
        trace('verify')
        c.need(path.read_bytes() == data, 'record differs: ' + path.name)
    retry(write)



# The exclusive marker lives outside the scientific ledger. It blocks a new
# worker and reconciliation after a crash or an unconfirmed remote commit.
FENCE = '.drive-pending'
MOUNT = Path('/content/drive')
STAGES = ('mount','lock','lookup','open','write','fsync','staged','publish','verify','ack')


def check_idle(work):
    c.need(not present(Path(work)/FENCE), 'unconfirmed Drive write')


REMOTE = 'COMP4901B_RX34R32'
BUCKET = re.compile('[RF]_(?:000|064|128|192|256|320|384|448|512|576|640|704)')


def location(folder, name):
    """Keep local snapshots flat. Bound each remote data folder to 64 pairs."""
    if folder.name == REMOTE and name.startswith(('R_', 'F_')) and NAME.fullmatch(name):
        n = int(name[3:6])
        c.need(n < 720, 'index outside plan')
        return folder / ('%s_%03d' % (name[0], n // 64 * 64)) / name
    return folder / name


def _drive_command():
    src = str(Path(__file__).resolve().parent)
    return [sys.executable, '-I', '-S', '-B', '-c',
            'import sys;sys.path.insert(0,' + repr(src) + ');import rx_store;rx_store._child()']


def _child():
    mount, drive, path = map(Path, sys.argv[1:4])
    expected_lock, digest = sys.argv[4:6]
    data = sys.stdin.buffer.read()
    c.need(c.sha(data) == digest, 'incomplete pipe input')

    def trace(step):
        print(step, file=sys.stderr, flush=True)

    def owns():
        trace('mount')
        c.need(os.path.ismount(mount), 'mount lost')
        trace('lock')
        c.need(c.sha((drive/'ACTIVE').read_bytes()) == expected_lock, 'lock lost')

    owns()
    if path.parent.parent == drive:
        path.parent.mkdir(exist_ok=True)
        c.need(not path.parent.is_symlink(), 'invalid receipt directory')
    c.need(not path.is_symlink(), 'invalid destination')
    save(path, data, owner=owns, trace=trace)
    owns()
    trace('ack')
    print(digest, flush=True)


def _stop_writer(proc):
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired as err:
        raise RuntimeError('Drive writer not reaped; no retry') from err
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def _stage(stderr):
    return next((s for s in reversed((stderr or b'').decode('ascii','ignore').splitlines())
                 if s in STAGES), 'start')


def commit_drive(work, drive, cfg, path, data, *, timeout=45, mount=MOUNT):
    """Retry only immutable bytes after the previous process has been reaped."""
    work, drive, path, mount = map(Path, (work, drive, path, mount))
    prefix = drive.name
    exports = {prefix + suffix + '_' + part + '.json'
               for suffix in ('', '_partial_' + cfg['run_id']) for part in ('receipts', 'summary')}
    hold = prefix + '_HOLD_' + cfg['run_id'] + '.json'
    c.need(timeout > 0 and drive.is_relative_to(mount) and '..' not in drive.parts and
           ((NAME.fullmatch(path.name) and path == location(drive, path.name)) or
            (path.parent == drive.parent and path.name in exports | {hold})),
           'write outside receipt set')
    digest = c.sha(data)
    lock = c.sha(cfg['session_id'].encode())
    fence = work / FENCE
    with fence.open('xb') as out:
        out.write(c.raw(dict(name=path.name, sha256=digest, run_id=cfg['run_id'])))
        out.flush()
        os.fsync(out.fileno())
    for attempt in (1, 2):
        args = _drive_command() + [str(mount), str(drive), str(path), lock, digest]
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, bufsize=0)
        try:
            reply, err = proc.communicate(data, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _stop_writer(proc)
            print('RXIO timeout', path.name, 'stage', _stage(exc.stderr), 'attempt', attempt, flush=True)
            if attempt == 1:
                continue
            raise TimeoutError('Drive did not acknowledge ' + path.name) from exc
        except BaseException:
            _stop_writer(proc)
            raise
        if proc.returncode or reply != digest.encode() + b'\n':
            raise RuntimeError('Drive rejected ' + path.name + ' at ' + _stage(err))
        fence.unlink()
        return


def publish(work, drive, cfg, path, data):
    if cfg and cfg.get('supervisor'):
        commit_drive(work, drive, cfg, path, data)
    else:
        c.need(not Path(path).is_relative_to(MOUNT), 'missing Drive supervisor')
        path.parent.mkdir(exist_ok=True)
        save(path, data)



def entries(folder):
    folder = Path(folder)
    names = set()
    def collect(directory):
        for p in retry(lambda: list(directory.iterdir())):
            if p.name.startswith('.tmp-') or (directory == folder and p.name in ('ACTIVE', 'STOP')):
                continue
            c.need(not p.is_symlink(), 'unexpected link ' + p.name)
            if directory == folder and folder.name == REMOTE and BUCKET.fullmatch(p.name):
                c.need(p.is_dir(), 'missing shard')
                collect(p)
            else:
                c.need(NAME.fullmatch(p.name) and location(folder, p.name) == p and
                       p.name not in names, 'unexpected record ' + p.name)
                names.add(p.name)
    collect(folder)
    return names


def decode(data, name):
    x = json.loads(data)
    c.need(isinstance(x, dict) and c.raw(x) == data, 'noncanonical record: ' + name)
    return x


def reconcile(local, remote, cfg=None):
    """Check both snapshots before any repair. Leave conflicts untouched."""
    local, remote = Path(local), Path(remote)
    check_idle(local.parent)
    left, right = entries(local), entries(remote)
    out, repairs = {}, []
    for key in sorted(left | right):
        a = read(local / key) if key in left else None
        b = read(location(remote, key)) if key in right else None
        c.need(a is None or b is None or a == b, 'mirror conflict: ' + key)
        data = b if a is None else a
        out[key] = decode(data, key)
        if a is None or b is None:
            repairs.append((location(local if a is None else remote, key), data))
    for path, data in repairs:
        if path.parent != local:
            publish(local.parent, remote, cfg, path, data)
        else:
            save(path, data)
    c.need(entries(local) == entries(remote) == set(out), 'ledger changed during reconciliation')
    return out


def pending(records):
    return sorted(k for k in records if (k.startswith('R_i') and 'R_o'+k[3:] not in records)
                  or (k.startswith('F_i') and 'F_n'+k[3:] not in records))


class Ledger:
    def __init__(self, local, drive, cfg=None):
        self.cfg = cfg
        self.local, self.drive = Path(local), Path(drive)

    def has(self, name):
        a, b = present(self.local / name), present(location(self.drive, name))
        c.need(a == b, 'one-sided record: ' + name)
        if a:
            self.get(name)
        return a

    def get(self, name):
        data = read(self.local / name)
        c.need(data == read(location(self.drive, name)), 'mirrors differ: ' + name)
        return decode(data, name)

    def put(self, name, obj):
        c.need(NAME.fullmatch(name), 'record name')
        data = c.raw(obj)
        check_idle(self.local.parent)
        save(self.local / name, data)
        publish(self.local.parent, self.drive, self.cfg, location(self.drive, name), data)
        return c.sha(data)

    def names(self):
        return sorted(entries(self.local))
