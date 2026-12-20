"""Offline Drive commit fault injection using local files and Python children only."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

with mock.patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'src')] + sys.path):
    import rx_store as store


class DriveCommitTests(unittest.TestCase):
    errors = (ValueError, RuntimeError, OSError)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='rx34-commit-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / 'work'
        self.drive = self.root / 'MyDrive' / 'test-run'
        self.work.mkdir()
        self.drive.mkdir(parents=True)
        self.cfg = dict(session_id='a' * 32, run_id='b' * 32)
        self.lock = self.drive / 'ACTIVE'
        self.lock.write_bytes(self.cfg['session_id'].encode())
        self.marker = self.work / '.drive-pending'
        self.target = self.drive / 'R_o254.json'
        self.data = b'{"elapsed":1.1488,"index":254}'

    def commit(self, *, timeout=5, mount=Path('/'), target=None):
        store.commit_drive(self.work, self.drive, self.cfg,
                           self.target if target is None else target,
                           self.data, timeout=timeout, mount=mount)

    def rejected(self, **kwargs):
        with self.assertRaises(self.errors):
            self.commit(**kwargs)
        self.assertTrue(self.marker.is_file())

    def child(self, action):
        """Inject a child independent of the production helper's argv layout."""
        source = (
            "import os, sys, time\nfrom pathlib import Path\n"
            f"target = Path({str(self.target)!r})\n"
            f"lock = Path({str(self.lock)!r})\n"
            f"marker = Path({str(self.marker)!r})\n"
            f"trace = Path({str(self.root / 'trace')!r})\n"
            "buf = sys.stdin.buffer.read()\n"
            "assert marker.is_file()\n"
            "with trace.open('ab') as out: out.write(buf)\n"
            + action
        )
        return [sys.executable, '-IB', '-c', source]

    def test_real_commit_and_identical_replay_preserve_file(self):
        self.commit()
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.target.read_bytes(), self.data)
        os.utime(self.target, (1000000000, 1000000000))
        old = self.target.stat()
        self.commit()
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(self.target.stat().st_mtime_ns, old.st_mtime_ns)
        self.assertEqual(self.target.stat().st_ino, old.st_ino)

    def test_conflict_preserved_and_next_record_blocked(self):
        self.target.write_bytes(b'{"conflict":true}')
        self.rejected()
        self.assertEqual(self.target.read_bytes(), b'{"conflict":true}')
        saved = self.marker.read_bytes()
        later = self.drive / 'R_i255.json'
        self.rejected(target=later)
        self.assertFalse(later.exists())
        self.assertEqual(self.marker.read_bytes(), saved)

    def test_preexisting_marker_refuses_new_commit(self):
        self.marker.write_bytes(b'previous-unconfirmed-write')
        self.rejected()
        self.assertEqual(self.marker.read_bytes(), b'previous-unconfirmed-write')
        self.assertFalse(self.target.exists())

    def test_wrong_owner(self):
        self.lock.write_bytes(b'someone-else')
        self.rejected()
        self.assertEqual(self.lock.read_bytes(), b'someone-else')
        self.assertFalse(self.target.exists())

    def test_unmounted(self):
        self.rejected(mount=self.root)
        self.assertFalse(self.target.exists())

    def test_stale_staging_file_is_not_a_receipt(self):
        stale = self.drive / ('.tmp-' + 'c' * 32)
        stale.write_bytes(b'{"partial":')
        self.commit()
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(stale.read_bytes(), b'{"partial":')
        self.assertFalse(self.marker.exists())

    def test_timeout_after_staging_retries_same_bytes(self):
        tmp = self.drive / ('.tmp-' + 'd' * 32)
        first = self.child(f"Path({str(tmp)!r}).write_bytes(buf)\ntime.sleep(12)")
        real = store._drive_command
        with mock.patch.object(store, '_drive_command', side_effect=[first, real()]) as cmd:
            self.commit(timeout=0.6)
        self.assertEqual(cmd.call_count, 2)
        self.assertEqual((self.root / 'trace').read_bytes(), self.data)
        self.assertEqual(tmp.read_bytes(), self.data)
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertFalse(self.marker.exists())

    def test_timeout_after_publication_rechecks_without_replacing(self):
        first = self.child("target.write_bytes(buf)\nos.utime(target, (1000000000, 1000000000))\ntime.sleep(12)")
        real = store._drive_command
        with mock.patch.object(store, '_drive_command', side_effect=[first, real()]) as cmd:
            self.commit(timeout=0.6)
        self.assertEqual(cmd.call_count, 2)
        self.assertEqual((self.root / 'trace').read_bytes(), self.data)
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(self.target.stat().st_mtime, 1000000000)
        self.assertFalse(self.marker.exists())

    def test_ownership_lost_between_attempts(self):
        first = self.child("lock.write_bytes(b'other-session')\ntime.sleep(12)")
        real = store._drive_command
        with mock.patch.object(store, '_drive_command', side_effect=[first, real()]):
            self.rejected(timeout=0.6)
        self.assertEqual((self.root / 'trace').read_bytes(), self.data)
        self.assertEqual(self.lock.read_bytes(), b'other-session')
        self.assertFalse(self.target.exists())

    def test_two_timeouts_leave_guard_and_prevent_new_writes(self):
        with mock.patch.object(store, '_drive_command',
                               side_effect=[self.child("time.sleep(12)") for _ in range(2)]) as cmd:
            self.rejected(timeout=0.6)
        self.assertEqual(cmd.call_count, 2)
        self.assertEqual((self.root / 'trace').read_bytes(), self.data * 2)
        self.assertFalse(self.target.exists())
        later = self.drive / 'F_n000.json'
        self.rejected(target=later)
        self.assertFalse(later.exists())

    def test_wrong_ack_digest_is_not_success(self):
        fake = self.child("print('0' * 64)")
        with mock.patch.object(store, '_drive_command', side_effect=[fake, fake.copy()]):
            self.rejected()
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
