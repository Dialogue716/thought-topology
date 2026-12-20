"""All fault injections are local. No network, model, cloud mount or credentials."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from test_worker import Sandbox, PACKAGE
sys.path.insert(0, str(PACKAGE/'src'))
import rx_cell as cell
import rx_store as store
import rx_core as core
import rx_analyze


class Replacement(unittest.TestCase):
    def test_replacement_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with self.assertRaises(ValueError):
                cell.approve_replacement(root,'L4',store,core)
            old=root/('COMP4901B_RX34_HOLD_'+cell.RX_PREVIOUS+'.json')
            old.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                cell.approve_replacement(root,'A100',store,core)
            fake=core.raw(dict(incident=True,complete=False,run_id=cell.RX_PREVIOUS,pending=[],
                               local_base64={'R_o%03d.json'%i:'AA==' for i in range(255)}))
            old.write_bytes(fake)
            with mock.patch.object(cell,'RX_HOLD_SHA',core.sha(fake)):
                cell.approve_replacement(root,'A100',store,core)
            self.assertEqual(old.read_bytes(),fake)
            cell.clean_start(root,root/'temp',store)
            (root/cell.PREFIX_RX).mkdir()
            with self.assertRaises(ValueError):
                cell.clean_start(root,root/'temp',store)

    def test_unreaped_child_cannot_retry(self):
        with Sandbox() as f:
            bad=mock.Mock()
            bad.communicate.side_effect=subprocess.TimeoutExpired('writer',1)
            bad.wait.side_effect=subprocess.TimeoutExpired('writer',5)
            bad.poll.return_value=None
            with mock.patch.object(subprocess,'Popen',return_value=bad) as called:
                with self.assertRaisesRegex(RuntimeError,'not reaped'):
                    store.commit_drive(f.work,f.remote,f.cfg,f.remote/'pre.json',b'{}',mount=Path('/'))
                self.assertEqual(called.call_count,1)
                bad.kill.assert_called_once()
            with self.assertRaises(ValueError):
                store.reconcile(f.local,f.remote)

    def test_shard_edges_and_collision(self):
        with Sandbox() as f:
            for name,bucket in [('R_i000.json','R_000'),('R_o063.json','R_000'),('R_i064.json','R_064'),
                                ('R_o254.json','R_192'),('R_o256.json','R_256'),('F_n719.json','F_704')]:
                f.ledger().put(name,dict(example=1))
                self.assertTrue((f.remote/bucket/name).exists())
                self.assertTrue(f.ledger().has(name))
            (f.remote/'R_o254.json').write_bytes(b'{}')
            with self.assertRaises(ValueError):
                store.reconcile(f.local,f.remote)
            with self.assertRaises(ValueError):
                rx_analyze.load_review(f.remote)

    def test_replay_bytes_only_never_send_request_twice(self):
        with Sandbox() as f:
            (f.remote/'ACTIVE').write_bytes(f.cfg['session_id'].encode())
            old=f.store._drive_command
            failures=[]
            def injected(work,drive,cfg,path,data):
                if path.name in ('R_i000.json','R_o000.json','F_i000.json','F_n000.json'):
                    failures.append(path.name)
                    fake=[sys.executable,'-IB','-c',
                          'import sys,time;sys.stdin.buffer.read();time.sleep(20)']
                    with mock.patch.object(f.store,'_drive_command',side_effect=[fake,old()]):
                        f.store.commit_drive(work,drive,cfg,path,data,mount=Path('/'),timeout=.6)
                else:
                    f.store.commit_drive(work,drive,cfg,path,data,mount=Path('/'))
            f.expire()
            with mock.patch.object(f.store,'publish',injected):
                review,led,_=f.run()
            self.assertEqual(failures,['R_i000.json','R_o000.json','F_i000.json','F_n000.json'])
            self.assertEqual((f.engine.sampled,f.engine.forced),(3,3))
            self.assertEqual(len(review['rows']),3)
            self.assertEqual(len(f.store.reconcile(f.local,f.remote)),13)

    def test_byte_commit_failure_blocks_new_requests(self):
        with Sandbox() as f:
            orig=f.store.publish
            def broken(work,drive,cfg,path,data):
                if path.name=='R_o000.json':
                    (work/store.FENCE).write_bytes(b'{}')
                    raise TimeoutError('test')
                orig(work,drive,cfg,path,data)
            with mock.patch.object(f.store,'publish',broken), self.assertRaises(TimeoutError):
                f.run()
            with self.assertRaises(ValueError):
                f.run()
            self.assertEqual((f.engine.sampled,f.engine.forced),(1,0))

    def test_closed_prefix_still_cannot_change_session(self):
        with Sandbox() as f:
            f.expire()
            f.run()
            f.cfg['session_id']='changed'
            with self.assertRaises(ValueError):
                f.run()
            self.assertEqual((f.engine.sampled,f.engine.forced),(3,3))

    def test_large_aggregate_export(self):
        with Sandbox() as f:
            (f.remote/'ACTIVE').write_bytes(f.cfg['session_id'].encode())
            data=b'A'*(15*1024*1024)
            out=f.drive/(cell.PREFIX_RX+'_receipts.json')
            store.commit_drive(f.work,f.remote,f.cfg,out,data,mount=Path('/'))
            self.assertEqual(out.read_bytes(),data)


if __name__ == '__main__':
    unittest.main()
