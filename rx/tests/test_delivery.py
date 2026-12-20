"""Offline integration. No Colab import, GPU, network, model or non-temporary Drive."""
import ast
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
from unittest import TestCase, mock
import zipfile
import tempfile
import shutil
import types

from test_worker import Sandbox, PACKAGE
sys.path.insert(0,str(PACKAGE/'src'))
import build_rx
import rx_cell as cell
import rx_analyze as analyze


class Delivery(TestCase):
    def test_packaged_entry(self):
        fp=PACKAGE/'src'/'rx_cell.py'
        text,book=build_rx.render()
        code=[c for c in book['cells'] if c['cell_type']=='code']
        self.assertEqual(len(code),1)
        self.assertEqual(''.join(code[0]['source']),text)
        self.assertEqual(code[0]['outputs'],[])
        self.assertIsNone(code[0]['execution_count'])
        self.assertEqual(book['metadata']['colab']['gpuType'],'A100')
        env={'__name__':'rx_read_only'}
        exec(compile(text,str(fp),'exec'),env)
        self.assertEqual(base64.b64decode(env['PAYLOAD_AC31']),build_rx.base_payload())
        src=env['rx_prepare']()
        self.addCleanup(shutil.rmtree,src)
        for m in ['rx_core','rx_worker','rx_pf','rx_store','rx_forced']:
            self.assertEqual((src/(m+'.py')).read_bytes(),(PACKAGE/'src'/(m+'.py')).read_bytes())
        self.assertEqual((src/'rx_plan.json').read_bytes(),(PACKAGE/'rx_plan.json').read_bytes())
        self.assertEqual((src/'scripts/rx_setup_gpu.sh').read_text().count('rx_pf.py'),6)
        env['PAYLOAD_AC31']='AAAA'
        with self.assertRaises(ValueError):
            env['rx_prepare']()

    def test_fixed_schedule(self):
        plan=json.loads((PACKAGE/'rx_plan.json').read_bytes())
        old={e['seed'] for panel,sha in analyze.HISTORY.items()
             for e in analyze.read_json(PACKAGE.parent/'data'/('ac%d.json'%panel),sha)['events']}
        new={e['seed'] for e in plan['events']}
        self.assertEqual((len(old),len(new),len(old&new)),(472,256,0))
        self.assertEqual(len({(e['source']) for e in plan['events'] if e['role']=='BL'}),35)

    def test_morning_windows(self):
        m=cell.RX_LIMIT
        self.assertEqual(cell.stamp(m),'2026-12-20T09:23:25+08:00')
        self.assertEqual(cell.stamp(m+3900),'2026-12-20T10:28:25+08:00')
        for gpu,h in [('A100',10)]:
            self.assertEqual(cell.limits(gpu,m-10),(m,m+3900))
            self.assertEqual(cell.limits(gpu,m-14*3600)[0],m-(14-h)*3600)
            for t in [m,m+1]:
                with self.assertRaises(ValueError):
                    cell.limits(gpu,t)
        with self.assertRaises(ValueError):
            cell.limits('T4',m-1)
        with self.assertRaises(ValueError):
            cell.limits('L4',m-1)

    def test_timer_generation(self):
        runtime=mock.Mock()
        lease=cell.Lease(runtime)
        with mock.patch.object(cell.threading,'Timer') as timer,contextlib.redirect_stdout(io.StringIO()):
            lease.arm(time.time()+30)
            early=lease.epoch
            lease.arm(time.time()+60)
            timer.return_value.cancel.assert_called_once()
            lease.release(early)
            runtime.unassign.assert_not_called()
            lease.release()
            lease.release()
            runtime.unassign.assert_called_once()

    def bind(self,f):
        import rx_store as store
        w=f.work
        d=f.remote
        f.local.rmdir()
        w.rmdir()
        d.rmdir()
        if hasattr(f,'cfg'):
            f.cfg.pop('env_sha256',None)
        cell.clean_start(d.parent,w,store)
        cell.reserve(w,d,f.cfg,store,f.c)
        with self.assertRaises(ValueError):
            cell.clean_start(d.parent,w,store)
        env=dict(device=f.cfg['gpu'],test=True)
        cfg=dict(f.cfg,env_sha256=f.c.dig(env))
        f.ledger().put('load_1.json',dict(env=env,env_sha256=cfg['env_sha256'],session=cfg))
        return store,cfg

    def finish(self,f,cfg,store):
        review,_,complete=f.w.run(f.tok,f.engine,types.SimpleNamespace,cfg)
        store.save(f.work/'worker_done.json',f.c.raw(dict(complete=complete,run_id=cfg['run_id'],
                   review_sha256=f.c.dig(review),stopped=review['stopped'],forced_note=review['forced_note'])))
        return review

    def publish(self,f,store):
        with contextlib.redirect_stdout(io.StringIO()):
            return cell.export(f.root,f.work,f.remote,f.cfg,f.w,store,f.c)

    def test_end_to_end(self):
        for gpu,full in [('A100',True),('L4',True),('L4',False)]:
            with self.subTest(gpu=gpu,full=full),Sandbox(gpu) as f:
                store,cfg=self.bind(f)
                if not full:
                    f.expire()
                review=self.finish(f,cfg,store)
                receipts,summary=self.publish(f,store)
                self.assertEqual('_partial_' in receipts.name,not full)
                for path in [receipts,summary,f.remote]:
                    self.assertEqual(analyze.load_review(path),review)
                out=f.tmp/'analysis.json'
                argv=['analyze',str(receipts),str(PACKAGE/'rx_plan.json'),str(PACKAGE.parent/'data'),str(out)]
                with mock.patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):
                    analyze.main()
                result=json.loads(out.read_bytes())
                self.assertEqual(result['sampling_complete'],full)
                self.assertEqual(result['forced']['usable'],full)
                self.assertEqual([t['blocks'] for t in result['primary']],[256,256,208] if full else [])
                with self.assertRaises(ValueError):
                    self.publish(f,store)

    def test_no_stale_worker_or_mismatched_export(self):
        for fault in ['digest','session','old_review','drift','stray']:
            with self.subTest(fault=fault),Sandbox() as f:
                store,cfg=self.bind(f)
                f.expire()
                self.finish(f,cfg,store)
                if fault=='digest':
                    file=f.work/'worker_done.json'
                    file.write_bytes(f.c.raw(dict(json.loads(file.read_bytes()),review_sha256='bad')))
                elif fault=='session':
                    f.cfg.update(session_id='different')
                elif fault=='old_review':
                    f.ledger().put('review.json',{'stale':True})
                elif fault=='drift':
                    f.store.location(f.remote,'R_o001.json').write_bytes(b'{}')
                else:
                    f.ledger().put('R_i710.json',{'ask':'stray'})
                with self.assertRaises(ValueError):
                    self.publish(f,store)
                self.assertFalse(list(f.drive.glob('COMP4901B_RX34R32_*json')))

    def test_safe_single_restart(self):
        for fault in ['boundary','uncertain','midblock','one_copy','no_progress']:
            with self.subTest(fault=fault),Sandbox() as f:
                store,cfg=self.bind(f)
                calls=[]
                original=f.w.Ledger.put
                def broken(ledger,name,record):
                    if fault=='uncertain' and name=='R_o002.json':
                        raise ChildProcessError()
                    if fault=='one_copy' and name=='R_o002.json':
                        store.save(f.local/name,f.c.raw(record))
                        raise ChildProcessError()
                    digest=original(ledger,name,record)
                    if (fault=='boundary' and name=='R_o002.json') or (fault=='midblock' and name=='R_o001.json'):
                        raise ChildProcessError()
                    return digest
                def step(*args):
                    calls.append(args[0])
                    if len(calls)==1:
                        if fault=='no_progress':
                            raise ChildProcessError()
                        with mock.patch.object(f.w.Ledger,'put',broken):
                            f.w.run(f.tok,f.engine,types.SimpleNamespace,cfg)
                    else:
                        f.expire(at=4)
                        self.finish(f,cfg,store)
                with contextlib.redirect_stdout(io.StringIO()):
                    if fault in ('boundary','one_copy'):
                        cell.run_worker(f.root,f.work,f.remote,f.cfg,{},f.w,store,f.c,step)
                        self.assertEqual(f.engine.sampled,6)
                        self.assertEqual(len(calls),2)
                        self.assertEqual(f.engine.calls,f.expected[:6])
                    else:
                        with self.assertRaises((ChildProcessError,ValueError)):
                            cell.run_worker(f.root,f.work,f.remote,f.cfg,{},f.w,store,f.c,step)
                        self.assertEqual(len(calls),1)

    def test_setup_bounded(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cell.time,'sleep'),contextlib.redirect_stdout(io.StringIO()):
            for err, expected in [('connection reset',2),('invalid device',1)]:
                w=Path(tmp)
                calls=[]
                def step(label,cmd,env,src,limit,work):
                    calls.append(limit)
                    (work/(label+'.log')).write_text(err)
                    raise ChildProcessError()
                with self.assertRaises(ChildProcessError):
                    cell.setup_phase('download',{},w,w,time.time()+5000,lambda:None,step)
                self.assertEqual(len(calls),expected)
                self.assertTrue(0 < calls[-1] <= calls[0] <= 1800)

    def test_secondary_failure_keeps_main(self):
        with Sandbox('L4') as f:
            store,cfg=self.bind(f)
            f.engine.force_fail_at=1
            review=self.finish(f,cfg,store)
            self.assertTrue(review['sampling_complete'])
            self.assertFalse(review['force_complete'])
            receipts,summary=self.publish(f,store)
            self.assertIn('_partial_',summary.name)
            self.assertEqual(analyze.load_review(receipts),review)
            out=f.tmp/'analysis.json'
            with mock.patch.object(sys,'argv',['analyze',str(summary),str(PACKAGE/'rx_plan.json'),
                    str(PACKAGE.parent/'data'),str(out)]),contextlib.redirect_stdout(io.StringIO()):
                analyze.main()
            result=json.loads(out.read_bytes())
            self.assertFalse(result['forced']['usable'])
            self.assertEqual(len(result['primary']),3)

    def test_active_and_old_exports(self):
        with Sandbox() as f:
            import rx_store as store
            other=f.tmp/'fresh'
            with self.assertRaises(ValueError):
                cell.clean_start(f.drive,other,store)
            f.remote.rmdir()
            (f.drive/'COMP4901B_RX34R32_summary.json').write_bytes(b'{}')
            with self.assertRaises(ValueError):
                cell.clean_start(f.drive,other,store)

    def test_bounded_release_retry(self):
        runtime=mock.Mock()
        runtime.unassign.side_effect=[RuntimeError(),RuntimeError(),None]
        lease=cell.Lease(runtime)
        with mock.patch.object(cell.time,'sleep'),contextlib.redirect_stdout(io.StringIO()):
            lease.release()
            lease.release()
        self.assertEqual(runtime.unassign.call_count,3)
        self.assertTrue(lease.closed)

    def test_notebook_confirmation_and_release(self):
        """Only a fake Colab harness. Never execute a child command or touch real /content."""
        import rx_core as core
        import rx_store as store
        for word,mode in [('unexpected','cancel'),('','cancel'),('RXGO','fail'),('RXGO','ok')]:
            with self.subTest(mode=mode,word=word), tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
                root=Path(tmp)
                drive=root/'drive'/'MyDrive'
                drive.mkdir(parents=True)
                w=root/'tt34_rx'
                worker=mock.Mock(F_GRACE=2700,W=w,D=drive/'COMP4901B_RX34R32')
                pf=mock.Mock()
                pf.probe_gpu.return_value=('NVIDIA A100-SXM4-40GB','A100')
                pf.pick_python.return_value=('/mock/python','3.12.3')
                colab=types.ModuleType('google.colab')
                colab.drive=mock.Mock()
                colab.runtime=mock.Mock()
                google=types.ModuleType('google')
                google.colab=colab
                scripts=types.ModuleType('scripts')
                scripts.hostcheck=mock.Mock()
                stack.enter_context(mock.patch.dict(sys.modules,{'google':google,'google.colab':colab,
                    'rx_pf':pf,'scripts':scripts,'rx_worker':worker,'rx_core':core,'rx_store':store}))
                stack.enter_context(mock.patch.dict(os.environ))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                stack.enter_context(mock.patch('subprocess.Popen',side_effect=AssertionError('no subprocess allowed')))
                fake_os=types.SimpleNamespace(environ=os.environ, getpid=lambda:112,fsync=os.fsync,
                                              path=types.SimpleNamespace(ismount=lambda path:True))
                env={'__name__':'no_auto_start'}
                entry=build_rx.render()[0]
                exec(compile(entry,'notebook','exec'),env)
                stack.enter_context(mock.patch.object(store, 'commit_drive',
                                    side_effect=lambda w,d,cfg,p,data: store.save(p,data)))
                env.update(approve_replacement=mock.Mock(),rx_prepare=lambda:PACKAGE,sys=types.SimpleNamespace(modules={},path=[]),
                           Path=lambda p:root/Path(p).name,os=fake_os, input=lambda prompt:word,
                           builtins=types.SimpleNamespace(),threading=mock.Mock(Lock=cell.threading.Lock),
                           time=types.SimpleNamespace(time=lambda:cell.RX_LIMIT-30000),
                           setup_phase=mock.Mock(),run_worker=mock.Mock(),export=mock.Mock(),
                           incident=mock.Mock())
                if mode=='fail':
                    env['setup_phase'].side_effect=ValueError('synthetic failure')
                    with self.assertRaisesRegex(ValueError,'synthetic failure'):
                        env['run_rx34']()
                    env['incident'].assert_called_once()
                else:
                    env['run_rx34']()
                if mode=='cancel':
                    self.assertFalse(w.exists())
                    env['setup_phase'].assert_not_called()
                if mode=='ok':
                    self.assertEqual(env['setup_phase'].call_count,2)
                    self.assertFalse((worker.D/'ACTIVE').exists())
                    env['export'].assert_called_once()
                self.assertEqual(env['run_worker'].call_count,int(mode=='ok'))
                colab.runtime.unassign.assert_called_once()
                colab.drive.flush_and_unmount.assert_called_once()
                with self.assertRaises(RuntimeError):
                    env['run_rx34']()
                colab.runtime.unassign.assert_called_once()

    def test_probe_circuit_break(self):
        with Sandbox() as f:
            f.expire(at=4)
            send=f.engine.generate
            attempts=[]
            def broken(requests,params,use_tqdm=False):
                if params[0].temperature==0:
                    attempts.append(1)
                    raise RuntimeError('simulated unavailable engine')
                return send(requests,params,use_tqdm)
            f.engine.generate=broken
            review,_,complete=f.run()
            self.assertFalse(complete)
            self.assertEqual(len(attempts),3)
            self.assertEqual(len(review['rows']),6)
            self.assertEqual(review['forced_note'],'three consecutive probe failures')
            self.assertFalse(review['force_complete'])

    def test_failed_export_preserves_hold_snapshot(self):
        with Sandbox() as f:
            store,cfg=self.bind(f)
            f.engine.fail_at=2
            with self.assertRaises(RuntimeError):
                self.finish(f,cfg,store)
            with mock.patch.object(cell.os.path,'ismount',return_value=True),contextlib.redirect_stdout(io.StringIO()):
                cell.incident(f.work,f.remote,f.cfg,store,f.c,RuntimeError())
            hold=json.loads(next(f.drive.glob('COMP4901B_RX34R32_HOLD_*.json')).read_bytes())
            self.assertFalse(hold['complete'])
            self.assertEqual(hold['pending'],['R_i001.json'])
            self.assertEqual(base64.b64decode(hold['local_base64']['R_o000.json']),f.store.location(f.remote,'R_o000.json').read_bytes())
            self.assertFalse(list(f.drive.glob('*_summary.json')))
