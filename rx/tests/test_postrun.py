"""Check the exporters and the independent comparison without creating any result cards."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import test_delivery
from test_worker import PACKAGE, Sandbox

sys.path.insert(0, str(PACKAGE.parent / 'checks'))
import postrun
import rx_cross
import make_result_card as cards


class PostRun(unittest.TestCase):
    def test_replacement_identity(self):
        session = json.loads((PACKAGE.parent / 'data' / 'rx34_summary.json').read_bytes())['session']
        postrun.verify_replacement(session)
        for field in ('release', 'gpu_kind', 'replacement_of', 'excluded_hold_sha256', 'replacement_rule'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                postrun.verify_replacement({**session, field:'different'})
        with self.assertRaises(ValueError):
            postrun.verify_replacement(dict(session, run_id=postrun.cell.RX_PREVIOUS))

    def test_schedule_projection(self):
        plan = postrun.verify_plan(PACKAGE / 'rx_plan.json')
        self.assertEqual(plan['arms'], {'RXGO': ['B0', 'BL', 'BF']})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.json'
            path.write_bytes(postrun.core.raw(dict(plan, alpha=0.5)))
            with self.assertRaises(ValueError):
                postrun.verify_plan(path)

    def test_missing_partial_incident_or_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = lambda suffix: folder / (postrun.PREFIX + suffix)
            r = target('_receipts.json')
            s = target('_summary.json')
            r.touch()
            with self.assertRaises(ValueError):
                postrun.discover(folder)
            s.touch()
            self.assertEqual(postrun.discover(folder), (r,s))
            for marker in (folder / 'ACTIVE', target('_HOLD_x.json'), target('_extra_receipts.json')):
                marker.touch()
                with self.assertRaises(ValueError):
                    postrun.discover(folder)
                marker.unlink()

    def test_exact_sign_and_holm(self):
        # Compare the two independent implementations over a range of counts, including ties.
        for n in (0, 1, 2, 10, 39, 120, 256):
            for ahead in range(n + 1):
                self.assertEqual(float(rx_cross.two_sided_sign(ahead, n-ahead)),
                                 postrun.analyzer.sign_p(ahead, n-ahead))
        for values in ([(5,1), (9,0), (3,1)], [(5,1), (1,5), (0,0)]):
            exact = rx_cross.holm([rx_cross.two_sided_sign(*v) for v in values])
            other = postrun.analyzer.holm([postrun.analyzer.sign_p(*v) for v in values])
            self.assertEqual(list(map(float,exact)),other)

    def test_partial_pair_counts_and_card_rejection(self):
        # Test the protocol using the separately marked replay digest. No study card can be emitted.
        with Sandbox() as f, contextlib.redirect_stdout(io.StringIO()):
            fixture = test_delivery.Delivery()
            f.cfg.update(format=f.c.FORMAT, run_id='a'*32, plan=f.c.PLAN_SHA, base_python='3.12.3',
                         payload_ac31='fixture', payload_rx34='fixture', release='3.2',
                         replacement_of=postrun.cell.RX_PREVIOUS, excluded_hold_sha256=postrun.cell.RX_HOLD_SHA,
                         replacement_rule='one full replay of frozen plan, prior 255 excluded; no pooled claims')
            store, cfg = fixture.bind(f)
            env = dict(device=f.cfg['gpu'], revision=postrun.protocol.REVISION, python='3.12.3')
            cfg['env_sha256'] = f.c.dig(env)
            load = dict(env=env, env_sha256=cfg['env_sha256'], session=cfg,
                        configuration=postrun.protocol.ENGINE)
            for root in (f.local, f.remote):
                (root / 'load_1.json').write_bytes(f.c.raw(load))
            f.expire()
            fixture.finish(f, cfg, store)
            r, s = fixture.publish(f, store)
            plan = PACKAGE / 'rx_plan.json'
            review = postrun.analyzer.load_review(s)
            with self.assertRaises(ValueError):
                postrun.verify_pair(r,s,f.plan)
            with mock.patch.multiple(postrun, ORIGINAL_BASE='fixture', ORIGINAL_RX='fixture'), \
                    mock.patch.object(postrun.analyzer, 'PLAN_SHA', f.c.PLAN_SHA):
                envelope = postrun.verify_pair(r,s,f.plan)
                with self.assertRaises(ValueError):
                    postrun.public_copy(envelope)
            self.assertFalse(review['sampling_complete'])
            results, check = f.tmp / 'temp_analysis.json', f.tmp / 'temp_check.json'
            with mock.patch.object(sys, 'argv', ['analyze', str(r), str(plan), str(PACKAGE.parent/'data'), str(results)]):
                postrun.analyzer.main()
            with mock.patch.object(sys, 'argv', ['cross', str(s), str(plan), str(check)]):
                rx_cross.main()
                with self.assertRaises(FileExistsError):
                    rx_cross.main()
            a,b = [json.loads(p.read_bytes()) for p in (results, check)]
            self.assertFalse(a['primary'] or b['primary'] or a['estimate'])
            for t in b['descriptive_if_incomplete']:
                self.assertFalse({'verdict','p','p_holm'}.intersection(t))
            with self.assertRaises(SystemExit):
                cards.verify_inputs(a,b,envelope)
            with mock.patch.object(cards, 'PLAN_SHA', f.c.PLAN_SHA):
                cards.verify_inputs(a,b,envelope)
                for fault in ('checksum', 'missing', 'count'):
                    changed = deepcopy(b)
                    if fault == 'checksum':
                        changed['review_sha256'] = 'wrong'
                    elif fault == 'missing':
                        changed['descriptive_if_incomplete'].pop()
                    else:
                        changed['descriptive_if_incomplete'][0]['ahead'] += 1
                    with self.assertRaises(SystemExit):
                        cards.verify_inputs(a,changed,envelope)

    def test_comparison_rejects_discrepancies_before_writing(self):
        # Reuse the analyzer's abstract fixture and stop at comparison, before serialization.
        import test_analysis
        case = test_analysis.Analysis()
        case.setUpClass()
        study = case.review()
        study.update(run_id='b'*32, plan=postrun.analyzer.SCHEDULE_SHA)
        session = {key:study[key] for key in ('run_id', 'cap', 'plan', 'arms')}
        session['gpu'] = 'Fixture'
        data = dict(session=session, review=study, complete=True, run_id=study['run_id'],
                    review_sha256=postrun.analyzer.digest(study))
        hist = {v: dict(tasks=[dict(i=i,gb=3) for i in range(40)]) for v in (25,26,27)}
        old = {key: {} for key in [('BF','B0'), ('BF','BL'), ('BL','B0')]}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            base = Path(folder)
            path, a_file, b_file = base/'fixture.json', base/'tmp1.json', base/'tmp2.json'
            path.write_bytes(postrun.core.raw(data))
            for v in hist:
                (base / f'ac{v}.json').write_text(json.dumps(hist[v]))
            plan = PACKAGE / 'rx_plan.json'
            args = ['analyze',str(path),str(plan),folder,str(a_file)]
            with mock.patch.object(sys,'argv',args), mock.patch.object(postrun.analyzer,'HISTORY',dict.fromkeys(hist)), \
                    mock.patch.object(postrun.analyzer,'old_outcomes',return_value=(old,{})):
                postrun.analyzer.main()
            with mock.patch.object(sys,'argv',['cross',str(path),str(plan),str(b_file)]):
                rx_cross.main()
            a,b = [json.loads(p.read_bytes()) for p in (a_file,b_file)]
            with mock.patch.object(cards,'PLAN_SHA',postrun.analyzer.SCHEDULE_SHA):
                cards.verify_inputs(a,b,data)
                for key in ('verdict','p','p_holm','sources','a_hits','ahead'):
                    changed = deepcopy(b)
                    x = changed['primary'][0]
                    x[key] = 'different' if key == 'verdict' else x[key] + 1
                    with self.assertRaises(SystemExit):
                        cards.verify_inputs(a,changed,data)

    def test_public_record_scope(self):
        fields = ('run_id', 'format', 'plan', 'cap', 'arms', 'gpu', 'gpu_kind', 'started_sgt', 'base_python')
        internal = dict.fromkeys(fields + ('session_id', 'supervisor', 'private'))
        record = dict(session=internal, review={}, complete=True, review_sha256='', receipt_root='', run_id='')
        public = postrun.public_copy(record)
        self.assertEqual(set(public['session']), set(fields))
        self.assertIn('session_id', record['session'])
