"""Offline analysis tests. All new outcomes are synthetic."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import rx_analyze as a


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = a.read_json(ROOT / 'rx_plan.json', a.SCHEDULE_SHA)
        cls.keys = {(e['panel'], e['i']): '3' for e in cls.plan['events']}

    def review(self, n=720):
        rows = [dict(e, key='3', value='3', correct=True, valid=True, tokens=10, seconds=0.1,
                     finish='stop', reads=[dict(kind='own', w=5, error=False, strict='3')])
                for e in self.plan['events'][:n]]
        return dict(format='RX34-v3', tag='RX34', cap=4096, arms=self.plan['arms']['RXGO'],
                    plan=a.PLAN_SHA, planned=720, in_scope=720, run_id='test', rows=rows,
                    stopped=None, bl=dict(enabled=True, skipped=[]), ac25_available=True,
                    sampling_complete=n == 720, force_complete=n == 720)

    def test_plan_and_prefix(self):
        blocks = a.validate(self.review(), self.plan, self.keys)
        self.assertEqual(len(blocks), 256)
        common = [g for g in blocks if 'BL' in g]
        self.assertEqual(len(common), 208)
        self.assertEqual(len({g['BL']['source'] for g in common}), 35)
        review = self.review()
        for n in range(720, -1, -1):
            prefix = a.validate(review, self.plan, self.keys)
            expected = self.plan['events'][n]['block'] if n<720 else 256
            self.assertEqual(len(prefix), expected)
            if n:
                review.update(sampling_complete=False, force_complete=False)
                review['rows'].pop()

    def test_bad_scope(self):
        for kw in [dict(plan='wrong'), dict(arms=['B0','BF']), dict(ac25_available=False),
                   dict(bl=dict(enabled=False)), dict(sampling_complete=True), dict(cap=1024)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                a.validate(dict(self.review(4), **kw), self.plan, self.keys)

    def test_bad_rows(self):
        for kw in [dict(seed=0), dict(index=1), dict(source='bad'), dict(role='BF'), dict(valid=1),
                   dict(correct=False), dict(key='5'), dict(finish='length'), dict(tokens=0)]:
            r = self.review(5)
            r['rows'][0].update(kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                a.validate(r, self.plan, self.keys)
        r = self.review(5)
        r['rows'][1] = r['rows'][0]
        with self.assertRaises(ValueError):
            a.validate(r, self.plan, self.keys)

    def test_force_coverage(self):
        rows = self.review(10)['rows']
        eligible = lambda: a.check_probes(rows, 4096, True, True)[0]['usable']
        self.assertTrue(eligible())
        rows[0]['reads'][0]['strict'] = None
        self.assertTrue(eligible())
        rows[1]['reads'][0]['strict'] = '4'
        self.assertFalse(eligible())
        rows[1]['reads'][0]['strict'] = '3'
        rows[0]['reads'] *= 2
        self.assertFalse(eligible())
        del rows[0]['reads']
        self.assertFalse(eligible())
        rows[0]['reads'] = [dict(kind='own', error=True, w=None)]
        self.assertFalse(eligible())
        rows[0].update(finish='length', tokens=4096, valid=False, value=None, correct=False,
                       reads=[dict(kind='base', w=1520, error=False, strict=None)])
        self.assertFalse(eligible())
        rows[0]['reads'].append(dict(kind='cap', w=4080, error=False, strict='3'))
        self.assertTrue(eligible())
        self.assertFalse(a.check_probes(rows, 4096, True, False)[0]['usable'])
        self.assertFalse(a.check_probes(rows, 4096, False, True)[0]['usable'])
        rows[0]['reads'][0]['error'] = True
        self.assertFalse(eligible())

    def test_endpoints(self):
        x, y, z = self.review(3)['rows']
        x['tokens'], y['tokens'], z['tokens'] = 1536, 1537, 1550
        self.assertEqual(a.hit(x, 1536), 1)
        self.assertEqual(a.hit(z, 1536), 0)
        self.assertEqual(a.ttf(y,1536), a.ttf(z,1536))
        self.assertEqual(a.sign_p(0,0), 1)
        self.assertEqual(a.sign_p(0,5), .0625)
        self.assertEqual(a.holm([.02, .01, .025]), [.04, .03, .04])
        d = dict(z=[1], a=[-1,0], b=[0])
        self.assertEqual(a.source_level(d, 200), a.source_level(dict(reversed(list(d.items()))), 200))

    def test_sealed_receipt_and_folder(self):
        review = self.review(3)
        data = {'review.json': review,
                'pre.json': {k:review[k] for k in ('plan','run_id','arms','cap')}}
        for i, row in enumerate(review['rows']):
            ask = dict(event=self.plan['events'][i], spec=dict(max_tokens=4096, seed=row['seed']))
            data['R_i%03d.json'%i] = dict(ask=ask)
            data['R_o%03d.json'%i] = dict(key='3', score={k:row[k] for k in ('valid','value','correct')},
                                        response=dict(ids=[42]*10, finish='stop'))
            data['F_n%03d.json'%i] = dict(reads=[dict(kind='own', w=5, read=dict(strict='3'))])
        data['run.json'] = data['pre.json'].copy()
        data['load_1.json'] = {'session': {'session_id':'t'}}
        for i in range(3):
            for prefix,suffix in [('R_i','R_o'),('F_i','F_n')]:
                intent = data.setdefault(prefix+'%03d.json'%i,{})
                intent.update(run_id='test',session_id='t')
                if prefix=='F_i':
                    intent['response_sha256'] = a.digest(data['R_o%03d.json'%i])
                data[suffix+'%03d.json'%i].update(run_id='test',session_id='t',intent_sha256=a.digest(intent))
        inv = {k:a.digest(v) for k,v in data.items()}
        data['complete.json'] = dict(complete=False, root=a.digest(inv), inventory=inv)
        with tempfile.TemporaryDirectory() as folder:
            for name, obj in data.items():
                (Path(folder)/name).write_text(json.dumps(obj))
            self.assertEqual(a.load_review(folder), review)
            path = Path(folder)/'receipts.json'
            path.write_text(json.dumps(data))
            self.assertEqual(a.load_review(path), review)
            data['R_i000.json']['ask']['spec']['seed'] += 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                a.load_review(path)
            inv['R_i000.json'] = a.digest(data['R_i000.json'])
            data['complete.json']['root'] = a.digest(inv)
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                a.load_review(path)

    def test_summary_and_cli(self):
        for n, cap in [(5,4096), (720,4096), (720,1536)]:
            review = self.review(n)
            review['cap'] = cap
            session = {f: review[f] for f in ('run_id','arms','cap')}
            summary = dict(review=review, session=session, complete=n==720, review_sha256=a.digest(review))
            with tempfile.TemporaryDirectory() as folder:
                path, output = Path(folder)/'summary.json', Path(folder)/'out.json'
                path.write_text(json.dumps(summary))
                self.assertEqual(a.load_review(path), review)
                argv = ['analysis', str(path), str(ROOT/'rx_plan.json'), folder, str(output)]
                hist = {v: dict(tasks=[dict(i=i,gb=3) for i in range(40)]) for v in (25,26,27)}
                old = {p: {} for p in [('BF','B0'),('BF','BL'),('BL','B0')]}
                with patch.object(sys, 'argv', argv), patch.object(a,'HISTORY', {v:None for v in hist}), \
                     patch.object(a, 'old_outcomes', return_value=(old, {})), contextlib.redirect_stdout(io.StringIO()):
                    for v in hist:
                        (Path(folder)/('ac%d.json'%v)).write_text(json.dumps(hist[v]))
                    a.main()
                out = a.read_json(output)
                self.assertEqual(len(out['primary']), 3 if n==720 else 0)
                self.assertEqual(out['descriptive_only'], n!=720)
                self.assertEqual(out['predictions']['P5']['eligible'], n==720 and cap==4096)
                if n < 720:
                    self.assertEqual(out['budget'], [])
                    self.assertEqual(out['estimate'], {})
                    self.assertEqual(len(out['whole_block_counts']), 3)
                else:
                    self.assertEqual(out['budget'][-1]['budget'], cap)
                if n==720:
                    self.assertEqual([x['blocks'] for x in out['primary']], [256,256,208])
                    self.assertEqual(out['budget'][0]['bf_b0']['blocks'], 208)
                    self.assertEqual(out['budget'][0]['bf_b0_all_pairs']['blocks'], 256)
                summary['review']['rows'].pop()
                path.write_text(json.dumps(summary))
                with self.assertRaises(ValueError):
                    a.load_review(path)


if __name__ == '__main__':
    unittest.main()
