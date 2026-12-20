"""Offline checks. Run python3 -IB legacy/test_cap_effect27.py. No model or fitting."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_effect27 as c


def fixture():
    tasks = [dict(source='family_%d'%i, i=i) for i in range(16)]
    head = {'paired_'+str(s): [.75]*16 for s in c.SEEDS}
    events = []
    def add(i, f, k, **kw):
        e = dict(index=len(events), i=i, fold=f, role=k, input_tokens=100,
                 output_tokens=1 if k=='C' else 100, seconds=1., **kw)
        e['seed'] = c.seed(27, e)
        events.append(e)
    for cell in sorted(c.CELLS):
        for i in range(16):
            add(i, -1, 'C', cell=cell, z=0., fork=0)
    for f in range(2):
        for i in range(16):
            for k in (('A','B0','BF') if (i+f)%2==0 else ('A','BF','B0')):
                add(i, f, k, finish='stop', valid=True, hit=1)
    return dict(version=27, tasks=tasks, predictions=head, events=events)


def pattern(s):
    return {k:dict(finish='length' if v=='L' else 'stop', hit=int(v=='1'))
            for k,v in zip(c.ROLES,s, strict=True)}


def clip(e):
    e.update(finish='length', valid=False, hit=0, output_tokens=c.CAP)


class CheckBounds(unittest.TestCase):
    def test_shared_A(self):
        vals = c.possibilities(pattern('L11'), c.ROLES, False)
        self.assertEqual(vals, {(0,0),(1,1)})
        self.assertEqual(c.aggregate([vals, vals], [.99], [.1])['paired_minus_legacy_pp'], [0,0])
        self.assertEqual(c.possibilities(pattern('0LL'), c.ROLES, True), {(0,0)})
        self.assertEqual(c.possibilities(pattern('1L0'), c.ROLES, True), {(0,0),(1,0)})

    def test_quotation(self):
        self.assertEqual(c.possibilities(pattern('L10'), ('A',), False), {(0,0),(1,0)})
        self.assertEqual(c.possibilities(pattern('L10'), ('A',), True), {(0,0),(1,0),(1,1)})
        self.assertEqual(c.possibilities(pattern('L11'), ('A',), True), {(0,0),(1,0),(1,1)})
        self.assertEqual(c.possibilities(pattern('L11'), ('B0','BF'), True), {(0,0)})
        self.assertEqual(c.possibilities(pattern('1LL'), ('A',), True), {(0,0)})

    def test_reversed_round_wins(self):
        choices = [{(1,0)}, {(0,1)}, {(0,1)}, {(1,0)}]
        out = c.aggregate(choices, [.2,.8], [.4,.6])
        self.assertEqual(out['hindsight_extra_over_best_constant_pp'], [0,0])
        self.assertEqual(out['paired_minus_legacy_pp'], [0,0])

    def test_cartesian_reference(self):
        # Compare an exhaustive whole-table search to the additive bounds and DP.
        p, q = [.1,.9], [.75,.2]
        for extend, quote in c.SCENARIOS.values():
            choices = [c.possibilities(pattern(s),extend,quote) for s in ('1L0','L11','LLL','1LL')]
            out = c.aggregate(choices,p,q)
            refs=[]
            totals=set()
            for rows in product(*choices):
                x, y = map(sum, zip(*rows))
                totals.add((x,y))
                best_sum = sum(max(map(sum,zip(*rows[i:i+2]))) for i in (0,2))
                paired,legacy=[sum(v[j//2]*a+(1-v[j//2])*b for j,(a,b) in enumerate(rows))*25
                               for v in (p,q)]
                refs.append(dict(fork_hits=x, pass_hits=y, fork_minus_pass_pp=25*(x-y),
                                 paired_percent=paired,legacy_percent=legacy,paired_minus_legacy_pp=paired-legacy,
                                 best_constant_hits=max(x,y),
                                 hindsight_extra_over_best_constant_pp=25*(best_sum-max(x,y))))
            for k in refs[0]:
                for fn,actual in zip([min,max],out[k]):
                    self.assertAlmostEqual(actual,fn(r[k] for r in refs),places=11)
            self.assertEqual(totals, {(int(k),v) for k,a in out['attainable_hit_totals_by_fork_hits'].items()
                                      for v in a})

    def test_no_cuts(self):
        d = fixture()
        d['events'][81]['hit'] = 0
        d['events'][81]['valid'] = False
        x=c.analyze(d)
        self.assertEqual(x['observed']['paired_minus_legacy_pp'],-25/32)
        for r in x['sensitivity'].values():
            for key,v in x['observed'].items():
                self.assertEqual(r[key],[v,v])
        for z in x['output_cost']['longer_caps'].values():
            self.assertEqual(z['max_extra_output_if_quote_changes'],0)

    def test_cost_and_eligibility(self):
        d=fixture()
        clip(d['events'][80]);clip(d['events'][81])
        out=c.analyze(d)
        self.assertEqual(out['patterns'], {'LL1':1,'111':31})
        s=out['sensitivity']
        self.assertEqual(s['B_only']['fork_hits'],[31,31])
        self.assertEqual(s['A_only_fixed_quote']['pass_hits'],[31,32])
        self.assertEqual(s['A_only_fixed_quote']['fork_hits'],[31,31])
        cst=out['output_cost']['longer_caps']['2048']
        self.assertEqual(cst['max_extra_output_fixed_quote'],1024)
        self.assertEqual(cst['max_extra_output_if_quote_changes'],1024+2048-100)
        self.assertAlmostEqual(cst['fixed_quote_increment_linear_s'],2/3)
        self.assertEqual(cst['full_collection_limit_increment'],96*512)

    def test_malformed(self):
        for bad in ('missing', 'bad_seed', 'order', 'invalid_cut', 'wrong_B','not_complete'):
            d = fixture()
            ev=d['events']
            if bad=='missing':ev.pop()
            if bad=='bad_seed':ev[81]['seed']+=1
            if bad=='order':
                a,b=ev[129:131]
                a['role'],b['role']=b['role'],a['role']
            if bad=='invalid_cut':ev[81]['finish']='length'
            if bad=='wrong_B':ev[82]['i']=3
            if bad=='not_complete':d['status']='interrupted_no_primary'
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    c.analyze(d)
        with self.assertRaises(ValueError):
            c.analyze(fixture(),caps=[1536])

    def test_partial_cli_no_output(self):
        d=fixture();d['events']=d['events'][:92]
        stdout,stderr=StringIO(),StringIO()
        with patch.object(c,'read',return_value=d),patch.object(sys,'argv',['cap_effect27.py','dummy']),\
               redirect_stdout(stdout), redirect_stderr(stderr),self.assertRaises(SystemExit):
            c.main()
        self.assertEqual(stdout.getvalue(),'')
        self.assertIn('incomplete panel',stderr.getvalue())

    def test_calibration(self):
        here=Path(__file__).resolve().parent
        paths=[here.parent/'data/ac26.json']
        file=next((f for f in paths if f.is_file()), None)
        if file is None:
            self.skipTest('no local calibration file')
        result=c.analyze(c.read(file))
        self.assertAlmostEqual(result['observed']['paired_minus_legacy_pp'],.006902643609385181)
        self.assertEqual(result['if_all_clips_succeed_fixed_quote']['fork_hits'],32)
        self.assertEqual(result['if_all_clips_succeed_fixed_quote']['pass_hits'],32)
        self.assertEqual(result['if_all_clips_succeed_fixed_quote']['paired_minus_legacy_pp'],0.)
        self.assertEqual(result['sensitivity']['B_only']['fork_hits'],[19,26])
        self.assertEqual(result['sensitivity']['B_only']['pass_hits'],[20,26])
        self.assertEqual(result['sensitivity']['both_fixed_quote']['fork_minus_pass_pp'],[-37.5,31.25])
        self.assertEqual(result['sensitivity']['both_changed_quote']['fork_minus_pass_pp'],[-37.5,37.5])


if __name__ == '__main__':
    unittest.main()
