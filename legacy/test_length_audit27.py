"""Run python3 -IB legacy/test_length_audit27.py alongside length_audit27.py."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import length_audit27 as m

AC26 = ROOT.parent/'data/ac26.json'


def fixture():
    """An artificial complete AC27-shaped table. No held-out data are used."""
    tasks = [dict(i=i, source='synthetic_'+str(i), A='1+1', B='1+2', ga=2, gb=3, near=i < 8)
             for i in range(16)]
    predictions = {f'{k}_{s}':[0.5]*16 for k in ('outcome', 'paired') for s in (94391, 196613, 541349)}
    events = []
    def add(i, fold, role, **fields):
        e = dict(index=len(events), role=role, i=i, fold=fold, seconds=1., input_tokens=100,
                 output_tokens=1 if role == 'C' else 100, **fields)
        key = json.dumps(['AC27', 'sample', i, fold, role[0], e.get('cell')], separators=(',', ':'))
        e['seed'] = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2**31)
        events.append(e)
    for i in range(16):
        for cell in sorted(m.CELLS):
            add(i, -1, 'C', cell=cell, fork=0, z=0.)
    for f in range(2):
        for i in range(16):
            for role in (('A', 'B0', 'BF') if (i+f)%2 else ('A', 'BF', 'B0')):
                add(i, f, role, finish='stop', valid=True, hit=1)
    return dict(version=27, tasks=tasks, events=events, predictions=predictions)


def run_cli(path):
    return subprocess.run([sys.executable, '-IB', str(ROOT/'length_audit27.py'), str(path)],
                          capture_output=True, text=True)


class LengthChecks(unittest.TestCase):
    def test_original(self):
        run = run_cli(AC26)
        self.assertEqual(run.returncode, 0, run.stderr)
        panel = json.loads(run.stdout)
        base = panel['all_roles']['1536']
        self.assertEqual(panel['B_only']['1536'], base)
        self.assertEqual([base['roles'][r]['hit'] for r in m.ROLES], [26, 20, 22])
        self.assertEqual([base['roles'][r]['length'] for r in m.ROLES], [6, 12, 10])
        self.assertEqual(base['pooled']['cells'], {'both':18, 'neither':11, 'fork':1, 'pass':2})
        self.assertEqual(base['pooled']['joint_wins_by_losing_B_reason'], {'fork':{'length':1}, 'pass':{'length':2}})
        self.assertEqual(base['pooled']['B_wins_masked_by_A_reason'], {'fork':{}, 'pass':{'length':1}})
        self.assertEqual(base['rounds']['single_winner_round'], [1, 9, 14])
        self.assertFalse(base['rounds']['opposite_winners'] or base['rounds']['repeated_winner'])
        self.assertEqual(panel['all_roles']['1024']['rounds']['opposite_winners'], [7])
        for mode, expected in [
                ('all_roles', [(5,4), (7,10), (10,14), (15,19), (19,20)]),
                ('B_only', [(5,5), (7,11), (10,14), (15,19), (19,20)])]:
            summaries = [panel[mode][str(t)]['pooled'] for t in m.CAPS]
            self.assertEqual([(d['fork_hits'], d['pass_hits']) for d in summaries], expected)

    def test_eos_and_quotation(self):
        data = fixture()
        rows = m.validate(data)
        rows[0,0]['A']['output_tokens'] = 513
        rows[0,0]['BF']['output_tokens'] = 512
        rows[0,0]['B0']['output_tokens'] = 1536
        rows[1,0]['B0'].update(finish='length', output_tokens=1536, hit=0, valid=False)
        panel = m.analyze(data)
        base = panel['all_roles']['1536']
        self.assertEqual(base['roles']['B0']['eos_at_cap'], 1)
        self.assertEqual(base['roles']['B0']['length_total'], 1)
        both = panel['all_roles']['512']
        bonly = panel['B_only']['512']
        self.assertEqual(both['cases'][0]['states'], ['cut_stop', 'cut_stop', 'hit'])
        self.assertEqual(both['cases'][0]['joint'], 'neither')
        self.assertEqual(bonly['cases'][0]['joint'], 'pass')
        self.assertEqual(both['roles']['BF']['eos_at_cap'], 1)
        self.assertEqual(both['A_outputs_shortened_with_frozen_BF'], 1)
        self.assertEqual(bonly['A_outputs_shortened_with_frozen_BF'], 0)
        self.assertEqual(both['roles']['BF'], bonly['roles']['BF'])
        self.assertEqual(both['roles']['B0']['length_total'], 2)
        self.assertEqual(both['roles']['B0']['lost_hits'], 1)
        self.assertEqual(both['roles']['B0']['output_tokens'], 30*100+2*512)

    def test_wrong_format_reversal_masking(self):
        data = fixture()
        rows = m.validate(data)
        rows[0,0]['BF'].update(hit=0, valid=False)
        rows[0,1]['B0'].update(hit=0)
        for f in range(2):
            rows[1,f]['B0'].update(hit=0, valid=False)
        rows[2,0]['A'].update(hit=0)
        rows[2,0]['BF'].update(hit=0, valid=False)
        base = m.analyze(data)['B_only']['1536']
        self.assertEqual(base['pooled']['joint_wins_by_losing_B_reason'],
                         {'fork':{'format':1}, 'pass':{'wrong':1,'format':2}})
        self.assertEqual(base['pooled']['B_wins_masked_by_A_reason']['fork'], {'wrong':1})
        self.assertEqual(base['rounds']['opposite_winners'], [0])
        self.assertEqual(base['rounds']['repeated_winner'], [1])
        self.assertEqual(base['rounds']['joint_changes'][0]['role_hit_changes'],
                         {'B0':'hit->wrong', 'BF':'format->hit'})
        self.assertEqual(base['rounds']['joint_transitions']['neither->both'], 1)

    def test_invariants(self):
        panel = m.analyze(m.read(AC26))
        for mode in ('all_roles', 'B_only'):
            for v in panel[mode].values():
                for r in v['roles'].values():
                    self.assertEqual(sum(r[k] for k in m.STATES), 32)
                    self.assertEqual(r['length_total']+r['retained_stop'], 32)
                self.assertEqual(sum(v['rounds']['joint_transitions'].values()), 16)
                self.assertEqual(sum(v['joint_baseline_to_cap'].values()), 32)
                for k in m.ARMS:
                    self.assertEqual(sum(v['pooled']['joint_wins_by_losing_B_reason'][k].values()),
                                     v['pooled']['cells'][k])
                    self.assertEqual(sum(w[k+'_hits'] for w in v['by_round']), v['pooled'][k+'_hits'])

    def test_reject_malformed(self):
        for mutate in (lambda d:d.update(status='interrupted'),
                       lambda d:d['tasks'].pop(),
                       lambda d:d['predictions']['outcome_94391'].pop(),
                       lambda d:d['events'].pop(5),
                       lambda d:d['events'].pop(),
                       lambda d:d['events'][0].update(fork=3),
                       lambda d:d['events'][80].update(finish='length', valid=False, hit=0),
                       lambda d:d['events'][80].update(finish='length', output_tokens=1536),
                       lambda d:d['events'][80].update(hit=True),
                       lambda d:d['events'][80].update(seconds=float('nan')),
                       lambda d:d['events'][81].update(seed=1),
                       lambda d:d['events'][81].update(role='B0'),
                       lambda d:d['events'][81].update(valid=False)):
            d = fixture()
            mutate(d)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                m.analyze(d)

    def test_cli_refuses_partial_and_corrupt(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'synthetic.json'
            data = fixture()
            data['events'] = data['events'][:92]
            path.write_text(json.dumps(data))
            result = run_cli(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            path.write_text(json.dumps(fixture()))
            path.with_name('SHA256SUMS').write_text('0'*64+'  synthetic.json\n')
            result = run_cli(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('checksum', result.stderr)


if __name__ == '__main__':
    unittest.main()
