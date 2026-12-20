"""Regression checks for the historical paired-head offset ablation."""
import sys
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation as ab
from dataset import SEEDS, read


class OffsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = ab.analyze()

    def test_fit_inputs(self):
        data, probes, triples = read(25)
        with patch.object(ab.head, 'fit', wraps=ab.head.fit) as fit:
            ab.fit_heads()
        self.assertEqual(fit.call_count, 6)
        seeds = []
        for call in fit.call_args_list:
            rows, kind, seed, *offsets = call.args
            seeds.append((seed, bool(offsets)))
            self.assertEqual(kind, 'paired')
            self.assertEqual(len(rows), 16)
            if offsets:
                self.assertEqual(offsets[0], [p['legacy']['z'] for p in probes[:16]])
            for i, row in enumerate(rows):
                task, obs = data['tasks'][i], triples[i, 0]
                a = obs['A']['hit']
                self.assertEqual(row, dict(A=task['A'], B=task['B'],
                                           x=a*obs['B0']['hit'], y=a*obs['BF']['hit']))
        self.assertCountEqual(seeds, [(s, flag) for s in SEEDS for flag in (True, False)])

    def test_panels_and_saved_forecasts(self):
        self.assertEqual(self.tables['AC25_train']['state_ids'], list(range(16)))
        self.assertEqual(self.tables['AC25_dev']['state_ids'], list(range(16, 24)))
        self.assertEqual(sum(t['saved_checked'] for t in self.tables.values()), 120)
        for name, t in self.tables.items():
            if name != 'AC25_train':
                self.assertLess(t['max_prediction_error'], 2e-10)
            self.assertEqual(set(t['cells']), {'11', '10', '01', '00'})
            for row in t['cells'].values():
                self.assertEqual(set(row['by_seed']), set(SEEDS))
                self.assertAlmostEqual(row['joint'], mean(r['joint'] for r in row['by_seed'].values()))
                self.assertAlmostEqual(row['vs_original'], row['rate_change'] + row['allocation_change'])

    def test_early_panels(self):
        for r in self.tables['AC25_dev']['cells'].values():
            self.assertEqual(r['joint'], .75)
            self.assertEqual(r['vs_same_rate'], 0)
        self.assertAlmostEqual(self.tables['AC25_train']['cells']['00']['joint'], .822835080111, 10)
        self.assertAlmostEqual(self.tables['AC26']['cells']['00']['joint'], .615174722210, 10)

    def test_four_holdout_scores(self):
        t = self.tables['AC27R']
        self.assertEqual((t['fork'], t['pass_full'], t['balanced']), (11/32, 15/32, 13/32))
        for key, joint in [('11', .343793263940), ('10', .400201305926),
                           ('01', .342878874208), ('00', .370835992764)]:
            self.assertAlmostEqual(t['cells'][key]['joint'], joint, 10)
        c = t['cells']['00']
        self.assertAlmostEqual(c['fork_rate'], .563400452380, 10)
        self.assertAlmostEqual(c['vs_same_rate'], -.027488950688, 10)
        self.assertAlmostEqual(c['rate_change'], .049612371644, 10)
        self.assertAlmostEqual(c['allocation_change'], -.022569642820, 10)
        self.assertAlmostEqual(c['vs_original'], .027042728825, 10)
        self.assertAlmostEqual(c['vs_prompt'], .026969669283, 10)

    def test_invalid_inputs(self):
        for bad in ([], [0, 1], [-.1], [float('nan')]):
            with self.assertRaises(ValueError):
                ab.score(bad, [1], [0])
        with self.assertRaises(ValueError):
            ab.panel(27, {}, train=True)


if __name__ == '__main__':
    unittest.main()
