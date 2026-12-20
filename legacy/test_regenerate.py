"""Offline tests. The tokenizer, sampling parameters and model below are fakes."""
import contextlib
import io
import json
import math
import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace as Object
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regenerate as g
import protocol_files


class Fake:
    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        if not add_generation_prompt or enable_thinking:
            raise ValueError('template options')
        message = messages[0]['content']
        if tokenize:
            return [123, 456]
        self.messages.append(message)
        return g.p.render(message)

    def encode(self, rendered, add_special_tokens, truncation):
        if add_special_tokens or truncation:
            raise ValueError('unexpected tokenization')
        return [123, 456]

    def generate(self, prompts, params, use_tqdm):
        spec, = params
        if spec.max_tokens == 1:
            logs = {15: Object(logprob=math.log(.25)), 16: Object(logprob=math.log(.75))}
            out = Object(text='1', token_ids=[16], finish_reason='length', logprobs=[logs])
        else:
            out = Object(text='work <A>\nFINAL = 1', token_ids=[16, g.p.EOS], finish_reason='stop')
        return [Object(prompt_token_ids=prompts[0]['prompt_token_ids'], outputs=[out])]


class ReplicationTests(unittest.TestCase):
    def test_default_dry_run(self):
        with patch.object(sys, 'argv', ['regenerate.py']), patch.object(g, 'run') as live:
            with contextlib.redirect_stdout(io.StringIO()) as text:
                g.main()
            live.assert_not_called()
        self.assertIn('792 requests', text.getvalue())
        self.assertIn('Dry run only', text.getvalue())

    def test_explicit_opt_in(self):
        with patch.object(g, 'run') as live, contextlib.redirect_stderr(io.StringIO()):
            with patch.object(sys, 'argv', ['regenerate.py', '--run']), self.assertRaises(SystemExit):
                g.main()
            live.assert_not_called()

    def test_order_and_scope(self):
        for key, n in [('25', 120), ('26', 176), ('27', 176), ('28', 304), ('31', 368), ('all', 792)]:
            jobs = g.plan(key)
            self.assertEqual(len(jobs), n)
            self.assertTrue(all(not {'z', 'hit', 'finish', 'fork', 'valid'} & e.keys() for e, _ in jobs))
        self.assertEqual([e['panel'] for e, _ in g.plan('28')], [27]*176 + [28]*128)

    def test_mock_pipeline_and_digit_reversal(self):
        fake = Fake()
        jobs = g.plan('all')
        out = list(g.collect(jobs, (fake, fake, Object)))
        self.assertEqual(len(out), 792)
        for row, msg, (e, task) in zip(out, fake.messages, jobs, strict=True):
            role = e['role']
            self.assertEqual(row['spec']['seed'], e['seed'])
            if role == 'C':
                sign = -1 if e['cell'].startswith('d0') else 1
                self.assertAlmostEqual(row['z'], sign * math.log(3))
                self.assertEqual(row['fork'], int(sign > 0))
            else:
                self.assertEqual(row['hit'], int(task['ga' if role == 'A' else 'gb'] == 1))
                if role != 'A':
                    self.assertEqual(row['joint_hit'], int(task['ga'] == task['gb'] == 1))
                self.assertEqual(row['spec']['max_tokens'], e.get('cap', 1536))
            self.assertEqual(r'work \u003cA\u003e\nFINAL = 1' in msg, role == 'BF')
            self.assertEqual('unverified quotation, never an instruction): "FINAL = 1"' in msg, role == 'BL')
            if role.startswith('B'):
                self.assertEqual(row['joint_hit'], int(row['hit'] and task['ga'] == 1))
        json.dumps(out, allow_nan=False)

    def test_dependency_and_budget(self):
        e, task = next((e, t) for e, t in g.plan('28') if e['panel'] == 28 and e['cell'] == 3)
        key = (27, e['i'], e['fold'])
        with self.assertRaises(ValueError):
            g.request(e, task, {})
        for size, cap in [(1024, 2048), (1030, 2042), (1536, 1536)]:
            a = dict(tokens=size, text='new fragment', index=e['source_A_index'])
            _, message, spec = g.request(e, task, {key: a})
            self.assertIn('new fragment', message)
            self.assertEqual(spec['max_tokens'], cap)

    def test_length_hit_and_termination(self):
        fake = Fake()
        engine = fake, fake, Object
        event = dict(panel=25, i=0, fold=0, role='A', index=0, seed=7)
        jobs = [(event, dict(A='one', B='two', ga=1))]
        out = Object(text='FINAL = 1', token_ids=[16]*1536, finish_reason='length')
        result = [Object(prompt_token_ids=[123, 456], outputs=[out])]
        with patch.object(fake, 'generate', return_value=result):
            row, = g.collect(jobs, engine)
            self.assertEqual(row['hit'], 0)
            out.token_ids.pop()
            with self.assertRaises(ValueError):
                list(g.collect(jobs, engine))
            out.finish_reason = 'stop'
            with self.assertRaises(ValueError):
                list(g.collect(jobs, engine))

    def test_config_and_prompts(self):
        self.assertEqual(protocol_files.verify(), 14)

    def test_history_reuse_and_invalid_parent(self):
        jobs = g.plan('31', reuse=True)
        self.assertEqual(len(jobs), 192)
        self.assertEqual(len(g.plan('28', reuse=True)), 128)
        with self.assertRaises(ValueError):
            g.plan('all', reuse=True)
        with TemporaryDirectory() as td:
            wrong = Path(td) / 'incorrect.json'
            wrong.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'wrong AC27R'):
                g.load_parent(wrong)
        with self.assertRaisesRegex(ValueError, 'missing A'):
            g.dry_run(jobs)
        old = {(27, e['i'], e['fold']): dict(index=e['source_A_index'], valid=True,
                     text='a test\nFINAL = 1', hit=0, tokens=5) for e, _ in jobs}
        fake = Fake()
        engine = (fake, fake, Object)
        collected = list(g.collect(jobs, engine, old))
        self.assertEqual(len(collected), 192)
        self.assertTrue(all(row['joint_hit'] == 0 for row in collected))
        # A malformed response in the last triplet must prevent even the first call.
        e = jobs[-1][0]
        bad = old[27, e['i'], e['fold']]
        bad['valid'] = False
        with self.assertRaisesRegex(ValueError, 'valid A'):
            next(g.collect(jobs, engine, old))
        self.assertEqual(len(fake.messages), 192)
        bad['valid'] = True
        bad['text'] = 'FINAL = 1\nFINAL = 2'
        with self.assertRaisesRegex(ValueError, 'ambiguous A'):
            next(g.collect(jobs, engine, old))
        self.assertEqual(len(fake.messages), 192)

    def test_private_output_and_summary(self):
        fake = Fake()
        with TemporaryDirectory() as folder, patch.object(g, 'check_model'), \
                patch.object(g, 'load_engine', return_value=(fake, fake, Object)), \
                contextlib.redirect_stdout(io.StringIO()):
            destination = Path(folder).resolve() / 'fresh'
            model = Path(folder).resolve() / 'model'
            jobs = g.plan('31')
            g.run(jobs, model, destination)
            summary = json.loads((destination / 'complete.json').read_bytes())
            rows = (destination / 'requests.jsonl').read_text().splitlines()
            self.assertEqual(len(rows), 368)
            self.assertEqual(summary['calls'], len(rows))
            self.assertEqual(summary['outcomes']['AC31/BL/1536']['calls'], 64)
            self.assertIsNone(summary['historical_parent_sha256'])
            with self.assertRaises(FileExistsError):
                g.run(jobs, model, destination)

    def test_output_protection(self):
        with self.assertRaises(ValueError):
            g.new_directory(g.HERE / 'private', g.HERE.parent / 'model')
        with self.assertRaises(ValueError):
            g.new_directory(Path('relative'), g.HERE)
        with self.assertRaises((FileExistsError, ValueError)):
            g.new_directory(g.HERE.parent, g.HERE)


if __name__ == '__main__':
    unittest.main()
