"""RX34 protocol tests. All model replies, tokenizer IDs and parent receipts are synthetic.

Only the packaged AC31 protocol, question tables and the fixed RX34 schedule are
used. No Colab, vLLM, network, model files, user Drive or GPU are needed.
Run from the distribution root with python -B -m unittest discover -s tests -p test_worker.py
"""
import collections
import contextlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest import mock
import zipfile

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import build_rx


class FakeTokenizer:
    """A reversible prompt lookup for fixtures. It does not model a real tokenizer."""
    eos_token_id = 151645

    def __init__(self, protocol):
        self.protocol = protocol
        self.table = {}

    def register(self, message, length):
        rendered = self.protocol.render(message)
        if rendered not in self.table:
            self.table[rendered] = [200 + len(self.table)] * length
        ids = self.table[rendered]
        assert len(ids) == length
        return ids

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert add_generation_prompt and not enable_thinking
        assert len(messages) == 1 and messages[0]['role'] == 'user'
        rendered = self.protocol.render(messages[0]['content'])
        return list(self.table[rendered]) if tokenize else rendered

    def encode(self, s, add_special_tokens=False, truncation=False):
        assert not add_special_tokens and not truncation
        return list(self.table[s])

    def decode(self, ids, **kwargs):
        return {(271, 98848, 284, 220): '\n\nFINAL = ',
                (98848, 284, 220): 'FINAL = '}[tuple(ids)]


class FakeEngine:
    """Records requests and emits a constant mock response, never a task solution."""
    def __init__(self, f):
        self.f = f
        self.sampled = self.forced = 0
        self.calls = []
        self.fail_at = self.force_fail_at = None
        self.bad_echo_at = None
        self.after_sample = self.after_force = None
        self.cut_at = set()
        self.late_at = set()
        self.stop_at_base = set()
        self.bad_terminal_at = set()
        self.violations = []

    def generate(self, requests, params, use_tqdm=False):
        if len(requests) != 1 or len(params) != 1 or use_tqdm:
            self.violations.append('non-serial dispatch')
            raise AssertionError('expected one request')
        args = params[0]
        tokens = requests[0]['prompt_token_ids']
        c = self.f.c
        if args.temperature == 0:
            self.forced += 1
            if not (vars(args) == c.FORCED_SPEC and list(tokens[-3:]) == c.NATURAL):
                self.violations.append('invalid probe form')
                raise AssertionError('invalid probe')
            if self.forced == self.force_fail_at:
                raise RuntimeError('synthetic read-out error')
            if self.after_force:
                self.after_force(self.forced)
            ids, text, finish = [18, 24, c.EOS], '39', 'stop'
        else:
            self.sampled += 1
            k = self.sampled
            self.calls.append((args.seed, tuple(tokens)))
            if (args.max_tokens != self.f.cfg['cap'] or args.seed in self.f.old_seeds
                    or args.temperature != 1.0 or args.top_p != .7):
                self.violations.append('wrong sampling settings')
                raise AssertionError('unexpected sampling request')
            if k == self.fail_at:
                raise RuntimeError('synthetic interruption after dispatch')
            if k == self.bad_echo_at:
                tokens = [0] + tokens[1:]
            if k in self.cut_at:
                ids, text, finish = [96] * args.max_tokens, 'partial mock', 'length'
            else:
                length = 1600 if k in self.late_at else (1 + k % 8)
                head = [90] * (1536 - 7 if k in self.stop_at_base else length)
                ids = head + [271] + c.NATURAL + [18, 24, c.EOS]
                if k in self.bad_terminal_at:
                    ids[-6] = 88
                text, finish = 'Mock work.\n\nFINAL = 39', 'stop'
            if self.after_sample:
                self.after_sample(k)
        reply = types.SimpleNamespace(text=text, token_ids=ids, finish_reason=finish, stop_reason=None)
        return [types.SimpleNamespace(prompt_token_ids=tokens, outputs=[reply])]


class Sandbox(contextlib.ExitStack):
    """Pure temporary filesystem and fixture state for worker and integration tests."""
    def __init__(self, kind='A100'):
        super().__init__()
        self.kind = kind

    def __enter__(self):
        super().__enter__()
        try:
            self._prepare()
        except BaseException:
            self.close()
            raise
        return self

    def _prepare(self):
        self.tmp = Path(self.enter_context(tempfile.TemporaryDirectory(prefix='rx34-offline-')))
        self.root = self.tmp / 'payload'
        self.drive = self.tmp / 'simulated' / 'MyDrive'
        self.remote = self.drive / 'COMP4901B_RX34R32'
        self.work = self.tmp / 'workspace'
        self.local = self.work / 'study'
        self.remote.mkdir(parents=True)
        self.local.mkdir(parents=True)
        with zipfile.ZipFile(build_rx.io.BytesIO(build_rx.base_payload())) as base:
            base.extractall(self.root)
        for fp in (PACKAGE / 'src').glob('*.py'):
            shutil.copyfile(fp, self.root / fp.name)
        shutil.copyfile(PACKAGE / 'rx_plan.json', self.root / 'rx_plan.json')
        self.plan = json.loads((self.root / 'rx_plan.json').read_bytes())
        self.enter_context(mock.patch.dict(os.environ, RX_W=str(self.work), RX_DRIVE=str(self.drive)))
        self.enter_context(mock.patch.object(sys, 'path', [str(self.root)] + sys.path))
        self.enter_context(mock.patch.dict(sys.modules))
        for module in self.root.glob('*.py'):
            sys.modules.pop(module.stem, None)
        self.w = importlib.import_module('rx_worker')
        self.c = self.w.c
        assert self.w.D == self.remote and self.w.LOCAL == self.local
        self.w.status = lambda msg: None
        self.now = time.time()
        self.w.time = types.SimpleNamespace(time=lambda: self.now, monotonic=time.monotonic,
                                            sleep=lambda seconds: None)
        self.store = importlib.import_module('rx_store')
        self.store.time = self.w.time
        self.cfg = dict(gpu_kind=self.kind, gpu='NVIDIA A100-SXM4-40GB' if self.kind == 'A100' else 'NVIDIA L4',
                        cap=self.c.CAPS[self.kind], arms=list(self.c.ARMS['RXGO']),
                        deadline=self.now + 3600, hard_stop=self.now + 7500, work_start=self.now,
                        started_sgt=self.w.now(), env_sha256='testenv', session_id='session1',
                        run_id='test-run-34')
        self._parents()
        self.engine = FakeEngine(self)

    def _parents(self):
        import dataset
        import design31
        import protocol
        c = self.c
        self.tok = FakeTokenizer(protocol)
        self.old_seeds = set()
        prompts = {}
        for v in (25, 26, 27):
            data, _, triples = dataset.read(v)
            self.old_seeds.update(e['seed'] for e in data['events'])
            recs = {}
            for (i, fold), g in triples.items():
                task = data['tasks'][i]
                a = g['A']
                text = 'Mock %d.%d' % (i, fold)
                if a['valid']:
                    text += '\n\nFINAL = %s' % task['ga']
                    msg = design31.prompt(task, {'role': 'BL'}, text)
                    prompts[v, i, fold, 'BL'] = self.tok.register(msg, 117)
                recs['o%03d.json' % a['index']] = dict(data=dict(response=dict(
                    text=text, ids=[90] * a['output_tokens'], finish=a['finish'], stop=None)))
                for role in ('B0', 'BF'):
                    e = g[role]
                    msg = protocol.user(task, e, text if role == 'BF' else None)
                    tokens = self.tok.register(msg, e['input_tokens'])
                    prompts[v, i, fold, role] = tokens
                    ask = dict(event=e, inputs=tokens, spec=protocol.spec_for(e),
                               message_sha=c.sha(msg.encode()), rendered=c.sha(protocol.render(msg).encode()))
                    recs['i%03d.json' % e['index']] = dict(data=dict(ask=ask))
            if v == 25:
                folder = self.drive / c.PARENT25['folder']
                folder.mkdir()
                inv = {}
                for name, record in recs.items():
                    blob = c.raw(record)
                    (folder / name).write_bytes(blob)
                    inv[name] = c.sha(blob)
                root = c.dig(inv)
                complete = c.raw(dict(root=root, inventory=inv))
                (folder / 'complete.json').write_bytes(complete)
                c.PARENT25.update(root=root, complete_sha256=c.sha(complete))
            else:
                self.save_parent(getattr(c, 'PARENT%d' % v), recs)
        self.ac31 = {}
        for e in design31.schedule():
            self.old_seeds.add(e['seed'])
            ids = prompts[27, e['family'], e['round'], e['role']]
            self.ac31['i%03d.json' % e['index']] = dict(data=dict(ask=dict(event=e, inputs=ids)))
        self.save_parent(c.PARENT31, self.ac31)
        self.expected = [(e['seed'], tuple(prompts[e['panel'], e['i'], e['fold'], e['role']]))
                         for e in self.plan['events']]

    def save_parent(self, spec, records):
        blob = self.c.raw(records)
        (self.drive / spec['name']).write_bytes(blob)
        spec['sha256'] = self.c.sha(blob)

    def run(self):
        return self.w.run(self.tok, self.engine, types.SimpleNamespace, self.cfg)

    def expire(self, at=1):
        def tick(k):
            if k == at:
                self.now = self.cfg['deadline'] + 1
        self.engine.after_sample = tick

    def ledger(self):
        return self.w.Ledger(self.local, self.remote)


class WorkerTests(unittest.TestCase):
    def check_calls(self, f, n):
        self.assertEqual(f.engine.violations, [])
        self.assertEqual(f.engine.sampled, n)
        self.assertEqual(len(set(f.engine.calls)), n)
        for i in range(n):
            self.assertEqual(f.engine.calls[i], f.expected[i], 'different inputs or seed at %d' % i)

    def check_all(self, kind, cap):
        with Sandbox(kind) as f:
            f.engine.cut_at.add(1)
            f.engine.stop_at_base.add(3)
            if kind == 'A100':
                f.engine.late_at.add(2)
            review, led, complete = f.run()
            self.assertTrue(complete)
            self.check_calls(f, 720)
            self.assertEqual(review['cap'], cap)
            self.assertEqual(review['arms'], ['B0', 'BL', 'BF'])
            rows = review['rows']
            self.assertEqual(len(rows), 720)
            self.assertEqual(collections.Counter(r['role'] for r in rows), dict(B0=256, BF=256, BL=208))
            self.assertEqual(len({r['block'] for r in rows}), 256)
            self.assertEqual(f.engine.forced, 722 if kind == 'A100' else 720)
            self.assertEqual((rows[0]['finish'], rows[0]['tokens']), ('length', cap))
            self.assertEqual((rows[2]['finish'], rows[2]['tokens']), ('stop', 1536))
            for row, event in zip(rows, f.plan['events']):
                n = event['index']
                for tag in ('index', 'block', 'round', 'panel', 'i', 'fold', 'source', 'role', 'seed'):
                    self.assertEqual(row[tag], event[tag])
                expected = {'base': 1520} if n == 0 else {'own': row['tokens'] - 6}
                if kind == 'A100' and n == 0:
                    expected['cap'] = 4080
                if kind == 'A100' and n == 1:
                    expected['base'] = 1520
                self.assertEqual(len(row['reads']), len(expected))
                self.assertEqual({x['kind']: x['w'] for x in row['reads']}, expected)
                for x in row['reads']:
                    self.assertEqual((x['error'], x['strict'], x['lenient']), (False, '39', '39'))
                if row['role'] == 'BL':
                    ask = led.get('R_i%03d.json' % n)['ask']
                    self.assertEqual(ask['inputs'], list(f.expected[n][1]))
                    self.assertTrue(ask['message_sha'])
            for prefix in ('R_i', 'R_o', 'F_i', 'F_n'):
                self.assertEqual(sum(k.startswith(prefix) for k in led.names()), 720)
            self.assertEqual(f.store.pending(led.names()), [])
            for name in led.names():
                self.assertEqual((f.local / name).read_bytes(), f.store.location(f.remote, name).read_bytes(), name)

    def test_a100_complete(self):
        self.check_all('A100', 4096)

    def test_l4_complete(self):
        self.check_all('L4', 1536)

    def test_expired_before_first_block(self):
        with Sandbox() as f:
            f.now = f.cfg['deadline'] + 1
            review, _, complete = f.run()
            self.assertFalse(complete)
            self.assertEqual(review['rows'], [])
            self.check_calls(f, 0)
            self.assertEqual(f.engine.forced, 0)

    def test_deadline_finishes_open_block_only(self):
        with Sandbox() as f:
            f.expire()
            review, _, complete = f.run()
            self.assertFalse(complete)
            self.assertTrue(review['stopped'])
            self.assertEqual([r['block'] for r in review['rows']], [0, 0, 0])
            self.check_calls(f, 3)

    def test_stop_at_block_boundary_and_same_session_retry(self):
        with Sandbox() as f:
            stop = f.remote / 'STOP'
            f.engine.after_sample = lambda n: stop.touch() if n == 3 else None
            review, _, complete = f.run()
            self.assertFalse(complete)
            self.check_calls(f, 3)
            self.assertEqual(f.engine.forced, 0)
            self.assertEqual(len(review['rows']), 3)
            stop.unlink()
            f.expire(at=4)
            review, _, complete = f.run()
            self.assertFalse(complete)
            self.assertEqual(len(review['rows']), 6)
            self.check_calls(f, 6)

    def test_undecided_intent_prevents_redispatch(self):
        with Sandbox() as f:
            f.engine.fail_at = 5
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                f.run()
            led = f.ledger()
            self.assertTrue(led.has('R_o003.json'))
            self.assertTrue(led.has('R_i004.json'))
            self.assertFalse(led.has('R_o004.json'))
            for session in ('session1', 'session2'):
                f.cfg['session_id'] = session
                with self.assertRaises(ValueError):
                    f.run()
                self.check_calls(f, 5)
                self.assertEqual(f.engine.forced, 0)

    def test_missing_parents_never_shrink_scope(self):
        for v in (25, 26, 27, 31):
            with self.subTest(parent=v), Sandbox() as f:
                spec = getattr(f.c, 'PARENT%d' % v)
                if v == 25:
                    file = next((f.drive / spec['folder']).glob('o*.json'))
                else:
                    file = f.drive / spec['name']
                file.unlink()
                with self.assertRaises((OSError, ValueError)):
                    f.run()
                self.check_calls(f, 0)

    def test_bad_parent_hash(self):
        with Sandbox() as f:
            file = f.drive / f.c.PARENT27['name']
            file.write_bytes(file.read_bytes() + b' ')
            with self.assertRaises(ValueError):
                f.run()
            self.check_calls(f, 0)

    def test_plan_event_tamper(self):
        with Sandbox() as f:
            f.plan['events'][-1]['seed'] += 1
            (f.root / 'rx_plan.json').write_bytes(f.c.raw(f.plan))
            with self.assertRaises(ValueError):
                f.run()
            self.check_calls(f, 0)

    def test_bad_echo_does_not_become_an_outcome(self):
        with Sandbox() as f:
            f.engine.bad_echo_at = 1
            with self.assertRaises(ValueError):
                f.run()
            self.assertTrue(f.ledger().has('R_i000.json'))
            self.assertFalse(f.ledger().has('R_o000.json'))
            self.check_calls(f, 1)

    def test_stop_during_forced_reads(self):
        with Sandbox() as f:
            f.expire()
            f.engine.after_force = lambda n: (f.remote / 'STOP').touch()
            review, led, complete = f.run()
            self.assertFalse(complete)
            self.check_calls(f, 3)
            self.assertEqual(f.engine.forced, 1)
            self.assertTrue(led.has('F_n000.json'))
            self.assertFalse(led.has('F_i001.json'))
            self.assertFalse(review['force_complete'])

    def test_rebuilt_prompt_mismatch_even_with_same_length(self):
        for role in ('B0', 'BF'):
            with self.subTest(role=role), Sandbox() as f:
                spec = f.c.PARENT26
                data = json.loads((f.drive / spec['name']).read_bytes())
                ask = next(rec['data']['ask'] for key, rec in data.items()
                           if key.startswith('i') and rec['data']['ask']['event']['role'] == role)
                ask['inputs'][0] += 1
                f.save_parent(spec, data)
                with self.assertRaises(ValueError):
                    f.run()
                self.check_calls(f, 0)

    def test_first_bl_replica_cannot_be_overwritten_by_last(self):
        with Sandbox() as f:
            ask = next(rec['data']['ask'] for rec in f.ac31.values() if rec['data']['ask']['event']['role'] == 'BL')
            ask['inputs'] = [42] + ask['inputs'][1:]
            f.save_parent(f.c.PARENT31, f.ac31)  # pass the synthetic hash gate, fail prompt equivalence
            with self.assertRaises(ValueError):
                f.run()
            self.check_calls(f, 0)

    def test_no_two_condition_or_wrong_cap_run(self):
        for config in (dict(arms=['B0', 'BF']), dict(cap=1536)):
            with self.subTest(config=config), Sandbox() as f:
                f.cfg.update(config)
                with self.assertRaises(ValueError):
                    f.run()
                self.check_calls(f, 0)

    def test_probe_and_natural_cut_errors_are_local(self):
        with Sandbox() as f:
            f.engine.force_fail_at = 1
            f.engine.bad_terminal_at.add(2)
            f.expire()
            review, led, complete = f.run()
            self.assertFalse(complete)
            self.check_calls(f, 3)
            self.assertEqual(f.engine.forced, 2)
            for n, row in enumerate(review['rows']):
                self.assertEqual(len(row['reads']), 1)
                read = row['reads'][0]
                self.assertEqual((read['kind'], read['error']), ('own', n < 2))
                self.assertEqual(read['strict'], None if n < 2 else '39')
                saved = led.get('F_n%03d.json' % n)['reads'][0]
                self.assertEqual('error' in saved, n < 2)

    def test_new_session_cannot_continue_an_open_block(self):
        with Sandbox() as f:
            real_put = f.w.Ledger.put

            def crash(led, name, record):
                result = real_put(led, name, record)
                if name == 'R_o000.json':
                    raise KeyboardInterrupt('synthetic crash just after first write')
                return result

            with mock.patch.object(f.w.Ledger, 'put', crash), self.assertRaises(KeyboardInterrupt):
                f.run()
            self.assertTrue(f.ledger().has('R_o000.json'))
            self.assertFalse(f.ledger().has('R_i001.json'))
            f.cfg['session_id'] = 'session2'
            with self.assertRaises(ValueError):
                f.run()
            self.check_calls(f, 1)


class LedgerTests(unittest.TestCase):
    def test_each_one_sided_copy_requires_explicit_reconciliation(self):
        for side in ('local', 'remote'):
            with self.subTest(side=side), Sandbox() as f:
                import rx_store
                f.now = f.cfg['deadline'] + 1
                _, led, _ = f.run()
                name = 'pre.json'
                pre = led.get(name)
                (getattr(f, side) / name).unlink()
                with self.assertRaises(ValueError):
                    f.ledger().has(name)
                self.assertFalse((getattr(f, side) / name).exists())
                rx_store.reconcile(f.local, f.remote)
                self.assertEqual(f.ledger().get(name), pre)
                self.assertEqual(f.engine.sampled + f.engine.forced, 0)

    def test_mirror_divergence_never_picks_a_winner(self):
        with Sandbox() as f:
            import rx_store
            led = f.ledger()
            name = 'pre.json'
            led.put(name, {'stub': 1})
            (f.remote / name).write_bytes(f.c.raw({'stub': 2}))
            for check in (lambda: f.ledger().has(name), lambda: f.ledger().get(name),
                          lambda: rx_store.reconcile(f.local, f.remote)):
                with self.assertRaises(ValueError):
                    check()
            self.assertEqual((f.local / name).read_bytes(), f.c.raw({'stub': 1}))
            self.assertEqual((f.remote / name).read_bytes(), f.c.raw({'stub': 2}))

    def test_no_overwrite(self):
        with Sandbox() as f:
            led = f.ledger()
            name = 'pre.json'
            row = {'stub': 1}
            self.assertEqual(led.put(name, row), f.c.dig(row))
            with self.assertRaises((FileExistsError, ValueError)):
                led.put(name, {'stub': 2})
            self.assertEqual(led.get(name), row)

    def test_transient_staging_write_error(self):
        with Sandbox() as f:
            original = Path.open
            failures = []

            def flaky(path, mode='r', *args, **kwargs):
                if path.parent == f.remote and mode == 'xb' and len(failures) < 2:
                    with original(path, 'xb') as fp:
                        fp.write(b'{')
                    failures.append(path)
                    raise OSError('simulated partial write')
                return original(path, mode, *args, **kwargs)

            with mock.patch.object(Path, 'open', flaky):
                f.ledger().put('pre.json', {'stub': 1})
            self.assertEqual(len(failures), 2)
            self.assertEqual(f.store.reconcile(f.local, f.remote), {'pre.json': {'stub': 1}})

    def test_unfinished_force_read_is_also_pending(self):
        with Sandbox() as f:
            f.ledger().put('F_i000.json', {'stub': 1})
            records = f.store.reconcile(f.local, f.remote)
            self.assertEqual(f.store.pending(records), ['F_i000.json'])
            self.assertEqual(f.engine.forced, 0)

    def test_damaged_one_sided_file_not_copied(self):
        with Sandbox() as f:
            target=f.store.location(f.remote,'R_i000.json')
            target.parent.mkdir()
            target.write_bytes(b'{')
            with self.assertRaises(ValueError):
                f.store.reconcile(f.local, f.remote)
            self.assertFalse((f.local / 'R_i000.json').exists())


if __name__ == '__main__':
    unittest.main()
