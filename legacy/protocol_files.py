"""Validate or export inspectable historical prompts, settings and seeds. CPU only."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import dataset
import design31
import head
import protocol as p
from protocol import need
import protocol28
import regenerate


def prompts():
    # A short worked example written for display. The history never comes from a key.
    example = p.visible(dataset.read(27)[0]['tasks'][0])
    history = 'There are 34 edges, so 35 vertices. Subtract the 17 internal vertices.\nFINAL = 18'
    for role in design31.ROLES:
        rendered = p.render(design31.prompt(example, {'role': role}, history))
        template = rendered.replace(example['A'], '{{TASK_A}}').replace(example['B'], '{{TASK_B}}')
        if role != 'B0':
            quote = history if role == 'BF' else history.splitlines()[-1]
            marker = '{{JSON_A_FULL}}' if role == 'BF' else '{{JSON_A_LINE}}'
            need(template.count(json.dumps(quote)) == 1, 'quote in renderer')
            template = template.replace(json.dumps(quote), marker)
        yield f'prompts/{role}.template.txt', template
        yield f'prompts/{role}.example.txt', rendered
    tokens = {'A': '{{TASK_A}}', 'B': '{{TASK_B}}'}
    yield 'prompts/A.template.txt', p.render(p.user(tokens, {'role': 'A'}))
    for cell in p.CELLS:
        yield f'prompts/C_{cell}.template.txt', p.render(p.prompt(tokens, cell))


def schedule():
    fields = ['panel', 'index', 'i', 'fold', 'role', 'seed', 'cap', 'cell', 'source_A_index',
              'block', 'replicate', 'position', 'slot']
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
    writer.writeheader()
    jobs = regenerate.plan('all')
    a_index = {}
    recorded = {n: json.loads((dataset.DATA / f'ac{n}.json').read_bytes())['events']
                for n in regenerate.PANELS['all']}
    need(len(jobs) == sum(map(len, recorded.values())) == 792, 'number of jobs')
    for e, _ in jobs:
        row = dict(e)
        row['cap'] = row.get('cap', p.spec_for(e)['max_tokens'])
        key = (e['panel'], e['i'], e['fold'])
        if row['role'] == 'A':
            a_index[key] = row['index']
        if row['role'].startswith('B') and 'source_A_index' not in row:
            row['source_A_index'] = a_index[key]
        expected = recorded[e['panel']][e['index']]
        need(all(row[k] == expected[k] for k in set(expected).intersection(row)), 'schedule mismatch')
        writer.writerow(row)
    return output.getvalue()


def files():
    yield from prompts()
    yield 'configs/requests.csv', schedule()
    def common(role):
        spec = p.spec_for({'role': role, 'seed': 1})
        del spec['seed']
        return spec
    config = dict(model=p.MODEL, revision=p.REVISION, model_assets_sha256=regenerate.ASSETS, eos=p.EOS,
                  engine=p.ENGINE, vllm_v1=True, multiprocessing=False, quantization=None, adapters=[],
                  sampling=dict(
                      control=common('C'), solver=common('B0'), AC28_long_cap=protocol28.LONG,
                      AC28_pair_budget=protocol28.BUDGET,
                      defaults=dict(min_p=0, min_tokens=0, top_k='disabled',
                                    frequency_penalty=0, presence_penalty=0, detokenize=True)),
                  template=dict(add_generation_prompt=True, enable_thinking=False),
                  external_head=dict(features=head.NAMES, seeds=dataset.SEEDS, l2=head.SHRINK,
                                     learning_rate=head.LEARNING_RATE, full_batch_steps=head.STEPS))
    yield 'configs/inference.json', json.dumps(config, sort_keys=True, indent=2) + '\n'


def verify(write=False):
    generated = dict(files())
    for name, text in generated.items():
        path = ROOT / name
        if write:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(text.encode('utf-8'))
        need(path.read_bytes() == text.encode('utf-8'), 'does not match code: ' + name)
    direct = {line for line in (ROOT / 'requirements-gpu.txt').read_text().splitlines()
              if line and not line.startswith('#')}
    fixed = set((ROOT / 'pins.txt').read_text().splitlines())
    need(direct <= fixed, 'GPU pins inconsistent')
    return len(generated)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true', help='rebuild the prompt and config files in place')
    print(f'{verify(cli.parse_args().write)} prompt/config files verified. GPU pins consistent.')
