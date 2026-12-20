# Thought Topology

With the same output cap per response, does seeing the first solution help a solver answer an independent second question, and can a controller predict when to withhold it?

## Reproduce the report on a CPU

Start in the directory containing this file with CPython 3.12 and pip. The analysis uses the standard library and two local font subsets. It needs no network access, GPU, model files or API credentials. To isolate the run in a fresh environment on Linux, first run `python3 -m venv ../tt-cpu` and `. ../tt-cpu/bin/activate`.

```sh
python3 -m pip install --no-index --disable-pip-version-check -r requirements-analysis.txt
python3 -B reproduce.py
```

The install step requires no packages. Allow about three seconds for the analysis on the tested Linux CPU with CPython 3.12.16. The script verifies the compact inputs, rebuilds all 30 outputs in a temporary directory, and checks their SHA-256 digests before replacing the corresponding files in [results](results/). Use a different destination with `python3 -B reproduce.py --output ../tt-rebuilt` to keep local edits.

**What to look for.** The first line reports 792 calls, 216,527 input tokens and 617,622 output tokens. The final line should read `Verified 30 rebuilt outputs against EXPECTED.sha256.` Table 2 begins with the following paired comparisons.

| Comparison | Left / right successes | Difference, percentage points | Descriptive 95% interval | Exploratory p |
|---|---:|---:|---:|---:|
| BF vs B0, all eligible B pairs | 112 / 99 | +7.29 | [0.0, 15.3] | 0.0874 |
| BF vs B0, original B pairs | 67 / 57 | +10.42 | [0.7, 20.8] | 0.0659 |
| Pass vs fork, original joint outcome | 60 / 54 | +7.64 | [−0.7, 16.7] | 0.1484 |
| BF vs BL, AC31 | 31 / 22 | +14.06 | [3.13, 29.69] | 0.0625 |

B0 withholds the first response, BL passes its final line, and BF passes the full response. Both problems are visible in every condition. Fork corresponds to B0 and pass to BF. Joint success requires two correct answers. The first row weights each source equally, so the difference need not equal a pooled count difference divided by the total number of pairs. The AC31 contrast was specified in advance. The sign-flip tests in this table were added later.

See [REPRODUCE.md](REPRODUCE.md) for every figure, table, analysis file and checksum. The [compact tables](data/) cover AC25R development, AC26 calibration, the amended AC27R holdout, the AC28 budget comparison and the AC31 visibility comparison. File and module names shorten AC25R and AC27R to ac25 and ac27. [Prompts](prompts/), [sampling settings and seeds](configs/), [task text, keys and scoring code](legacy/) and [analysis code](analysis/) are included. The separate pilot contributes only to the failure analysis. The [RX34 protocol](rx/README.md) describes a separate repeat on those same task sources. The main command also runs both of its analyses.

## Results of the repeat

The [last three rows of Table 2](results/table2_rx34.csv) test fresh seeds on fixed tasks. At 1,536 output tokens the full response led to more correct answers against both alternatives. The exact sign tests exclude ties. Under each null, the non-tied directions are assumed independent and equally likely. Holm adjustment covers the three prespecified tests.

| Comparison at 1,536 | Blocks | BF ahead / behind / tied | Holm p | Conclusion |
|---|---:|---:|---:|---|
| Earlier natural stop, BF vs B0 | 256 | 121 / 54 / 81 | 0.00000133 | replicated on these tasks |
| Correct response, BF vs B0 | 256 | 52 / 18 / 186 | 0.000117 | replicated on these tasks |
| Correct response, BF vs BL | 208 | 40 / 13 / 155 | 0.000269 | replicated on these tasks |

In the first accuracy comparison, BF and B0 scored 149 and 115. In the second, BF and BL scored 121 and 94. Reading the same trajectories out to 4,096 tokens produced tied totals of 207 each and 168 each, respectively. The individual successes differed. Use only the 208 common blocks for three-way comparisons. See the [budget table](results/rx34_budget_pairs.csv) for all windows and the [result card](results/rx34_card.json) for unrounded tests and descriptive estimates with equal source weights.

## Collect new responses

[GENERATION.md](GENERATION.md) gives the setup, per-stage commands, times, scoring rules and parent dependencies. The five collections used one NVIDIA L4 and 22,077.84 seconds of serial request time (about 6.13 hours). This excludes setup, storage and restart time. Provider billing is separate. The frozen [bigai-NPR/NPR-4B](https://huggingface.co/bigai-NPR/NPR-4B/tree/4e108aa0b95103716e4a914ce2323f53bb68e048) revision was `4e108aa0b95103716e4a914ce2323f53bb68e048`, BF16, without quantization or adapters. We used Python 3.12.3, PyTorch 2.8.0, CUDA 12.8, Transformers 4.55.4, tokenizers 0.21.4 and vLLM 0.10.2. See [direct pins](requirements-gpu.txt) and [the complete environment](pins.txt). Different numerical kernels or a different first response can change the entire sampled continuation despite matching seeds.

The RX34 replacement session ran on one NVIDIA A100-SXM4-80GB. Its 720 natural responses used 1,360,518 output tokens and 15,156.6 seconds of generation time. The 1,044 forced probes are separate. The first run on a 40 GB A100 stopped during a storage timeout. All 255 responses from that run were excluded before the replacement began. The schedule, scoring rules and seeds were unchanged.

The archive includes the [compact RX34 summary](data/rx34_summary.json), first-match positions and categories. Model weights, caches and full private transcripts are excluded. Obtain model files from the pinned upstream snapshot after checking the [terms](THIRD_PARTY.md). Request controlled access to the original receipt exports from the author through the course channel for raw-text rescoring or rescanning. The CPU workflow works without these exports.

## Interpretation

The study uses 56 task pairs from 36 problem families. Repeated seeds retain the same task sources. AC27R kept an interrupted length stop, and both follow-ups reuse earlier states. Some differences are concentrated in a small number of sources. The strict metric rejects answers truncated after a correct intermediate value. The first-match scan uses the answer key and can miss valid renderings. These measurements cannot establish a general stopping policy, actual parallel speedup or a cost saving.
