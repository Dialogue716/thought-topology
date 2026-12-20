# From compact data to the paper

## One command for all tables and figures

Follow the [CPU setup](README.md) at the repository root. Run `python3 -B reproduce.py`. The table below maps each paper item to this command. All file paths in the table are relative to [results](results/). Hashes are the leading 16 hexadecimal digits. [EXPECTED.sha256](EXPECTED.sha256) supplies all 64 digits for every output. The program checks the full values even when the results directory is initially absent.

| Paper | Command | File and SHA-256 prefix | Expected result |
|---|---|---|---|
| Table 1 | `python3 -B reproduce.py` | [table1_batches.csv](results/table1_batches.csv)<br>`bbdef925f28912d2` | Five rows. 608 solver calls and 184 control probes. |
| Table 2, historical rows | `python3 -B reproduce.py` | [table2_comparisons.csv](results/table2_comparisons.csv)<br>`8cd991699d0ba87b` | 11 observed contrasts. First estimate +7.29 pp, p = 0.0874. No empty result is counted as zero. |
| Table 2, RX34 rows | `python3 -B reproduce.py` | [table2_rx34.csv](results/table2_rx34.csv)<br>`1e8a88af13fe6942` | Three tests. Ahead / behind counts of 121 / 54, 52 / 18 and 40 / 13. |
| RX34 windows | `python3 -B reproduce.py` | [rx34_budget_pairs.csv](results/rx34_budget_pairs.csv)<br>`3d2697815dc71086` | 11 windows, three rows per window. |
| RX34 probes | `python3 -B reproduce.py` | [rx34_probes.csv](results/rx34_probes.csv)<br>`a575a35d711f3ddc` | 604 own, 335 base, 105 cap. |
| Table 3 | `python3 -B reproduce.py` | [table3_policies.csv](results/table3_policies.csv)<br>`1233f51b96973182` | Five policies. Joint expectation 34.3793% for the decision head and 34.3866% for the model. |
| Table 4 | `python3 -B reproduce.py` | [table4_sources.csv](results/table4_sources.csv)<br>`57d90d2588c47ad1` | 36 sources and a total row. 96 original pairs, 192 in the expanded comparison. |
| Table 5 | `python3 -B reproduce.py` | [table5_resources.csv](results/table5_resources.csv)<br>`5ff79195e68743af` | Five batches and a total row. 792 calls and 22,077.84 serial seconds. |
| Figure 1 | `python3 -B reproduce.py` | [design.pdf](results/design.pdf)<br>`cd67f2ce3e35115d` | The three B prompts of one matched block, abridged from Appendix A.2. See figure1_blocks.csv for 64 AC31 blocks. |
| Figure 2 | `python3 -B reproduce.py` | [commitment.pdf](results/commitment.pdf)<br>`295f000eaaefb964` | AC31 outcomes and tails. 26 of 108 cutoffs have a match. 80 hits have a measurable tail. |
| Figure 3 | `python3 -B reproduce.py` | [budget.pdf](results/budget.pdf)<br>`d9a81c20b49888b7` | RX34 correct answers at 11 token budgets, drawn from rx34_budget_pairs.csv. Both leads close by 4,096 tokens. |
| Figure 4 | `python3 -B reproduce.py` | [lengths.pdf](results/lengths.pdf)<br>`f75105ed6d4a2df6` | 192 AC31 response lengths. BF vs B0 has 26 shorter, 8 longer and 30 double cutoffs. |

Verify the shipped repository before editing. The first manifest includes the code, settings, data, outputs and subordinate manifests. Each manifest omits itself. The final two commands independently check the inputs and outputs on Linux.

```sh
sha256sum -c SHA256SUMS
(cd data && sha256sum -c SHA256SUMS)
sha256sum -c EXPECTED.sha256
```

## How to read the calculations

1. `data/ac25.json`, `ac26.json`, `ac27.json`, `ac28.json` and `ac31.json` hold compact observations. The three original batches supply 56 question pairs from 36 sources. AC28 and AC31 reuse held-out histories. `checks.json` contains reference checks. `pilot.json` is kept separate. `commit_records.json` carries the AC31 first-match scan without response text. Recorded answers and outcomes support the aggregate replay. Regrading original prose requires the separate exports.
2. `pooling.csv` and `stopping.csv` show the original and expanded analyses. For a score contrast, compute the paired difference for each observation, then take its mean within source and average over sources. In the first row of Table 2 the simple pooled difference is 6.77 percentage points. The source-weighted estimate is 7.29. The pooled bootstrap uses 20,000 draws, seed 3301, ranks 500 and 19,500 and first appearance in the original dispatch order. Table 4 follows task order.
3. `ac31_pairs.csv` gives matched counts, the primary 10,000-draw interval and exact discrete intervals from convolution of source totals. `ac31_sources.csv` groups AC31 outcomes by source. Zero differences are excluded from sign flips. `ac28_caps.csv` reports the budget sensitivity. Display ties round away from zero.
4. `figure1_blocks.csv` links each AC31 block to its calls. `figure2_outcomes.csv` and `figure2_tails.csv` supply Figure 2. `tail_pairs.csv` pairs successful responses with a match in both conditions. `tail_contrasts.csv` includes sensitivity to influential sources. The statistic printed in Table 2 is a median paired difference. The exploratory test instead flips signs of source sums. `figure3_calls.csv` and `figure3_lengths.csv` provide the call-level observations and length comparisons in Figure 4. Their file names keep the earlier figure number.
5. `summary.json` includes workload, policy, pilot and concentration checks. The compact replay refits the CPU controllers, checks the amended holdout including request 92 and reconstructs the policy comparison. A controller's joint expectation accounts for its decision probabilities. It is distinct from accuracy after thresholding. See [new collection and scoring](GENERATION.md) for the protocol.

## RX34 results and their limits

The same command reads the compact [summary](data/rx34_summary.json), checks the three active conditions against the [distributed schedule](rx/rx_plan.json) and recomputes the original prespecified tests using two implementations. [rx34_analysis.json](results/rx34_analysis.json) contains the primary and secondary analyses. [rx34_cross.json](results/rx34_cross.json) records independent counts and exact-test calculations. [rx34_card.json](results/rx34_card.json), [rx34_card.md](results/rx34_card.md) and [rx34_numbers.tex](results/rx34_numbers.tex) supply the results in machine-readable, human-readable and LaTeX formats. The card includes the main tests, descriptive source estimates, counts, timing and eligibility fields. Read the full analysis for secondary counts.

* `table2_rx34.csv` gives counts, raw and Holm-adjusted probabilities, their display strings and the verdict for each primary test at 1,536 tokens. The first row measures natural stopping. The next two measure strict correctness. In those two rows, ties include both joint successes and joint failures.
* `rx34_budget_pairs.csv` keeps the full 256-block BF/B0 comparison separate from two comparisons on 208 common blocks. Here the column `tied` always refers to natural stopping. Probabilities in this CSV are unadjusted. A 4,096-token tie in totals still leaves 27 BF-only and 27 B0-only successes in the larger panel and 26 unique successes on each side for BF vs BL.
* `rx34_probes.csv` gives the number of correct strict integers among all requests, including failed parses in the denominator. Reproducing 604 of 604 own numeric answers includes 22 wrong answers. Under `forced.late_finishers` in the full analysis, early probes agreed with 133 of 226 later valid answers. `forced.made_to_answer` reports the exploratory comparisons that substitute an early probe for an unfinished answer. These interventions change the prompt.
* The compact records support score replay. The resource estimates for the excluded run, probe runtime and compute-unit accounting draw on separate execution records. Those estimates cannot be reconstructed from the compact score tables alone. For optional private-transcript checks, see [RX34](rx/README.md).

## Extra checks

These independent checks run without a GPU. The last two commands build and test the separate repeat protocol using offline fixtures.

```sh
python3 -B -m unittest discover -s tests -v
python3 -IB -m unittest discover -s legacy -p 'test_*.py'
python3 -IB legacy/protocol_files.py
python3 -IB legacy/regenerate.py
python3 -I -B rx/build_rx.py
python3 -I -B -m unittest discover -s rx/tests -v
```

To repeat the text search with controlled access to the original AC31 export, use a new destination. For the complete five-batch receipt validation see [GENERATION.md](GENERATION.md).

```sh
python3 -B analysis/scan_commitment.py "$HOME/tt-receipts/ac31.json" ../rescanned.json --check
```

The original export aligns 46,029 ASCII digits in 192 responses with digit tokens 15–24. The last digit of the first matching integer defines the endpoint. A match can be incidental, and a missed match can reflect formatting. The script checks both record equality and byte equality against the distributed data. With a separately obtained vocabulary, `--vocabulary` adds a byte-offset check. The byte-offset check also passed on the original AC31 responses with the recorded tokenizer file. Its SHA-256 matched the model inventory. This checks decoding and match positions, without re-tokenizing the original prompts.

```sh
python3 -B analysis/scan_commitment.py "$HOME/tt-receipts/ac31.json" ../rescanned-bytes.json --check --vocabulary "$HOME/tt-receipts/tokenizer.json"
```
