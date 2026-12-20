# Collecting new responses on one local GPU

The CPU analysis in the [README](README.md) works with the archived measurements. The commands here exercise the original AC25, AC26, AC27R, AC28 and AC31 designs with a local inference wrapper. They never replace those measurements. The [RX34 protocol](rx/README.md) documents the later repeat, its saved first answers and the replacement collector. Use the CPU command to reproduce the completed analyses.

## Check the design offline

Run from the repository root with CPython 3.12. The default mode uses dummy histories, never imports the inference backend and writes no files.

```sh
python3 -IB legacy/protocol_files.py
python3 -IB legacy/regenerate.py
python3 -IB -m unittest discover -s legacy -p 'test_*.py'
```

The first command compares 14 prompt and configuration files against the executable protocol. The second plans 792 serial requests including probes, with an upper bound of 966,840 output tokens. The tests use a fake engine and tokenizer to exercise the local wrapper. The wrapper has not been run on a live GPU for this distribution.

| Stage | Offline entry point | Historical calls | Sum of generation times (s) | Default requests in an isolated new run |
|---|---|---:|---:|---:|
| AC25 | `python3 -IB legacy/regenerate.py --panel 25` | 120 | 1,678.17 | 120 |
| AC26 | `python3 -IB legacy/regenerate.py --panel 26` | 176 | 3,012.97 | 176 |
| AC27R | `python3 -IB legacy/regenerate.py --panel 27` | 176 | 2,908.82 | 176 |
| AC28 | `python3 -IB legacy/regenerate.py --panel 28` | 128 | 6,126.39 | 304 including AC27R |
| AC31 | `python3 -IB legacy/regenerate.py --panel 31` | 192 | 8,351.50 | 368 including AC27R |

Across all five stages the historical calls took 22,077.84 s, about 6.13 hours on one NVIDIA L4. The total uses unrounded times. Setup, process restarts, persistence, earlier pilots, CPU fitting and billing overhead are excluded. A single `--panel all` run shares one set of A histories across the dependent stages. Separate runs may yield different histories. Use the full run for comparisons across stages.

## Inputs and scoring

- [Request order and seeds](configs/requests.csv) gives one row per historical request. Indices and rounds start at zero. A fold of −1 marks a control probe. For AC28 and AC31, `i` is the AC27R family index and `source_A_index` points into AC27R. Earlier B requests refer to A in the same stage. AC28 cells are numeric order conditions. Control cells identify the digit mapping and option order.
- [Inference settings](configs/inference.json) includes model hashes, engine flags, sampling arguments and CPU head settings. Both tasks are visible in every solver prompt. Only the task strings and the allowed history enter a solver prompt. `legacy/protocol.py` and `legacy/design31.py` implement the renderers. `legacy/protocol28.py` reconstructs the cap study.
- [B0](prompts/B0.example.txt) gives no A response. [BL](prompts/BL.example.txt) quotes the final line after stripping trailing whitespace. [BF](prompts/BF.example.txt) quotes the full unverified A response. These worked examples use the tree problem in AC27R and an illustrative response written for display. They are not historical output. The matching templates in `prompts/` show the exact chat boundaries, task slots and JSON string slots. The renderer escapes angle brackets in the quoted JSON. The A template and five control templates are included.
- Each solver answer must stop naturally with a unique valid integer marker on its final line. `legacy/scoring.py` evaluates unmodified model text. A length stop scores zero even if the answer occurred earlier. The joint outcome requires both A and B to pass. Each B condition in a matched block uses the same request seed. Controls record processed log probabilities for digits 0 and 1, and the semantic log odds account for reversed mappings.
- `python3 -IB legacy/refit.py --refit` reconstructs the three paired and three masked heads in memory from the historical training split. `python3 -IB legacy/ablation.py` crosses training and evaluation offsets. The separate CPU heads use 96 full-batch steps with learning rate 0.8 and L2 coefficient 0.04. NPR weights remain frozen.

## Optional verification with private receipts

This additional check requires the unmodified private exports. The author can review a request for access separately. Do not put the exports in this repository. For the following example the directory outside the repository contains the 248 original AC25 files in `ac25/` and four combined exports named `ac26.json`, `ac27.json`, `ac28.json` and `ac31.json`. No credentials or inference software are required.

```sh
python3 -IB legacy/check_receipts.py "$HOME/tt-receipts"
```

The verifier emits only aggregate counts. It validates the five sealed inventories and their hash chains, checks the recorded runtime settings, rebuilds all 792 messages and rendered chat strings, compares their digests, and checks request order, seeds, sampling, token counts and elapsed times. It regrades 608 original answers, reconstructs 184 control decisions from the digit probabilities, and compares six fitted heads and 37 policy summaries. It verifies exact input ID reuse for 256 B calls and all 64 AC28 prefix pairs.

The check passed on the original exports. The optional AC27R parent was also read successfully by both dependent planning commands. These checks establish consistency with the retained records. They do not independently authenticate the provider, re-tokenize the original strings, load the model assets or repeat inference.

## GPU setup and model files

Use a dedicated Linux x86-64 environment with one visible BF16-capable NVIDIA GPU. The reference environment used CPython 3.12.3, CUDA 12.8, PyTorch 2.8.0, vLLM 0.10.2 V1 in one process, Transformers 4.55.4 and tokenizers 0.21.4. Inference used BF16 without quantization or adapters. The context limit was 20,480 tokens and prefix caching was off. Generation runs serially even though the scheduler allows four sequences.

The 15 direct pins in `requirements-gpu.txt` are a subset of the 162 distributions in `pins.txt`. Each of the six recorded environments across these five stages matched the full dependency list line by line, including both sessions of AC27R. The recorded hashes of all 14 model and tokenizer assets also agreed across sessions. The install and snapshot download below require network access and sufficient local storage. Check the dependency sources and model terms before running. No hosted inference service is required.

```sh
set -eu
umask 077
export TT_LOCAL="$(mktemp -d "$HOME/tt-local.XXXXXXXX")"
python3.12 -m venv "$TT_LOCAL/venv"
PY="$TT_LOCAL/venv/bin/python"
"$PY" -Im pip install 'pip==25.2'
"$PY" -Im pip install --prefer-binary -c pins.txt -r requirements-gpu.txt
"$PY" -Im pip check
"$PY" -IB legacy/check_environment.py
```

Review and resolve any environment differences before continuing. In the same shell, download the pinned [NPR-4B snapshot](https://huggingface.co/bigai-NPR/NPR-4B/tree/4e108aa0b95103716e4a914ce2323f53bb68e048) outside the repository. The generation wrapper verifies all 14 asset hashes before loading the four weight shards and disables remote model code.

```sh
"$PY" -IB - <<'PY'
from pathlib import Path
import json, os
from huggingface_hub import snapshot_download
cfg = json.loads(Path('configs/inference.json').read_bytes())
snapshot_download(repo_id=cfg['model'], revision=cfg['revision'],
                  local_dir=Path(os.environ['TT_LOCAL']) / 'NPR-4B',
                  allow_patterns=list(cfg['model_assets_sha256']))
PY
```

## Explicitly start a new collection

The following command spends GPU time. It creates a new private output directory outside the repository and loads the model from local files. Use one selection from the table in place of `all` for a smaller run. Choose a new output name for every run.

```sh
"$PY" -IB legacy/regenerate.py --panel all --run \
  --model-dir "$TT_LOCAL/NPR-4B" --output "$TT_LOCAL/five-stages"
```

If the author provides the original unmodified AC27R receipt export after a separate privacy review, it can replace the fresh parent for an AC28 or AC31 run. Keep it outside the repository. With that export at the path below, check its SHA-256 and all required A histories offline, then use the same arguments with the three GPU flags shown above for a fresh B-only collection.

```sh
python3 -IB legacy/regenerate.py --panel 28 --parent-ac27r "$TT_LOCAL/COMP4901B_AC27R_receipts.json"
python3 -IB legacy/regenerate.py --panel 31 --parent-ac27r "$TT_LOCAL/COMP4901B_AC27R_receipts.json"
```

The local private `requests.jsonl` records event IDs, actual sampling arguments, prompt and output IDs, unchanged response text, stop reason, elapsed time and grades. A complete run also writes `complete.json` with counts by stage, role and applied cap. Keep these records out of version control. No interruption recovery, automatic retry or cloud session handling is included.

## What may differ

1. The historical AC27R collection retained request 92, a length stop, then continued with the remaining 84 requests in another inference session. This wrapper uses a single process and does not recreate the interruption.
2. AC28 reused both AC27R histories for each family. The fresh long cap is the smaller of 2,048 and 3,072 minus the observed A length. Any reductions appear in `complete.json`. The recorded runs used 2,048 for every long call.
3. AC31 requires a valid, unambiguous A terminal for every BL prompt. A malformed fresh A prevents the AC31 stage from starting. Partial records remain private. The code never substitutes a key, retries the response or drops a block to obtain a valid line. A valid but wrong A can still be quoted and its joint score is zero.
4. GPU kernels, driver versions, process state, and a changed A history can alter later tokens, even with the same requested seeds. New samples are a separate experiment. The released aggregates and code can verify the archived comparisons, but regrading the original text requires private exports.
