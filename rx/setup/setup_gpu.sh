#!/usr/bin/env bash
# No arguments = local inventory only. Never installs into the notebook kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
export TT_WORKSPACE="${TT_WORKSPACE:-/content/tt14}"
[[ "$TT_WORKSPACE" = /* && "$TT_WORKSPACE" != "/" ]] || { echo "Use a dedicated absolute TT_WORKSPACE" >&2; exit 2; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_PYTHON
controller=python3
for cand in python3 python3.12 python3.11 python3.13 python "${TT_BASE_PYTHON:-}"; do
  if command -v "$cand" >/dev/null && "$cand" -IB -c 'import sys' >/dev/null 2>&1; then
    controller="$cand"; break
  fi
done
mode="${1:---inventory}"
if (( $# )); then shift; fi
case "$mode" in
 --inventory|--help|-h)
    exec "$controller" scripts/preflight.py "$mode" "$@" ;;
 --install|--download|--check) ;;
 *) echo 'Choose --inventory, --install, --download or --check' >&2; exit 2 ;;
esac
# Explicit option allowlist prevents --help from falling through into a pip install.
extra=("$@")
while (( $# )); do
  case "$1" in
    --help|-h) exec "$controller" scripts/preflight.py --help ;;
    --dtype|--revision) [[ $# -ge 2 && "$2" != -* ]] || { echo 'Missing option value' >&2; exit 2; }; shift 2 ;;
    *) echo "Unknown setup argument: $1" >&2; exit 2 ;;
  esac
done
set -- "${extra[@]}"
py="$TT_WORKSPACE/venv/bin/python"
if [[ "$mode" = --install ]]; then
  base=$("$controller" -B scripts/hostcheck.py --select)
  "$base" scripts/preflight.py --host "$@"
  args=()
  replay_v11=0
  if [[ -n "${TT_FROZEN_CONSTRAINTS:-}" ]]; then
    [[ -f "$TT_FROZEN_CONSTRAINTS" ]] || { echo 'Missing constraints file' >&2; exit 2; }
    if [[ "$TT_FROZEN_CONSTRAINTS" -ef requirements-v11-l4.txt ]]; then
      # The opt-in profile should never replace packages in an existing environment.
      [[ ! -e "$TT_WORKSPACE/venv" ]] || { echo 'Use a fresh workspace for v11 replay' >&2; exit 2; }
      "$base" -IBc 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' ||
        { echo 'The v11 replay profile targets CPython 3.12' >&2; exit 2; }
      echo 'f33b5a52442447c7008ea861a6dbcb351f0e0c208569d519c7af903ee96650ab  requirements-v11-l4.txt' | sha256sum --check
      replay_v11=1
    fi
    args+=(-c "$TT_FROZEN_CONSTRAINTS")
  fi
  mkdir -p "$TT_WORKSPACE/provenance"
  if [[ ! -x "$py" ]]; then
    "$base" -Im venv --without-pip "$TT_WORKSPACE/venv"
  fi
  "$py" scripts/preflight.py --venv "$@"
  if ! "$py" -Im pip --version >/dev/null 2>&1 && ! "$py" -Im ensurepip --default-pip; then
    # The outer pip may bootstrap an empty child. Its installed packages stay separate.
    for launcher in "$base" "$controller"; do
      if "$launcher" -Im pip --python "$py" --version >/dev/null 2>&1; then
        "$launcher" -Im pip --python "$py" install --no-cache-dir 'pip==25.2'
        break
      fi
    done
  fi
  "$py" -Im pip install --disable-pip-version-check --no-cache-dir 'pip==25.2'
  if "$py" -Ic 'import sys; sys.exit(sys.version_info[:2] != (3, 13))'; then
    echo 'Experimental Python 3.13. Requiring wheels for compiled dependencies.' >&2
    args+=(--only-binary=vllm,torch,torchvision,torchaudio,xformers,numba,numpy,tokenizers,safetensors)
  fi
  "$py" -Im pip install --disable-pip-version-check --no-cache-dir --prefer-binary "${args[@]}" -r requirements-gpu.txt
  "$py" -Im pip check
  "$py" -Im pip freeze --all > "$TT_WORKSPACE/provenance/pip-freeze.txt.tmp"
  mv "$TT_WORKSPACE/provenance/pip-freeze.txt.tmp" "$TT_WORKSPACE/provenance/pip-freeze.txt"
  if (( replay_v11 )); then
    cmp <(LC_ALL=C sort requirements-v11-l4.txt) <(LC_ALL=C sort "$TT_WORKSPACE/provenance/pip-freeze.txt") ||
      { echo 'Resolved package set differs from the v11 profile. Stop and inspect both files.' >&2; exit 2; }
  fi
  exec "$py" scripts/preflight.py --hardware "$@"
fi
[[ -x "$py" ]] || { echo 'Install the isolated venv first' >&2; exit 2; }
exec "$py" scripts/preflight.py "$mode" "$@"
