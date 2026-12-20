"""Offline by default. Only --download contacts Hugging Face, never the Colab billing API."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from importlib import metadata

REPO = "bigai-NPR/NPR-4B"
REVISION = "4e108aa0b95103716e4a914ce2323f53bb68e048"
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = '/content/tt14'
GiB = 1024**3
ASSETS = {"added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json",
          "merges.txt", "model.safetensors.index.json", "special_tokens_map.json",
          "tokenizer.json", "tokenizer_config.json", "vocab.json"}
SHARDS = {f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
TOKENIZER_ASSETS = ASSETS - {"generation_config.json", "model.safetensors.index.json"}
ASSETS |= SHARDS


def need(ok, message):
    if not ok:
        raise ValueError(message)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(work):
    parent = next(p for p in (work, *work.parents) if p.exists())
    info = {"workspace": str(work), "machine": platform.machine(), "platform": platform.system(),
            "python": platform.python_version(), "free_GiB": round(shutil.disk_usage(parent).free / GiB, 2)}
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                memory = min(memory, int(Path(path).read_text().strip()))
            except (OSError, ValueError):
                pass
        info["ram_GiB"] = round(memory / GiB, 2)
    except (AttributeError, OSError, ValueError):
        info["ram_GiB"] = None
    fields = "name,compute_cap,memory.total,memory.free,driver_version"
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv"], text=True,
            stderr=subprocess.DEVNULL, timeout=12).splitlines()
    except (OSError, subprocess.SubprocessError):
        info["nvidia_smi"] = []
    return info


def python_version(version, impl, free_threaded):
    need(impl == 'cpython' and not free_threaded, 'Use standard CPython with the GIL')
    if version == (3, 13):
        need(os.environ.get('TT_ALLOW_PY313') == '1',
             'Python 3.13 is experimental and requires TT_ALLOW_PY313=1')
    else:
        need(version in {(3, 11), (3, 12)}, 'Use Python 3.12 or 3.11')


def workspace(work):
    need(work.is_absolute() and work.resolve() != Path("/") and ".." not in work.parts,
         "Use an absolute dedicated workspace")
    need(not (work/"venv").is_symlink(), "Refusing a linked workspace venv")


def isolation_config(venv):
    cfg = (venv/"pyvenv.cfg").read_text().lower()
    flags = [line.split("=", 1)[1].strip() for line in cfg.splitlines()
             if "=" in line and line.split("=", 1)[0].strip() == "include-system-site-packages"]
    need(flags == ["false"], "Refusing a non-isolated venv")


def host(work, isolated):
    need(platform.system() == "Linux" and platform.machine() == "x86_64", "Expected Linux x86_64")
    python_version(sys.version_info[:2], sys.implementation.name, sysconfig.get_config_var("Py_GIL_DISABLED"))
    workspace(work)
    if isolated:
        need(sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == (work/"venv").resolve(),
             "Not the isolated project interpreter")
        isolation_config(work/"venv")


def check_l4(device, sm, dtype):
    need(dtype == "bfloat16", "TT14 requires bfloat16")
    need(device in {"NVIDIA L4", "L4"} and sm == (8, 9), "TT14 requires one NVIDIA L4 (SM 8.9)")


def check_host_gpu(rows, dtype):
    """Reject an unsuitable Colab GPU before the isolated install."""
    need(len(rows) == 2, "Expected one L4 in nvidia-smi before installation")
    name, capability, *_ = rows[1].split(",")
    check_l4(name.strip(), tuple(map(int, capability.strip().split("."))), dtype)


def direct_pins():
    pins = {}
    for cfg in ("requirements-gpu.txt", "requirements-analysis.txt"):
        for line in (PROJECT/cfg).read_text().splitlines():
            if line.startswith(("#", "-")) or not line.strip():
                continue
            pkg, pin = line.split("==")
            pins[pkg] = pin
    return pins


def check_packages():
    versions = {}
    for pkg, pin in direct_pins().items():
        v = metadata.version(pkg)
        need(v.split("+")[0] == pin, f"{pkg}: expected {pin}, found {v}")
        versions[pkg] = v
    if sys.version_info[:2] == (3, 13) and sys.prefix != sys.base_prefix:
        for pkg in versions:
            location = Path(metadata.distribution(pkg).locate_file("")).resolve()
            need(location.is_relative_to(Path(sys.prefix).resolve()), f"{pkg} outside the venv")
        subprocess.run([sys.executable, "-I", "-m", "pip", "check"], check=True)
    return versions


def hardware(dtype):
    packages = check_packages()
    import torch
    need(torch.cuda.is_available(), "CUDA unavailable. Do not start inference.")
    need(torch.cuda.device_count() == 1, "Select exactly one GPU via CUDA_VISIBLE_DEVICES.")
    cc = torch.cuda.get_device_capability(0)
    check_l4(torch.cuda.get_device_name(0), cc, dtype)
    need(torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 check failed")
    # Exercise both the compiled extension import and a tiny real CUDA kernel.
    import vllm._C  # noqa: F401
    from vllm import LLM, SamplingParams  # noqa: F401
    x = torch.ones((8, 8), device="cuda", dtype=getattr(torch, dtype))
    need((x @ x)[0, 0].item() == 8, "CUDA precision smoke failed")
    free, total = torch.cuda.mem_get_info()
    return {"packages": packages, "cuda": torch.version.cuda, "selected_dtype": dtype,
            "device": torch.cuda.get_device_name(0), "capability": list(cc),
            "gpu_memory_free": free, "gpu_memory_total": total}


def check_marker(record, revision, complete=True):
    need(record.get("repo") == REPO and record.get("revision") == revision == REVISION,
         "Unknown revision or repository. Choose a clean workspace.")
    need(record.get("complete") is complete, "Model not fully verified")
    files = record.get("files", {})
    need(set(files) == ASSETS, "Wrong model file inventory")
    for name, f in files.items():
        need(type(f.get("size")) is int and f["size"] > 0, f"Invalid asset size: {name}")
        need(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", f.get("remote", "")),
             f"Invalid remote digest: {name}")
        if name in SHARDS:
            need(len(f["remote"]) == 64, "Missing LFS weight hash")
        if complete:
            need(re.fullmatch("[a-f0-9]{64}", f.get("sha256", "")), f"Missing local hash: {name}")


def model_context(folder):
    """Use the verified model config, never a tokenizer's sentinel model_max_length."""
    if not __package__ and str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from lab.design import POLICY
    from lab.backend import prompt_limit

    cfg = read(folder / "config.json")
    need(cfg.get("model_type") == "qwen3", "Unexpected architecture")
    positions = cfg.get("max_position_embeddings")
    context, cap, concurrent = POLICY["context"], POLICY["max_tokens"], POLICY["max_num_seqs"]
    limit = prompt_limit(context, cap)
    need(type(positions) is int and positions >= context,
         f"config.json max_position_embeddings={positions!r} cannot support max_model_len={context}")
    need(type(concurrent) is int and concurrent > 0, "Invalid scheduler concurrency")
    profile = dict(max_position_embeddings=positions, max_model_len=context, prompt_limit=limit,
                   max_num_seqs=concurrent, max_concurrent_tokens=concurrent * context)
    # Dense BF16 K/V payload only. No allocation, prefix sharing or memory-fit assertion.
    dims = {key: cfg.get(key) for key in ("num_hidden_layers", "num_key_value_heads", "head_dim")}
    if all(type(x) is int and x > 0 for x in dims.values()):
        bpt = 2 * 2 * dims["num_hidden_layers"] * dims["num_key_value_heads"] * dims["head_dim"]
        profile.update(dims, bf16_kv_bytes_per_token=bpt,
                       bf16_kv_bytes_at_full_context=bpt * context * concurrent)
    return profile


def verify_files(folder, record, complete=True, *, tokenizer_only=False):
    check_marker(record, REVISION, complete)
    need(not tokenizer_only or complete, "Tokenizer probe requires a completed local snapshot")
    allowed = ASSETS | {"TT_REVISION.json", ".cache"}
    need(all(x.name in allowed and not x.is_symlink() for x in folder.iterdir()),
         "Unexpected file or link in model directory")
    for name, f in record["files"].items():
        if tokenizer_only and name not in TOKENIZER_ASSETS:
            continue
        p = folder / name
        need(p.is_file() and p.stat().st_size == f["size"], f"Missing or partial {name}")
        local = digest(p)
        remote = local if len(f["remote"]) == 64 else digest(p, git=True)
        need(remote == f["remote"], f"Hub hash mismatch in {name}. Use a fresh folder.")
        if complete:
            need(local == f["sha256"], f"Local checksum mismatch in {name}")
        else:
            f["sha256"] = local
    if not tokenizer_only:
        need(set(read(folder/"model.safetensors.index.json")["weight_map"].values()) == SHARDS,
             "Weight shard index mismatch")
    return model_context(folder)


def ensure_snapshot(folder):
    marker = folder / "TT_REVISION.json"
    if marker.exists():
        old = read(marker)
        if old.get("complete") is True:
            verify_files(folder, old)
            return old
        check_marker(old, REVISION, complete=False)
    else:
        need(not folder.exists() or not any(folder.iterdir()), "Untracked weights; use a clean folder")
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, token=False)
    need(info.sha == REVISION, "Repository revision mismatch")
    files = {}
    for s in info.siblings:
        if s.rfilename in ASSETS:
            files[s.rfilename] = {"size": s.size, "remote": s.lfs.sha256 if s.lfs else s.blob_id}
    record = {"repo": REPO, "revision": REVISION, "files": files, "complete": False}
    check_marker(record, REVISION, complete=False)
    if marker.exists():
        need(record == old, "Snapshot inventory changed")
    folder.mkdir(exist_ok=True, parents=True)
    extra = sum(f["size"] for n, f in files.items() if not (folder/n).is_file()
                or (folder/n).stat().st_size != f["size"])
    need(shutil.disk_usage(folder).free >= extra + 3*GiB, "Not enough local disk for weights and staging")
    atomic(marker, record)
    snapshot_download(REPO, revision=REVISION, local_dir=folder, token=False,
                      allow_patterns=sorted(ASSETS), max_workers=2)
    verify_files(folder, record, complete=False)
    record["complete"] = True
    atomic(marker, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mutual = parser.add_mutually_exclusive_group()
    modes = ["inventory", "host", "venv", "hardware", "check", "download"]
    for name in modes:
        mutual.add_argument("--" + name, dest="mode", action="store_const", const=name)
    parser.add_argument("--dtype", choices=["bfloat16"], default="bfloat16")
    parser.add_argument("--revision", choices=[REVISION], default=REVISION)
    args = parser.parse_args()
    work = Path(os.environ.get("TT_WORKSPACE", DEFAULT_WORK)).expanduser()
    info = inventory(work)
    if args.mode in (None, "inventory"):
        print(json.dumps(info, indent=2))
        return
    host(work, args.mode != "host")
    if args.mode == "host":
        print(json.dumps(info, indent=2))
        check_host_gpu(info["nvidia_smi"], args.dtype)
        return
    if args.mode == "venv":
        return
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      VLLM_NO_USAGE_STATS="1")
    if args.mode != "download":
        os.environ["HF_HUB_OFFLINE"] = "1"
    info["experimental_py313"] = sys.version_info[:2] == (3, 13)
    info.update(hardware(args.dtype))
    if args.mode in ("download", "check"):
        model = work / "models" / "NPR-4B"
        need(not model.is_symlink(), "Do not symlink the model directory")
        record = ensure_snapshot(model) if args.mode == "download" else read(model/"TT_REVISION.json")
        if args.mode == "check":
            verify_files(model, record)
        from lab.backend import template_behavior
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
        template = template_behavior(tokenizer)
        info.update(model=REPO, revision=record["revision"], marker_sha256=digest(model/"TT_REVISION.json"),
                    template_probe_tokens=template["prompt_tokens"], template_behavior=template,
                    model_context=model_context(model))
    path = work/"provenance"/f"{args.mode}-{time.time_ns()}.json"
    atomic(path, info)
    print(json.dumps(info, indent=2))
    print("Evidence:", path)


if __name__ == "__main__":
    main()
