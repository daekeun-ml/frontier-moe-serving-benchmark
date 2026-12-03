"""Run an isolated B200 server or measure it with the client from the same image."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.request import urlopen

from . import bench, log, models, results, server, smoke

# Linux amd64 image manifests. The December 1 Ergo release needs its model-specific build.
STABLE = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
ERGO = "vllm/vllm-openai@sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37"
INKLING2 = "vllm/vllm-openai@sha256:0d5aafe16c245f82963b5ca38eb8143d93be77798ba5d36f9cf1032e2e3fa6da"
MODEL_IMAGES = {
    "ergo-mxfp4": ERGO,
    "inkling-2-small-mxfp8": INKLING2,
    # The 0.34.0 FA4 relative-attention warmup faults on this B200 checkpoint.
    # The nightly has the updated Blackwell relative-attention implementation.
    "inkling-nvfp4": INKLING2,
}
REVISIONS = {
    "ergo-mxfp4": "368c86648a928e769539f3f720a42aa85450d1eb",
    "deepseek-v4.1-flash-1017": "08c8657f02291e11b6f6b63e0e16014f8e748518",
    "inkling-2-small-mxfp8": "14f2cb29a5d0f4c1fda8f645fa339e936c2147a2",
}
ERGO_DRAFT_REV = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
# External draft checkpoints mounted alongside the original target.
DSPARK_DRAFTS = {
    "ergo-mxfp4": ("Amazon-FMR/Ergo-dspark", ERGO_DRAFT_REV),
    "glm-5.2-fp8": ("RedHatAI/GLM-5.2-speculator.dspark", "cc714308fc4ad68b667a6a71bbf2a344c2ef903b"),
    "ax-k2-fp8": ("skt/A.X-K2-DSpark", "0b278334dfce313dd54dca45b79c5df40f7bf212"),
}
DEEPSEEK_DSPARK = "deepseek-ai/DeepSeek-V4-Pro-DSpark"
_log = log.get("current")


def result_dir(model: models.Model, spec: str) -> Path:
    prefix = "bench-results" if model.key in REVISIONS else "bench-results-current"
    if spec in ("off", "on"):
        return model.root / f"{prefix}-spec-{spec}"
    return model.root / f"{prefix}-{spec}"


def saved_result_dir(model: models.Model, method: str) -> Path:
    """Read earlier spec-on runs only when they used this method."""
    folder = result_dir(model, method)
    if method == "off" or all((folder / f"{s.key}.json").is_file() for s in bench.SCENARIOS):
        return folder
    previous = result_dir(model, "on")
    record = previous / "smoke.json"
    if record.is_file():
        meta = json.loads(record.read_text())
        if results.decoding_method(meta) == method and (
            not folder.exists() or all((previous / f"{s.key}.json").is_file() for s in bench.SCENARIOS)
        ):
            return previous
    return folder


def runtime_image(base: str) -> tuple[str, str]:
    """Resolve an immutable local image, rebuilding if its base or recipe changes."""
    import fcntl  # Linux GPU serving; other runner commands also work outside Linux.

    recipe = (models.REPO_ROOT / "scripts/current-runtime.Dockerfile").read_bytes()
    digest = hashlib.sha256(base.encode() + b"\n" + recipe).hexdigest()
    tag = f"frontier-moe-vllm:{digest[:20]}"
    inspect = ["docker", "image", "inspect", "--format", "{{.Id}}", tag]
    locks = Path.home() / ".cache/frontier-moe-serving-benchmark"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        present = subprocess.run(inspect, capture_output=True, text=True)
        if present.returncode == 0:
            return present.stdout.strip(), tag
        subprocess.run(["docker", "build", "--build-arg", f"BASE_IMAGE={base}", "--tag", tag, "-"],
                       input=recipe, check=True)
        return subprocess.check_output(inspect, text=True).strip(), tag


def engine_args(model: models.Model, spec: str) -> list[str]:
    spec = model.decoding_method(spec)
    key = model.key
    if key == "inkling-2-small-mxfp8":
        args = ["--reasoning-parser", "inkling", "--enable-auto-tool-choice", "--tool-call-parser", "inkling"]
        if spec == "dspark":
            args += ["--speculative-config", json.dumps({
                "method": "dspark", "num_speculative_tokens": model.dspark_tokens,
                "draft_sample_method": "probabilistic"})]
        return args
    if key == "ergo-mxfp4":
        args = ["--enable-expert-parallel", "--moe-backend", "deep_gemm_mega_moe",
                "--attention-backend", "FLASHINFER", "--kv-cache-dtype", "fp8",
                "--kv-cache-dtype-skip-layers", "sliding_window",
                "--attention-config", '{"disable_flashinfer_q_quantization":true,"use_trtllm_attention":true}',
                "--reasoning-parser", "ergo", "--tool-call-parser", "ergo", "--enable-auto-tool-choice"]
        if spec == "dspark":
            draft = {"method": "dspark", "model": str(model.weights.parent / "Ergo-dspark"),
                     "num_speculative_tokens": model.dspark_tokens, "attention_backend": "FLASH_ATTN",
                     "draft_sample_method": "probabilistic", "rejection_sample_method": "block"}
            args += ["--speculative-config", json.dumps(draft), "--draft-kv-pool"]
        return args
    if key == "deepseek-v4.1-flash-1017":
        args = ["--tokenizer-mode", "deepseek_v41", "--reasoning-parser", "deepseek_v41",
                "--tool-call-parser", "deepseek_v41", "--enable-auto-tool-choice",
                "--language-model-only", "--attention-config",
                '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}',
                "--engram-config", '{"cpu_offload":true,"use_thp":true}']
        if spec == "dspark":
            args += ["--speculative-config", json.dumps({
                "method": "dspark", "num_speculative_tokens": model.dspark_tokens,
                "draft_sample_method": "probabilistic", "rejection_sample_method": "block",
                "enable_adaptive_verification": True})]
        return args
    parsers = {
        "deepseek-v4-pro-fp8": ("deepseek_v4", "deepseek_v4"),
        "glm-5.2-fp8": ("glm45", "glm47"),
        "mimo-2.5-pro-fp8": ("mimo", "mimo"),
        # Ring's template emits <tool_call>name plus <arg_key>/<arg_value>
        # pairs and <think> blocks, the XML grammar supported by Ling3.
        "ring-2.6-1t-fp8": ("ling3", "ling3"),
        "inkling-nvfp4": ("inkling", "inkling"),
        "nemotron-3-ultra-bf16": ("nemotron_v3", "qwen3_coder"),
        "k-exaone-2.0-fp8": ("qwen3", "qwen3_xml"),
        "k-exaone-2.0-nvfp4": ("qwen3", "qwen3_xml"),
        "ax-k2-fp8": ("deepseek_v3", "hermes"),
    }
    extra = ["--trust-remote-code"]
    if key in parsers:
        reasoning, tool = parsers[key]
        extra += ["--reasoning-parser", reasoning, "--tool-call-parser", tool, "--enable-auto-tool-choice"]
    decode_graphs = ["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}']
    legacy_flags = {
        "deepseek-v4-pro-fp8": ["--tokenizer-mode", "deepseek_v4", "--enable-expert-parallel",
                                "--kv-cache-dtype", "fp8", "--block-size", "256",
                                "--attention-config", '{"indexer_kv_dtype":"mxfp4"}',
                                "--moe-backend", "deep_gemm_mega_moe"],
        "inkling-nvfp4": ["--tokenizer-mode", "inkling", "--kernel-config", '{"enable_flashinfer_autotune":false}'],
        "mimo-2.5-pro-fp8": ["--generation-config", "vllm"],
        "glm-5.2-fp8": ["--kv-cache-dtype", "fp8_e4m3"],
        "nemotron-3-ultra-bf16": ["--kv-cache-dtype", "fp8", "--mamba-backend", "triton", "--mamba-ssm-cache-dtype", "float32"],
        # Inductor's fused FP8/gate kernel failed during TP8 memory profiling.
        # Capture the native sparse decode kernels directly without Inductor.
        "ax-k2-fp8": ["--moe-backend", "deep_gemm", "--compilation-config",
                      '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'],
        "k-exaone-2.0-fp8": [*decode_graphs, "--moe-backend", "deep_gemm"],
        "k-exaone-2.0-nvfp4": decode_graphs,
    }
    extra.extend(legacy_flags.get(key, []))
    if spec == "mtp":
        extra += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": model.mtp_tokens})]
    if spec == "dspark":
        draft = {"method": "dspark", "num_speculative_tokens": model.dspark_tokens}
        if key in DSPARK_DRAFTS:
            draft["model"] = str(model.weights.parent / DSPARK_DRAFTS[key][0].split("/")[-1])
        if key == "deepseek-v4-pro-fp8":
            draft["draft_sample_method"] = "probabilistic"
        if key == "ax-k2-fp8":
            extra.append("--no-async-scheduling")
        extra += ["--speculative-config", json.dumps(draft)]
    return extra


def local_revision(weights: Path) -> str | None:
    metadata = weights / ".cache/huggingface/download/config.json.metadata"
    return metadata.read_text().splitlines()[0] if metadata.is_file() else None


def spec_counters(base_url: str) -> dict[str, int]:
    names = {"vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
             "vllm:spec_decode_num_accepted_tokens_total"}
    counters: dict[str, int] = {}
    with urlopen(f"{base_url}/metrics", timeout=10) as response:
        for line in response.read().decode().splitlines():
            name = line.split("{", 1)[0].split(" ", 1)[0]
            if name in names:
                counters[name] = counters.get(name, 0) + int(float(line.rsplit(maxsplit=1)[-1]))
    return counters


def _target(model: models.Model, method: str) -> models.Model:
    if model.key == "deepseek-v4-pro-fp8" and method == "dspark":
        return replace(model, weights=model.weights.parent / DEEPSEEK_DSPARK.split("/")[-1], repo=DEEPSEEK_DSPARK)
    return model


def _startup_details(path: Path) -> str:
    lines = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace")).splitlines()
    causes = []
    for line in lines:
        message = re.sub(r"^.*?\[[\w./-]+\.py:\d+\]\s*", "", line).strip()
        if (re.search(r"\b\w*(?:Error|Exception):\s*\S|cudaError[A-Z]\w+|CUDA out of memory", message)
                and message not in causes):
            causes.append(message)
            if len(causes) == 3:
                break
    return " | ".join(causes or lines[-2:])[:1600]


def check_weights(model: models.Model) -> None:
    weights = model.weights
    index = weights / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError(f"Missing checkpoint index: {index}")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if missing := [s for s in shards if not (weights / s).is_file()]:
        raise ValueError(f"{len(missing)} checkpoint shards missing from {weights}")


def preflight(model: models.Model) -> int:
    try:
        check_weights(model)
        docker_version = subprocess.check_output(
            ["docker", "version", "--format", "{{.Server.Version}}"], text=True).strip()
        devices = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        count = sum(line.startswith("GPU ") for line in devices.splitlines())
        if count < 8:
            raise ValueError(f"TP8 needs eight GPUs, found {count}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        _log.error("%s", exc)
        return 1
    _log.info("Checkpoint, Docker %s and %s GPUs available: %s", docker_version, count, model.key)
    return 0


@contextmanager
def running(model: models.Model, args: argparse.Namespace, out: Path):
    method = model.decoding_method(args.spec)
    model = _target(model, method)
    weights = model.weights
    check_weights(model)
    if server.served_model(args.port):
        raise ValueError(f"A model is already serving on port {args.port}")
    base_image = MODEL_IMAGES.get(model.key, STABLE)
    image, tag = runtime_image(base_image)
    engine = [str(weights), "--served-model-name", model.served_name, "--tensor-parallel-size", "8",
              "--max-model-len", str(args.max_model_len), "--max-num-seqs", "32",
              "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.90",
              "--port", str(args.port), *engine_args(model, method)]
    if args.action == "bench":
        engine.append("--no-enable-prefix-caching")
    default_timeout = 7200 if model.key == "deepseek-v4.1-flash-1017" else 3600
    timeout = int(os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S", str(default_timeout)))
    if timeout <= 0:
        raise ValueError("VLLM_ENGINE_READY_TIMEOUT_S must be positive")
    serve_env = {"VLLM_ENGINE_READY_TIMEOUT_S": str(timeout)}
    if model.key in {"deepseek-v4.1-flash-1017", "inkling-nvfp4"}:
        serve_env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if model.key not in REVISIONS and model.key not in {"glm-5.2-fp8", "nemotron-3-ultra-bf16"}:
        # These profiles use the existing model scripts' on-demand DeepGEMM
        # compilation and the runner's discarded warmup before each scenario.
        serve_env["VLLM_DEEP_GEMM_WARMUP"] = "skip"
    cache = weights.parent.parent / "frontier-bench/cache" / base_image.split(":")[-1][:12]
    cache.mkdir(parents=True, exist_ok=True)
    docker_args = ["docker", "run", "-d", "--gpus", "all", "--ipc=host",
                   "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                   "-p", f"127.0.0.1:{args.port}:{args.port}",
                   "-v", f"{weights}:{weights}:ro", "-v", f"{cache}:/root/.cache"]
    for key, value in serve_env.items():
        docker_args += ["--env", f"{key}={value}"]
    if args.action == "bench":
        docker_args += ["-v", f"{out}:{out}"]
    imex = Path("/dev/nvidia-caps-imex-channels/channel0")
    if imex.exists():
        docker_args += ["--device", str(imex)]
    draft_meta = {}
    if method == "dspark" and model.key in DSPARK_DRAFTS:
        repo, revision = DSPARK_DRAFTS[model.key]
        draft = weights.parent / repo.split("/")[-1]
        if not (draft / "config.json").is_file() or not any(draft.glob("*.safetensors")):
            raise ValueError(f"Download {repo} at {revision} into {draft}")
        docker_args += ["-v", f"{draft}:{draft}:ro"]
        draft_meta = {"draft_repo": repo, "draft_revision": local_revision(draft)}
    command = engine
    patch_meta = {}
    patches = {"k-exaone-2.0-nvfp4": "patch-exaone-lm-head.sh", "ax-k2-fp8": "patch-axk2-support.sh"}
    if method == "mtp":
        patches.update({"inkling-nvfp4": "patch-inkling-mtp.sh", "ring-2.6-1t-fp8": "patch-ring-mtp.sh"})
    if model.key in patches:
        patch = models.REPO_ROOT / "scripts" / patches[model.key]
        docker_args += ["--entrypoint", "bash", "-v", f"{patch}:/tmp/benchmark-model-patch.sh:ro"]
        command = ["-c", 'set -e\nbash /tmp/benchmark-model-patch.sh --installed "$1"\nexec vllm serve "$@"',
                   "serve", *engine]
        patch_meta = {"compatibility_patch": str(patch.relative_to(models.REPO_ROOT)),
                      "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
        if model.key == "ax-k2-fp8":
            patch_meta["vendor_model_revision"] = "2146b39e34e1438b1e0b5e5f4aa4163fe95d909a"
    container = subprocess.check_output([*docker_args, image, *command], text=True).strip()
    path = models.REPO_ROOT / ".logs" / f"{model.key}-{method}-{log.utc_stamp()}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    _log.info("Container %s / log %s", container[:12], path)
    try:
        with path.open("w") as stream, subprocess.Popen(
            ["docker", "logs", "-f", container], stdout=stream, stderr=subprocess.STDOUT
        ) as logger:
            try:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    if server.served_model(args.port) == model.served_name:
                        break
                    if logger.poll() is not None:
                        raise server.StartupError(f"Container exited. {_startup_details(path)}\nLog: {path}")
                    time.sleep(3)
                else:
                    raise server.StartupError(f"Timed out waiting for the model. See {path}")
                query = ("import importlib.metadata as m,json;print(json.dumps({k:m.version(k) "
                         "for k in ('vllm','torch','transformers','flashinfer-python','opentelemetry-api')}))")
                versions = json.loads(subprocess.check_output(["docker", "exec", container, "python3", "-c", query]))
                meta = {"image": image, "base_image": base_image, "runtime_tag": tag,
                        "packages": versions, "revision": local_revision(weights),
                        "engine_args": engine, "spec": "off" if method == "off" else "on",
                        "decoding_method": method, "checkpoint": model.repo,
                        "container_id": container, **draft_meta, **patch_meta}
                bench_command = ("docker", "exec", "--user", f"{os.getuid()}:{os.getgid()}",
                                 "--env", "HOME=/tmp", container, "vllm")
                yield server.ServerHandle(model, "current", args.port, path, model.served_name,
                                          server._parse_kv_cache(path.read_text(errors="replace")),
                                          versions["vllm"], env=serve_env, bench_command=bench_command,
                                          runtime_meta=meta)
            finally:
                logger.terminate()
    finally:
        subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL, check=False)


def run(args: argparse.Namespace) -> int:
    model = models.get(args.model)
    try:
        method = model.decoding_method(args.spec)
    except ValueError as exc:
        _log.error("%s", exc)
        return 1
    # Keep historical measurements under their original wheel and configuration.
    default = result_dir(model, method)
    if args.action == "verify":
        default = model.root / f"current-verification-spec-{method}"
    out = (Path(args.out) if args.out else default).resolve()
    if args.action != "serve":
        out.mkdir(parents=True, exist_ok=True)
    try:
        with running(model, args, out) as handle:
            if args.action == "serve":
                _log.info("Serving %s on %s", model.served_name, handle.base_url)
                return int(subprocess.check_output(
                    ["docker", "wait", handle.runtime_meta["container_id"]], text=True).strip())
            check = smoke.run(handle.base_url, handle.served_name)
            extra_checks = {}
            passed = check.passed
            if passed and model.key == "ax-k2-fp8":
                top_k = json.loads((model.weights / "config.json").read_text())["index_topk"]
                retrieval = smoke.sparse_retrieval(handle.base_url, handle.served_name, top_k)
                extra_checks["sparse_retrieval"] = retrieval
                # An API error on this input is a serving failure. Keep a
                # completed response's retrieval accuracy as a separate result.
                passed = "error" not in retrieval
                _log.info("A.X K2 sparse retrieval: %s", retrieval)
            (out / "smoke.json").write_text(json.dumps(
                {**handle.metadata(), **asdict(check), **extra_checks, "passed": passed,
                 "checked_at": log.utc_stamp()}, indent=2, ensure_ascii=False) + "\n")
            if args.action == "bench":
                (out / "failure.json").unlink(missing_ok=True)
            if not passed:
                return 2
            if args.action == "bench":
                (out / "spec-counters.json").unlink(missing_ok=True)
                bench.run(handle, out, warmup=not getattr(args, "no_warmup", False))
                if method != "off":
                    counters = spec_counters(handle.base_url)
                    (out / "spec-counters.json").write_text(json.dumps({
                        "scope": "server lifetime including smoke, warmups and measurements",
                        "counters": counters,
                    }, indent=2) + "\n")
                print(results.summary(results.load(out), label=method))
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError, server.StartupError, bench.BenchError) as exc:
        _log.error("%s", exc)
        if args.action in {"verify", "bench"}:
            target = _target(model, method)
            failure = out / ("smoke.json" if args.action == "verify" else "failure.json")
            failure.write_text(json.dumps({
                "model_key": model.key, "base_image": MODEL_IMAGES.get(model.key, STABLE),
                "decoding_method": method, "checkpoint": target.repo, "revision": local_revision(target.weights),
                "checked_at": log.utc_stamp(),
                "passed": False, "error": str(exc),
            }, ensure_ascii=False, indent=2) + "\n")
        return 1
