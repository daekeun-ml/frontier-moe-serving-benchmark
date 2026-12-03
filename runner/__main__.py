"""CLI: python -m runner <command>

  list                              Print the model registry
  current <serve|verify|bench> MODEL  Run with the pinned current GPU image
  preflight <model>                 Check the environment only
  verify <model> [--mode uv|docker] Start and validate correctness
  bench <model> [--use-mtp | --use-dspark]   Start and benchmark
  summary <result-dir>              Print a result table
  compare <dir-a> <dir-b>           Compare two runs
  overview                          Print the cross-model table
  estimate [repo]                   Check HBM fit (interactive without a repo)
  run-all [models...]               Run the complete pipeline
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import unicodedata
from pathlib import Path

from . import bench, current, estimate, gpu, log, models, overview, preflight, results, server, smoke

_log = log.get("cli")
LOG_DIR = models.REPO_ROOT / ".logs"


def _serve_env(model: models.Model, spec: str, bench_mode: bool) -> dict[str, str]:
    if spec != "off" and (spec == "dspark" or not model.mtp_tokens or not model.supports_spec_decoding()):
        raise ValueError(f"{model.key}: 이 실행 스크립트에는 {spec} 설정이 없습니다. 12월 환경은 --mode current를 사용하세요.")
    env = {"BENCH_MODE": "1"} if bench_mode else {}
    env.update(model.spec_env("off" if spec == "off" else "on"))
    return env


def _uses_current(model: models.Model, mode: str | None, spec: str = "off") -> bool:
    return mode == "current" or (mode is None and (model.key in current.REVISIONS or spec in ("mtp", "dspark")))


def _display_width(s: str) -> int:
    """Terminal columns, counting wide (Hangul/CJK) characters as two."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _display_width(s))


def cmd_list(args: argparse.Namespace) -> int:
    rows = [("폴더", "served-name", "정밀도", "current 추측 디코딩", "가중치")]
    for m in models.all_models():
        rows.append(
            (
                m.key,
                m.served_name,
                m.precision,
                " / ".join(m.decoding_methods()),
                "O" if m.weights.is_dir() else "없음",
            )
        )
    widths = [max(_display_width(r[i]) for r in rows) for i in range(len(rows[0]))]
    for i, row in enumerate(rows):
        print("  ".join(_pad(c, w) for c, w in zip(row, widths)).rstrip())
        if i == 0:
            print("  ".join("-" * w for w in widths))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    model = models.get(args.model)
    if _uses_current(model, args.mode):
        return current.preflight(model)
    problems = preflight.check(model, needs_deepgemm=not args.no_deepgemm)
    if problems:
        return 1
    _log.info("preflight 통과: %s", model.key)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    model = models.get(args.model)
    if _uses_current(model, args.mode, args.spec):
        args.action, args.out = "verify", None
        return current.run(args)
    args.mode = args.mode or "uv"
    try:
        handle = server.start(
            model, mode=args.mode, port=args.port, env=_serve_env(model, args.spec, False), log_dir=LOG_DIR
        )
    except (ValueError, server.StartupError) as e:
        _log.error("기동 실패: %s", e)
        return 1

    result = smoke.run(handle.base_url, handle.served_name)
    if result.passed:
        _log.info("PASS %s (%s)", model.key, args.mode)
        return 0
    _log.error("FAIL %s (%s): %s", model.key, args.mode, "; ".join(result.notes))
    return 2


def cmd_bench(args: argparse.Namespace) -> int:
    model = models.get(args.model)
    if _uses_current(model, args.mode, args.spec):
        args.action = "bench"
        return current.run(args)
    args.mode = args.mode or "uv"
    try:
        bench.check_bench_available(model)
    except bench.BenchError as e:
        _log.error("%s", e)
        return 1

    legacy_spec = "off" if args.spec == "off" else "on"
    out_dir = Path(args.out) if args.out else model.root / f"bench-results-spec-{legacy_spec}"

    try:
        handle = server.start(
            model, mode=args.mode, port=args.port, env=_serve_env(model, args.spec, True), log_dir=LOG_DIR
        )
    except (ValueError, server.StartupError) as e:
        _log.error("기동 실패: %s", e)
        return 1

    result = smoke.run(handle.base_url, handle.served_name)
    if not result.passed:
        _log.error("정답 검증 실패로 벤치마크를 중단합니다: %s", "; ".join(result.notes))
        return 2

    try:
        bench.run(handle, out_dir, warmup=not args.no_warmup)
    except bench.BenchError as e:
        _log.error("벤치마크 실패: %s", e)
        return 3

    print()
    print(results.summary(results.load(out_dir), label=f"spec={args.spec}"))
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    rows = results.load(Path(args.result_dir))
    if not rows:
        _log.error("결과 JSON을 찾지 못했습니다: %s", args.result_dir)
        return 1
    print(results.summary(rows, label=args.label))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    print(results.compare(Path(args.dir_a), Path(args.dir_b), args.label_a, args.label_b))
    return 0


def cmd_overview(args: argparse.Namespace) -> int:
    print("### 모델별 처리량 (출력 tok/s)\n")
    print(overview.table(current_only=args.current))
    print("\n### 추측 디코딩 효과\n")
    print(overview.spec_deltas(current_only=args.current))
    return 0


def _ask(prompt: str, default: str = "") -> str:
    """Prompt with a default shown in brackets; empty input takes the default."""
    shown = f"{prompt} [{default}]: " if default else f"{prompt}: "
    try:
        return input(shown).strip() or default
    except EOFError:
        return default


def cmd_estimate(args: argparse.Namespace) -> int:
    calib = estimate.load_calibration()

    repo = args.repo
    params_b, precision = args.params, args.precision
    ctx, util = args.ctx, args.util

    # Interactive only when nothing was given, so scripts and CI stay unaffected.
    if not repo and not params_b:
        _log.info("Paste the HuggingFace model URL, or type the repo id.")
        _log.info("Leave it blank to size an unreleased model from a parameter count.")
        repo = _ask("model URL or repo id")
        if not repo:
            bands = ", ".join(calib["bytes_per_param"])
            try:
                params_b = float(_ask("total params in B (e.g. 700)", "700"))
            except ValueError:
                _log.error("enter a number")
                return 2
            precision = _ask(f"precision ({bands})", "fp8")
        try:
            ctx = int(_ask("context length", str(ctx)))
        except ValueError:
            _log.error("enter a number")
            return 2

    try:
        if repo:
            # Accepts a pasted browser URL as well as a bare id.
            repo = estimate.parse_repo(repo)
            weights = estimate.lookup_weights(repo)
            kv = estimate.lookup_kv(repo, calib)
        else:
            weights = estimate.estimate_weights(params_b, precision, calib)
            kv = estimate.KV(None, "refused", "no repo id, so the architecture is unknown")
    except LookupError as e:
        _log.error("%s", e)
        return 2
    except urllib.error.HTTPError as e:
        # HF answers 401 for both a missing repo and a private one, so it cannot
        # be narrowed further from here.
        if e.code in (401, 403, 404):
            _log.error("%s: not found, or private and needs a token", repo)
        else:
            _log.error("lookup failed for %s: HTTP %s", repo, e.code)
        return 2
    except Exception as e:  # network, malformed json
        _log.error("lookup failed: %s", e)
        return 2

    target = repo or f"{params_b}B {precision}"
    lines, fits = estimate.fit_table(weights, kv, ctx=ctx, util=util)
    # The table goes to stdout so a per-line "INFO cli" prefix does not break
    # its columns, and so it can be piped. Diagnostics above still use _log.
    print()
    print(estimate.emphasise(target))
    for line in lines:
        print(estimate.emphasise(line))
    print()
    return 0 if fits else 1


def cmd_run_all(args: argparse.Namespace) -> int:
    keys = args.models or [m.key for m in models.all_models()]
    status: list[tuple[str, str, str]] = []

    for key in keys:
        model = models.get(key)
        _log.info("===== %s 시작 =====", model.key)

        if not model.weights.is_dir():
            status.append((model.key, "weights", "SKIP 가중치 없음"))
            continue
        if model.key in current.REVISIONS:
            for spec in ("off", *model.decoding_methods()):
                rc = current.run(argparse.Namespace(model=key, action="bench", spec=spec,
                                                    port=args.port, out=None, max_model_len=16384))
                status.append((model.key, f"bench-spec-{spec}", "OK" if rc == 0 else f"FAIL rc={rc}"))
            continue
        if preflight.check(model):
            status.append((model.key, "preflight", "FAIL"))
            continue

        for spec in ("off", "mtp"):
            if spec == "mtp" and not model.supports_spec_decoding():
                status.append((model.key, f"bench-spec-{spec}", "SKIP uv 레시피에 MTP 설정 없음"))
                continue
            argv = argparse.Namespace(
                model=model.key,
                mode="uv",
                port=args.port,
                spec=spec,
                out=None,
                no_warmup=False,
            )
            rc = cmd_bench(argv)
            status.append((model.key, f"bench-spec-{spec}", "OK" if rc == 0 else f"FAIL rc={rc}"))

        if model.serve_script("docker").is_file():
            argv = argparse.Namespace(model=model.key, mode="docker", port=args.port, spec="off")
            rc = cmd_verify(argv)
            status.append((model.key, "verify-docker", "PASS" if rc == 0 else f"FAIL rc={rc}"))

    if any(models.get(key).key not in current.REVISIONS for key in keys):
        gpu.stop_all()
    print("\n=== 요약 ===")
    for key, stage, res in status:
        print(f"  {key:24s} {stage:18s} {res}")
    return 0 if all("FAIL" not in r for _, _, r in status) else 1


def _decoding_flags(p: argparse.ArgumentParser) -> None:
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--use-mtp", "--use_mtp", dest="spec", action="store_const", const="mtp",
                       help="MTP 사용")
    flags.add_argument("--use-dspark", "--use_dspark", dest="spec", action="store_const", const="dspark",
                       help="DSpark 사용")
    flags.add_argument("--spec", choices=("off", "on"), help="이전 CLI 호환 옵션. on은 모델 기본 방식 사용")
    p.set_defaults(spec="off")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m runner", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="모델 레지스트리 출력").set_defaults(func=cmd_list)

    p = sub.add_parser("current", help="버전 고정된 최신 이미지로 B200 서빙·검증·벤치마크")
    p.add_argument("action", choices=("serve", "verify", "bench"))
    p.add_argument("model")
    _decoding_flags(p)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--out")
    p.set_defaults(func=current.run)

    p = sub.add_parser("preflight", help="환경 점검")
    p.add_argument("model")
    p.add_argument("--mode", choices=("uv", "current"))
    p.add_argument("--no-deepgemm", action="store_true")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("verify", help="기동 + 정답 검증")
    p.add_argument("model")
    p.add_argument("--mode", choices=("uv", "docker", "current"))
    p.add_argument("--max-model-len", type=int, default=16384, help="current 모드의 최대 문맥")
    p.add_argument("--port", type=int, default=8000)
    _decoding_flags(p)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("bench", help="기동 + 벤치마크")
    p.add_argument("model")
    p.add_argument("--mode", choices=("uv", "docker", "current"))
    p.add_argument("--max-model-len", type=int, default=16384, help="current 모드의 최대 문맥")
    p.add_argument("--port", type=int, default=8000)
    _decoding_flags(p)
    p.add_argument("--out", help="결과 디렉터리 (기본: models/<key>/bench-results-spec-<spec>)")
    p.add_argument("--no-warmup", action="store_true", help="워밍업 런 생략 (권장하지 않음)")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("summary", help="결과 표 출력")
    p.add_argument("result_dir")
    p.add_argument("--label")
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("compare", help="두 런 비교")
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("overview", help="모델 간 비교표")
    p.add_argument("--current", action="store_true", help="current 이미지로 측정한 결과만 표시")
    p.set_defaults(func=cmd_overview)

    p = sub.add_parser("estimate", help="HBM 적합성 판정 (다운로드 전)")
    p.add_argument("repo", nargs="?", help="HF model URL or repo id. omit to be prompted")
    p.add_argument("--params", type=float, help="total params in B, only when the repo is unknown")
    p.add_argument("--precision", default="fp8", help="fp8 / nvfp4 / bf16, used with --params")
    p.add_argument("--ctx", type=int, default=estimate.DEFAULT_CTX)
    p.add_argument("--util", type=float, default=estimate.DEFAULT_UTIL, help="gpu-memory-utilization")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("run-all", help="전체 파이프라인")
    p.add_argument("models", nargs="*")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_run_all)

    return ap


def main() -> int:
    args = build_parser().parse_args()
    path = log.setup(LOG_DIR, f"runner-{args.command}", verbose=args.verbose)
    _log.debug("실행 로그: %s", path)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
