"""CLI entrypoint for VoiceGuard generate, audit, demo, bench, and report."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from voiceguard.classifier import SemanticViolationClassifier, get_classifier
from voiceguard.generator import Split, generate_dataset, write_calls_jsonl
from voiceguard.guardrail import LiveGuard, serve_guard
from voiceguard.metrics import compute_metrics, environment_info, format_metrics_table, metrics_from_summary
from voiceguard.models import Verdict, load_raw_call
from voiceguard.noise import NoiseLevel, apply_noise, apply_noise_to_call
from voiceguard.pipeline import AuditPipeline
from voiceguard.redteam import format_redteam_scorecard, run_redteam
from voiceguard.report import write_html_report
from voiceguard.rules import resolve_policy_path


def _load_ground_truth(jsonl_path: Path) -> dict[str, list[str]]:
    gt: dict[str, list[str]] = {}
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError:
            continue
        cid = obj.get("call_id")
        labels = obj.get("ground_truth")
        if isinstance(cid, str) and isinstance(labels, list):
            gt[cid] = [str(x) for x in labels]
    return gt


def _ensure_model(model_path: Path, seed: int) -> SemanticViolationClassifier:
    if model_path.exists():
        return SemanticViolationClassifier.load(model_path)
    clf = SemanticViolationClassifier(seed=seed)
    clf.save(model_path)
    return clf


def _remove_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def run_demo(
    out_dir: Path,
    n: int = 20000,
    workers: int | None = None,
    seed: int = 42,
    split: Split = "heldout",
    profile: str = "default",
    noise: NoiseLevel = "none",
) -> dict[str, Any]:
    """Train/load model, generate synthetic calls for split, audit, print metrics, write report.html."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    use_workers = workers if workers is not None else min(4, os.cpu_count() or 2)
    policy_path = resolve_policy_path(profile=profile)

    model_path = out_dir / "model.joblib"
    clf = _ensure_model(model_path, seed=seed)

    calls = generate_dataset(n=n, split=split, seed=seed)
    if noise != "none":
        calls = apply_noise(calls, level=noise, seed=seed)

    db_path = out_dir / "voiceguard.db"
    _remove_sqlite_files(db_path)

    pipeline = AuditPipeline(db_path=db_path, seed=seed, policy_path=policy_path, model_path=model_path)
    result = pipeline.run_records(calls, workers=use_workers)
    gt = {c.call_id: c.ground_truth for c in calls}
    cal = clf.calibration_report(calls[:1000])
    metrics = compute_metrics(
        result.verdicts,
        ground_truth=gt,
        latencies_ms=result.latencies_ms,
        total_elapsed_s=result.total_elapsed_s,
        workers=use_workers,
        calibration=cal,
        policy_path=policy_path,
    )
    metrics["split"] = split
    metrics["profile"] = profile
    metrics["noise"] = noise
    metrics["total_demo_wall_s"] = round(time.monotonic() - t0, 3)

    (out_dir / "verdicts.jsonl").write_text(
        "\n".join(v.to_canonical_json() for v in result.verdicts) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_html_report(
        result.verdicts,
        metrics,
        out_dir / "report.html",
        latencies_ms=result.latencies_ms,
        policy_path=policy_path,
        profile=profile,
    )
    return metrics


def _peak_memory_mb() -> float:
    """Return current process OS peak RSS in MiB (zero runtime overhead)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        return 0.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    return round(usage / divisor, 2)


def run_bench(
    out_dir: Path,
    n: int = 100000,
    workers: int | None = None,
    seed: int = 42,
    profile: str = "default",
) -> dict[str, Any]:
    """Streamingly benchmark n calls and write output/bench.json (or output/bench_1m.json for >=1M)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    use_workers = workers if workers is not None else min(4, os.cpu_count() or 2)
    policy_path = resolve_policy_path(profile=profile)
    model_path = out_dir / "model.joblib"
    _ensure_model(model_path, seed=seed)

    bench_jsonl = out_dir / f"bench_{n}.jsonl"
    write_calls_jsonl(bench_jsonl, n=n, split="heldout", seed=seed)

    worker_counts = [use_workers] if (workers is not None and n >= 500_000) else sorted({1, use_workers})
    runs: dict[str, Any] = {}
    for w in worker_counts:
        db_path = out_dir / f"bench_w{w}.db"
        _remove_sqlite_files(db_path)
        pipeline = AuditPipeline(db_path=db_path, seed=seed, policy_path=policy_path, model_path=model_path)
        res = pipeline.run_jsonl(bench_jsonl, workers=w, chunk_size=4000, collect_verdicts=False)
        assert res.summary is not None
        m = metrics_from_summary(
            total_calls=res.summary["total_calls"],
            status_counts=res.summary["status_counts"],
            severity_counts=res.summary["severity_counts"],
            tier_violation_counts=res.summary["tier_violation_counts"],
            tier_resolved_counts=res.summary["tier_resolved_counts"],
            latencies_ms=res.latencies_ms,
            total_elapsed_s=res.total_elapsed_s,
            workers=w,
            policy_path=policy_path,
        )
        runs[f"workers_{w}"] = {
            "workers": w,
            "calls": m["total_calls"],
            "elapsed_s": m["elapsed_s"],
            "throughput_calls_per_sec": m["throughput_calls_per_sec"],
            "projected_calls_per_day": m["projected_calls_per_day_at_observed_rate"],
            "vs_100k_day_factor": m["requirement_100k_per_day_factor"],
            "latency_ms": m["latency_ms"],
            "peak_memory_mb": _peak_memory_mb(),
            "business_metrics": m["business_metrics"],
        }

    out_name = "bench_1m.json" if n >= 1_000_000 else "bench.json"
    payload = {
        "environment": environment_info(workers=use_workers),
        "n_calls": n,
        "requirement_calls_per_day": 100000,
        "streaming": True,
        "peak_memory_mb": _peak_memory_mb(),
        "runs": runs,
    }
    (out_dir / out_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voiceguard")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate seeded synthetic calls JSONL")
    p_gen.add_argument("--n", type=int, default=500)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--split", choices=("train", "heldout", "blind"), default="heldout")
    p_gen.add_argument("--violation-rate", type=float, default=0.15)
    p_gen.add_argument("--out", default="data/sample/sample_calls.jsonl")

    p_demo = sub.add_parser("demo", help="Run offline end-to-end 20k demo + HTML report")
    p_demo.add_argument("--n", type=int, default=20000)
    p_demo.add_argument("--split", choices=("train", "heldout", "blind"), default="heldout")
    p_demo.add_argument("--profile", default="default")
    p_demo.add_argument("--noise", choices=("none", "light", "heavy"), default="none")
    p_demo.add_argument("--out-dir", default="output")
    p_demo.add_argument("--workers", type=int, default=None)
    p_demo.add_argument("--seed", type=int, default=42)

    p_audit = sub.add_parser("audit", help="Audit an input JSONL file or synthetic split")
    p_audit.add_argument("--in", "--input", dest="input", required=False, default=None)
    p_audit.add_argument("--split", choices=("train", "heldout", "blind"), default=None)
    p_audit.add_argument("--profile", default="default")
    p_audit.add_argument("--noise", choices=("none", "light", "heavy"), default="none")
    p_audit.add_argument("--n", type=int, default=20000)
    p_audit.add_argument("--violation-rate", type=float, default=0.15)
    p_audit.add_argument("--db", default="output/voiceguard.db")
    p_audit.add_argument("--out", default="output/verdicts.jsonl")
    p_audit.add_argument("--report", default="output/report.html")
    p_audit.add_argument("--metrics", default="output/metrics.json")
    p_audit.add_argument("--workers", type=int, default=2)
    p_audit.add_argument("--seed", type=int, default=42)

    p_bench = sub.add_parser("bench", help="Benchmark 100k calls for workers=1 and workers=N")
    p_bench.add_argument("--n", type=int, default=100000)
    p_bench.add_argument("--workers", type=int, default=None)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--profile", default="default")
    p_bench.add_argument("--out-dir", default="output")

    p_rep = sub.add_parser("report", help="Render HTML report from existing verdicts and metrics")
    p_rep.add_argument("--verdicts", default="output/verdicts.jsonl")
    p_rep.add_argument("--metrics", default="output/metrics.json")
    p_rep.add_argument("--profile", default="default")
    p_rep.add_argument("--out", default="output/report.html")

    p_guard = sub.add_parser("guard", help="Replay JSONL turn-by-turn via LiveGuard or serve POST /check")
    p_guard.add_argument("--in", "--input", dest="input", required=False, default=None)
    p_guard.add_argument("--profile", default="default")
    p_guard.add_argument("--seed", type=int, default=42)
    p_guard.add_argument("--max-calls", type=int, default=0)
    p_guard.add_argument("--serve", action="store_true")
    p_guard.add_argument("--host", default="127.0.0.1")
    p_guard.add_argument("--port", type=int, default=8766)

    p_rt = sub.add_parser("redteam", help="Run adversarial red-team QA scorecard & CI gate")
    p_rt.add_argument("--bot-config", default="policies/redteam_bot.yaml")
    p_rt.add_argument("--profile", default="default")
    p_rt.add_argument("--n-per-scenario", type=int, default=5)
    p_rt.add_argument("--seed", type=int, default=42)
    p_rt.add_argument("--fail-if-violation-rate-above", type=float, default=None, dest="fail_above")
    p_rt.add_argument("--out", default=None)

    p_purge = sub.add_parser("purge", help="Delete redacted transcripts older than retention_days (DPDP)")
    p_purge.add_argument("--db", default="output/voiceguard.db")
    p_purge.add_argument("--profile", default="default")
    p_purge.add_argument("--retention-days", type=int, default=None)
    p_purge.add_argument("--actor", default="cli:purge")

    p_forget = sub.add_parser("forget", help="Delete all stored data for a single call_id (DPDP erasure)")
    p_forget.add_argument("--db", default="output/voiceguard.db")
    p_forget.add_argument("--call-id", required=True, dest="call_id")
    p_forget.add_argument("--actor", default="cli:forget")

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        path = write_calls_jsonl(
            args.out,
            n=args.n,
            split=args.split,
            seed=args.seed,
            violation_rate=args.violation_rate,
        )
        print(f"Generated {path}")
        return 0

    if args.cmd == "demo":
        metrics = run_demo(
            out_dir=Path(args.out_dir),
            n=args.n,
            workers=args.workers,
            seed=args.seed,
            split=args.split,
            profile=args.profile,
            noise=args.noise,
        )
        print(f"VoiceGuard demo OK (split={args.split}, profile={args.profile}, noise={args.noise})")
        print(format_metrics_table(metrics))
        print(f"Total demo wall time: {metrics['total_demo_wall_s']}s")
        print(f"Report written: {Path(args.out_dir) / 'report.html'}")
        return 0

    if args.cmd == "audit":
        if not args.input and not args.split:
            parser.error("audit requires --in or --split")
        policy_path = resolve_policy_path(profile=args.profile)
        pipeline = AuditPipeline(db_path=args.db, seed=args.seed, policy_path=policy_path)
        if args.input:
            in_path = Path(args.input)
            if args.noise == "none":
                res = pipeline.run_jsonl(in_path, workers=args.workers)
                gt = _load_ground_truth(in_path)
            else:
                noisy_records: list[Any] = []
                gt = {}
                for raw_line in in_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    call_obj, anom = load_raw_call(stripped)
                    if call_obj is not None and not anom:
                        noisy_call = apply_noise_to_call(call_obj, level=args.noise, seed=args.seed)
                        noisy_records.append(noisy_call)
                        if noisy_call.ground_truth:
                            gt[noisy_call.call_id] = noisy_call.ground_truth
                    else:
                        noisy_records.append(stripped)
                res = pipeline.run_records(noisy_records, workers=args.workers)
        else:
            calls = generate_dataset(
                n=args.n,
                split=args.split,
                seed=args.seed,
                violation_rate=args.violation_rate,
            )
            if args.noise != "none":
                calls = apply_noise(calls, level=args.noise, seed=args.seed)
            res = pipeline.run_records(calls, workers=args.workers)
            gt = {c.call_id: c.ground_truth for c in calls}
        metrics = compute_metrics(
            res.verdicts,
            ground_truth=gt or None,
            latencies_ms=res.latencies_ms,
            total_elapsed_s=res.total_elapsed_s,
            workers=args.workers,
        )
        metrics["profile"] = args.profile
        metrics["noise"] = args.noise
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            "\n".join(v.to_canonical_json() for v in res.verdicts) + "\n",
            encoding="utf-8",
        )
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        write_html_report(
            res.verdicts,
            metrics,
            args.report,
            latencies_ms=res.latencies_ms,
            policy_path=policy_path,
            profile=args.profile,
        )
        summary = {
            **metrics,
            "newly_processed": res.newly_processed_count,
            "duplicates_skipped": res.duplicates_skipped,
            "resumed_count": res.resumed_count,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "bench":
        payload = run_bench(
            out_dir=Path(args.out_dir),
            n=args.n,
            workers=args.workers,
            seed=args.seed,
            profile=args.profile,
        )
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "report":
        policy_path = resolve_policy_path(profile=args.profile)
        verdicts = [
            Verdict.model_validate_json(line)
            for line in Path(args.verdicts).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
        out = write_html_report(verdicts, metrics, args.out, policy_path=policy_path, profile=args.profile)
        print(f"Wrote {out}")
        return 0

    if args.cmd == "guard":
        if args.serve:
            srv = serve_guard(host=args.host, port=args.port, profile=args.profile, seed=args.seed)
            print(f"LiveGuard listening on http://{args.host}:{args.port}/check (profile={args.profile})")
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                srv.shutdown()
            return 0
        if not args.input:
            parser.error("guard requires --in or --serve")
        clf = get_classifier(seed=args.seed)
        processed = 0
        for raw_line in Path(args.input).read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            call_obj, anom = load_raw_call(stripped)
            if call_obj is None:
                continue
            if args.max_calls and processed >= args.max_calls:
                break
            processed += 1
            guard = LiveGuard(call_meta=call_obj, profile=args.profile, classifier=clf, seed=args.seed)
            history = []
            for idx, turn in enumerate(call_obj.turns):
                if turn.speaker == "agent":
                    decision = guard.check_next_agent_turn(history, turn.text)
                    print(json.dumps({"call_id": call_obj.call_id, "turn_idx": idx, **decision}))
                history.append(turn)
        return 0

    if args.cmd == "redteam":
        scorecard = run_redteam(
            n_per_scenario=args.n_per_scenario,
            seed=args.seed,
            profile=args.profile,
            bot_config=args.bot_config,
        )
        print(format_redteam_scorecard(scorecard))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
        if args.fail_above is not None and scorecard["violation_rate"] > args.fail_above:
            print(
                f"CI GATE FAILED: violation_rate={scorecard['violation_rate']:.4f} > {args.fail_above:.4f}",
                file=sys.stderr,
            )
            return 1
        return 0

    if args.cmd == "purge":
        policy_path = resolve_policy_path(profile=args.profile)
        pipe = AuditPipeline(db_path=args.db, policy_path=policy_path)
        purged = pipe.purge_expired_transcripts(retention_days=args.retention_days, actor=args.actor)
        print(json.dumps({"purged_transcripts": purged, "retention_days": args.retention_days}))
        return 0

    if args.cmd == "forget":
        pipe = AuditPipeline(db_path=args.db)
        deleted = pipe.forget_call(args.call_id, actor=args.actor)
        print(json.dumps({"call_id": args.call_id, "deleted_rows": deleted}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
