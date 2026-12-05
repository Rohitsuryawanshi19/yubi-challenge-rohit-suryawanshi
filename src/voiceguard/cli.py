"""CLI entrypoint for VoiceGuard generate, audit, demo, bench, and report."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from voiceguard.classifier import SemanticViolationClassifier
from voiceguard.generator import Split, generate_dataset, write_calls_jsonl
from voiceguard.metrics import compute_metrics, environment_info, format_metrics_table
from voiceguard.models import Verdict
from voiceguard.pipeline import AuditPipeline
from voiceguard.report import write_html_report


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
) -> dict[str, Any]:
    """Train/load model, generate synthetic calls for split, audit, print metrics, write report.html."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    use_workers = workers if workers is not None else min(4, os.cpu_count() or 2)

    model_path = out_dir / "model.joblib"
    clf = _ensure_model(model_path, seed=seed)

    calls = generate_dataset(n=n, split=split, seed=seed)

    db_path = out_dir / "voiceguard.db"
    _remove_sqlite_files(db_path)

    pipeline = AuditPipeline(db_path=db_path, seed=seed, model_path=model_path)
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
    )
    metrics["split"] = split
    metrics["total_demo_wall_s"] = round(time.monotonic() - t0, 3)

    (out_dir / "verdicts.jsonl").write_text(
        "\n".join(v.to_canonical_json() for v in result.verdicts) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_html_report(result.verdicts, metrics, out_dir / "report.html", latencies_ms=result.latencies_ms)
    return metrics


def run_bench(
    out_dir: Path,
    n: int = 100000,
    workers: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark 100,000 calls with workers=1 and workers=N and write output/bench.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    use_workers = workers if workers is not None else min(4, os.cpu_count() or 2)
    model_path = out_dir / "model.joblib"
    _ensure_model(model_path, seed=seed)

    bench_jsonl = out_dir / f"bench_{n}.jsonl"
    write_calls_jsonl(bench_jsonl, n=n, split="heldout", seed=seed)

    runs: dict[str, Any] = {}
    for w in sorted({1, use_workers}):
        db_path = out_dir / f"bench_w{w}.db"
        _remove_sqlite_files(db_path)
        pipeline = AuditPipeline(db_path=db_path, seed=seed, model_path=model_path)
        res = pipeline.run_jsonl(bench_jsonl, workers=w, chunk_size=2000)
        m = compute_metrics(
            res.verdicts,
            ground_truth=None,
            latencies_ms=res.latencies_ms,
            total_elapsed_s=res.total_elapsed_s,
            workers=w,
        )
        runs[f"workers_{w}"] = {
            "workers": w,
            "calls": len(res.verdicts),
            "elapsed_s": m["elapsed_s"],
            "throughput_calls_per_sec": m["throughput_calls_per_sec"],
            "projected_calls_per_day": m["projected_calls_per_day_at_observed_rate"],
            "vs_100k_day_factor": m["requirement_100k_per_day_factor"],
            "latency_ms": m["latency_ms"],
        }

    payload = {
        "environment": environment_info(workers=use_workers),
        "n_calls": n,
        "requirement_calls_per_day": 100000,
        "runs": runs,
    }
    (out_dir / "bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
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
    p_demo.add_argument("--out-dir", default="output")
    p_demo.add_argument("--workers", type=int, default=None)
    p_demo.add_argument("--seed", type=int, default=42)

    p_audit = sub.add_parser("audit", help="Audit an input JSONL file or synthetic split")
    p_audit.add_argument("--in", "--input", dest="input", required=False, default=None)
    p_audit.add_argument("--split", choices=("train", "heldout", "blind"), default=None)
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
    p_bench.add_argument("--out-dir", default="output")

    p_rep = sub.add_parser("report", help="Render HTML report from existing verdicts and metrics")
    p_rep.add_argument("--verdicts", default="output/verdicts.jsonl")
    p_rep.add_argument("--metrics", default="output/metrics.json")
    p_rep.add_argument("--out", default="output/report.html")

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
        )
        print(f"VoiceGuard demo OK (split={args.split})")
        print(format_metrics_table(metrics))
        print(f"Total demo wall time: {metrics['total_demo_wall_s']}s")
        print(f"Report written: {Path(args.out_dir) / 'report.html'}")
        return 0

    if args.cmd == "audit":
        if not args.input and not args.split:
            parser.error("audit requires --in or --split")
        pipeline = AuditPipeline(db_path=args.db, seed=args.seed)
        if args.input:
            in_path = Path(args.input)
            res = pipeline.run_jsonl(in_path, workers=args.workers)
            gt = _load_ground_truth(in_path)
        else:
            calls = generate_dataset(
                n=args.n,
                split=args.split,
                seed=args.seed,
                violation_rate=args.violation_rate,
            )
            res = pipeline.run_records(calls, workers=args.workers)
            gt = {c.call_id: c.ground_truth for c in calls}
        metrics = compute_metrics(
            res.verdicts,
            ground_truth=gt or None,
            latencies_ms=res.latencies_ms,
            total_elapsed_s=res.total_elapsed_s,
            workers=args.workers,
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            "\n".join(v.to_canonical_json() for v in res.verdicts) + "\n",
            encoding="utf-8",
        )
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        write_html_report(res.verdicts, metrics, args.report, latencies_ms=res.latencies_ms)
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
        )
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "report":
        verdicts = [
            Verdict.model_validate_json(line)
            for line in Path(args.verdicts).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
        out = write_html_report(verdicts, metrics, args.out)
        print(f"Wrote {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
