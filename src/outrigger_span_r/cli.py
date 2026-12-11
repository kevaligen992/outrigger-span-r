"""Command-line interface for demo, benchmark, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Sequence

from .http_api import create_http_server
from .pipeline import OutriggerRankingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="outrigger_span_r",
        description="Aerial ladder fire truck hydraulic outrigger span ranking CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run end-to-end ranking and five-mode parity demo")
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite database path")

    bench_cmd = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    bench_cmd.add_argument("--sites", type=int, default=600, help="Number of synthetic terrain sites")
    bench_cmd.add_argument("--batch-size", type=int, default=32, help="Micro-batch size per step")
    bench_cmd.add_argument("--rule-version", default="fire-span-v2", help="Safety rule version")
    bench_cmd.add_argument("--seed", type=int, default=1422, help="Deterministic RNG seed")

    replay_cmd = sub.add_parser(
        "fault-replay",
        help="Replay subsurface cavity, sentinel dropout, narrow-alley, and shard retraction cases",
    )
    replay_cmd.add_argument("--db", default=":memory:", help="SQLite database path")

    serve_cmd = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8080, help="Listen TCP port")
    serve_cmd.add_argument(
        "--db",
        default=os.environ.get("OUTRIGGER_DB_PATH", ":memory:"),
        help="SQLite WAL journal database path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipeline = OutriggerRankingPipeline(db_path=args.db)
        try:
            output = pipeline.run_demo()
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0
        finally:
            pipeline.close()

    if args.command == "bench":
        pipeline = OutriggerRankingPipeline(db_path=":memory:")
        try:
            report = pipeline.audit.run_throughput_benchmark(
                site_count=args.sites,
                batch_size=args.batch_size,
                rule_version=args.rule_version,
                seed=args.seed,
            )
            payload = asdict(report)
            payload["throughput"] = report.throughput_sites_per_sec
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        finally:
            pipeline.close()

    if args.command == "fault-replay":
        pipeline = OutriggerRankingPipeline(db_path=args.db)
        try:
            output = pipeline.run_fault_replay()
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0
        finally:
            pipeline.close()

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            server.pipeline.close()

    return 1


def main() -> None:
    sys.exit(run_cli())
