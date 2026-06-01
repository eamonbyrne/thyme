"""Batch entry point for thyme."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[3]
SRC_DIR = HERE.parent.parent / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from thyme.batch import generate_manifest, run_manifest, summarize_manifest


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch tools for the thyme pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate-manifest", help="Create target×proteome run manifest")
    gen_parser.add_argument("--base-config", required=True, type=_path)
    gen_parser.add_argument("--targets", required=True, type=_path)
    gen_parser.add_argument("--proteomes", required=True, type=_path)
    gen_parser.add_argument("--batch-root", required=True, type=_path)
    gen_parser.add_argument("--manifest-path", required=False, type=_path, default=None)

    run_parser = subparsers.add_parser("run", help="Execute manifest rows")
    run_parser.add_argument("--manifest", required=True, type=_path)
    run_parser.add_argument("--max-workers", required=False, type=int, default=1)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--retry-failed", action="store_true")
    run_parser.add_argument("--run-script", required=False, type=_path, default=None)
    run_parser.add_argument("--wandb-project", required=False, type=str, default=None)
    run_parser.add_argument("--wandb-entity", required=False, type=str, default=None)
    run_parser.add_argument("--wandb-group", required=False, type=str, default=None)
    run_parser.add_argument("--wandb-mode", required=False, type=str, default="online")

    sum_parser = subparsers.add_parser("summarize", help="Merge per-run metrics into one table")
    sum_parser.add_argument("--manifest", required=True, type=_path)
    sum_parser.add_argument("--summary-path", required=False, type=_path, default=None)
    sum_parser.add_argument("--status-summary-path", required=False, type=_path, default=None)

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-manifest":
        manifest_path, rows = generate_manifest(
            base_config_path=args.base_config,
            targets_path=args.targets,
            proteomes_path=args.proteomes,
            batch_root=args.batch_root,
            manifest_path=args.manifest_path,
        )
        print(
            json.dumps(
                {"manifest_path": str(manifest_path), "runs": len(rows)},
                indent=2,
            )
        )
        return

    if args.command == "run":
        summary = run_manifest(
            manifest_path=args.manifest,
            run_script=args.run_script,
            max_workers=args.max_workers,
            resume=args.resume,
            retry_failed=args.retry_failed,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_group=args.wandb_group,
            wandb_mode=args.wandb_mode,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.command == "summarize":
        summary = summarize_manifest(
            manifest_path=args.manifest,
            summary_path=args.summary_path,
            status_summary_path=args.status_summary_path,
        )
        print(json.dumps(summary, indent=2))
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
