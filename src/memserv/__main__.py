"""CLI entry point. ``memserv`` with no command serves over stdio."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import load_settings
from .repo import Repository
from .server import build_server


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memserv", description="Agentic memory MCP server backed by SQLite"
    )
    parser.add_argument("--db", type=Path, help="override MEMSERV_DB")
    parser.add_argument(
        "--project-root", type=Path, help="override MEMSERV_PROJECT_ROOT"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("serve", help="serve MCP over stdio (default)")
    sub.add_parser("stats", help="print a JSON capability/count summary")
    sub.add_parser("doctor", help="run read-only health checks")
    sub.add_parser("reindex", help="drop and rebuild the vector index")
    return parser


def _doctor(settings) -> int:
    from .doctor import run_doctor

    result = run_doctor(settings)
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0 if result.ok else 1


def _reindex(settings) -> int:
    from . import db
    from .embed import EmbeddingService

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        try:
            service = EmbeddingService.from_settings(settings)
            result = service.reindex(conn)
        except RuntimeError as exc:
            print(f"memserv reindex: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0 if result.failed == 0 else 1
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = load_settings()
    except (ValueError, TypeError) as exc:
        print(f"memserv: invalid configuration: {exc}", file=sys.stderr)
        return 1
    if args.db is not None or args.project_root is not None:
        settings = replace(
            settings,
            db_path=args.db or settings.db_path,
            project_root=(
                args.project_root.expanduser().resolve()
                if args.project_root is not None
                else settings.project_root
            ),
        )

    if args.command == "reindex":
        return _reindex(settings)
    if args.command == "doctor":
        return _doctor(settings)

    try:
        repo = Repository.from_settings(settings)
        repo.init(start_embeddings=args.command != "stats")
    except RuntimeError as exc:
        print(f"memserv: {exc}", file=sys.stderr)
        return 1

    if args.command == "stats":
        try:
            print(json.dumps(repo.stats().model_dump(mode="json"), indent=2))
        finally:
            repo.close()
        return 0

    server = build_server(repo)
    try:
        server.run()
    except KeyboardInterrupt:  # pragma: no cover
        return 130
    finally:
        repo.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
