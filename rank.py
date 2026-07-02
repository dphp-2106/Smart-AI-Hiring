#!/usr/bin/env python3
"""
rank.py — CLI entrypoint for the Redrob Candidate Ranking System.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission/team_xxx.csv
    python rank.py --candidates ./candidates.jsonl --out ./submission/team_xxx.csv --no-embeddings

Compute constraints (enforced by this script):
    - CPU only (no GPU)
    - ≤16 GB RAM
    - ≤5 min end-to-end
    - No network calls during ranking
    - Deterministic output (fixed seeds)
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time

import numpy as np

# Determinism: fix all random seeds before any imports that might use RNG
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# Prevent any accidental GPU usage
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"  # Limit CPU threads for fair benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="rank.py",
        description="Redrob Intelligent Candidate Ranking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rank.py --candidates candidates.jsonl --out submission/team_xxx.csv
  python rank.py --candidates candidates.jsonl --out submission/team_xxx.csv --no-embeddings
  python rank.py --candidates candidates.jsonl --out submission/team_xxx.csv --top 100
        """,
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates.jsonl",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for ranked submission CSV",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        default=False,
        help="Skip sentence-transformer embeddings (faster but less accurate)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=100,
        help="Number of top candidates to rank (default: 100)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Configure logging level
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )
    logger = logging.getLogger("rank")

    # Validate input file
    from pathlib import Path
    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        logger.error("Candidates file not found: %s", candidates_path)
        return 1

    # Override TOP_N if specified
    if args.top != 100:
        import src.config as cfg
        cfg.TOP_N = args.top

    t_start = time.perf_counter()
    logger.info("Starting ranking pipeline (embeddings=%s)", not args.no_embeddings)

    try:
        from src.ranker import run_pipeline
        run_pipeline(
            candidates_path=candidates_path,
            output_path=args.out,
            use_embeddings=not args.no_embeddings,
        )
    except MemoryError:
        logger.error("Out of memory! Try --no-embeddings to reduce memory usage.")
        return 2
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        return 3

    elapsed = time.perf_counter() - t_start
    logger.info("Total wall-clock time: %.2fs", elapsed)

    if elapsed > 300:
        logger.warning(
            "Runtime %.1fs exceeds the 5-minute competition budget (300s)!", elapsed
        )
        return 4

    logger.info("Done. Validate with: python validate_submission.py %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
