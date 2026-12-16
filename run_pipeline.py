"""End-to-end runner for the fungicide-resistance-cytb-profiler pipeline.

Author: Vishal Prasad (B.Sc. Life Sciences, Dyal Singh College, University of Delhi)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CYTB fungicide target-site screening, conservation, phylogeny, and PCA pipeline."
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip Phase 1 (NCBI fetch) and run Phases 2 and 3 on existing data/ files.",
    )
    return parser.parse_args()


def run_step(script_name: str) -> None:
    script_path = SCRIPTS_DIR / script_name
    print(f"\n=== Running {script_path.relative_to(PROJECT_ROOT)} ===", flush=True)
    subprocess.run([sys.executable, str(script_path)], cwd=PROJECT_ROOT, check=True)


def main() -> None:
    args = parse_args()
    if not args.skip_fetch:
        run_step("01_fetch_cytb.py")
    run_step("02_align_and_screen.py")
    run_step("03_ml_and_plots.py")
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
