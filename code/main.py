"""Entry point to generate output.csv for the marketing-allocation agent."""
import argparse
import os
import sys

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CODE_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import agent  # noqa: E402
import tools  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Run the campaign-allocation agent.")
    p.add_argument("--input", default=os.path.join(tools.DATASET_DIR, "marketing_requests.csv"))
    p.add_argument("--output", default=os.path.join(REPO_ROOT, "output.csv"))
    p.add_argument("--run-name", default="scored")
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--rpm", type=float, default=12.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    agent.run_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        run_name=args.run_name,
        batch_size=args.batch_size,
        rpm=args.rpm,
        limit=args.limit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
