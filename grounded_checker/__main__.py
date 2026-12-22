import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .core import check


def main():
    parser = argparse.ArgumentParser(description="Check answer claims against a policy.")
    parser.add_argument("--reference", type=Path, required=True, help="UTF-8 policy file")
    parser.add_argument("--answer", type=Path, required=True, help="UTF-8 answer file")
    parser.add_argument("--top-k", type=int, default=1)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        reference = args.reference.read_text(encoding="utf-8")
        answer = args.answer.read_text(encoding="utf-8")
        from .models import LocalModels
        results = check(reference, answer, LocalModels(), args.top_k)
    except (OSError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps([asdict(result) for result in results], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
