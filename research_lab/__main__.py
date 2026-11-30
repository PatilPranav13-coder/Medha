"""Run a JSON experiment from a file or stdin."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from research_lab import MAX_SPEC_BYTES, ExperimentError, decode_spec, run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", help="JSON file or - to read stdin")
    args = parser.parse_args(argv)
    try:
        if args.spec == "-":
            raw = sys.stdin.buffer.read(MAX_SPEC_BYTES + 1)
        else:
            with Path(args.spec).open("rb") as stream:
                raw = stream.read(MAX_SPEC_BYTES + 1)
        result = run_experiment(decode_spec(raw))
    except OSError:
        print("Could not read the experiment file.", file=sys.stderr)
        return 2
    except ExperimentError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
