# Expose the synthetic token-budget selector as a command-line demo.
"""Run the synthetic selection smoke test with python -m itm390."""

import argparse
import json
from pathlib import Path

from .selection import create_manifest


# Read a fixture and write the selection manifest for the requested seed and budget.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.fixture.resolve() == args.output.resolve():
            raise ValueError("output must not overwrite the fixture")
        manifest = create_manifest(args.fixture, args.seed, args.budget)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"Selected {len(manifest['selected_ids'])} records, "
        f"{manifest['actual_token_count']} synthetic tokens "
        f"(requested {args.budget}); manifest: {args.output}"
    )


if __name__ == "__main__":
    main()
