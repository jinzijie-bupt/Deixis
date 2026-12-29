"""Check the paper against a local dataset or Hugging Face snapshot."""

import argparse
from pathlib import Path
import sys
import locations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--download", action="store_true")
    parser.add_argument("--csv", type=Path, help="Write all paper comparisons")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable pairing and coverage assertions")
    if args.download:
        from huggingface_hub import snapshot_download

        args.data_dir = Path(snapshot_download("jinzijie-bupt/Deixis", repo_type="dataset", token=False))
    locations.ROOT = args.data_dir.resolve()
    locations.options = args
    if not (locations.ROOT / "data/episodes").is_dir():
        parser.error("Expected data/episodes in the dataset root")
    import reproduce_tables

    return reproduce_tables.main()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
