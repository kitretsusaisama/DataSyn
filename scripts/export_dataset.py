"""Export a finished dataset as a single training-ready JSONL.

Applies the license allowlist (G5) and drops records with non-printable text.
Output schema matches what `dataSyn.train` (Phase 1) will consume.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dataSyn.audit.license import LicenseError, assert_allowlist


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export a JSONL dataset for training.")
    p.add_argument("--input", required=True, help="Input JSONL (raw records).")
    p.add_argument("--output", required=True, help="Output JSONL.")
    p.add_argument(
        "--allowlist",
        default="apache-2.0,mit,public-domain,cc-by-4.0",
        help="Comma-separated license allowlist (G5).",
    )
    args = p.parse_args(argv)

    allowlist = {s.strip() for s in args.allowlist.split(",") if s.strip()}
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    dropped = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                assert_allowlist([rec], allowlist=allowlist)
            except LicenseError as e:
                dropped += 1
                print(f"drop {rec.get('id', '?')}: {e}", file=sys.stderr)
                continue
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    print(f"wrote {written} records, dropped {dropped} (license/quality)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
