"""Run the full eval suite against a finished dataset and write a card.

Usage:
    python scripts/run_eval.py --input dataset.jsonl --card eval_card.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dataSyn.audit.bias import audit_bias
from dataSyn.audit.license import audit_license
from dataSyn.audit.quality import audit_quality


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run audit layers and emit an eval card.")
    p.add_argument("--input", required=True, help="Path to JSONL dataset.")
    p.add_argument("--card", required=True, help="Where to write the combined eval card.")
    args = p.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"input not found: {in_path}", file=sys.stderr)
        return 2

    records: list[dict[str, object]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    bias = audit_bias(records)
    quality = audit_quality(records)
    license_r = audit_license(records)

    card = {
        "input": str(in_path),
        "record_count": len(records),
        "bias": bias.to_dict(),
        "quality": quality.to_dict(),
        "license": license_r.to_dict(),
    }
    out_path = Path(args.card)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
