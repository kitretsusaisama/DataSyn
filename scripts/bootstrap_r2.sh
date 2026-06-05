#!/usr/bin/env bash
# Bootstrap Cloudflare R2 as the storage backend. Phase 3.

set -euo pipefail

echo "[bootstrap_r2] This is a Phase 3 script. Phase 0+ uses the fake backend."

ACCOUNT_ID="${DATASYN_R2_ACCOUNT_ID:-}"
ACCESS_KEY="${DATASYN_R2_ACCESS_KEY:-}"
SECRET_KEY="${DATASYN_R2_SECRET_KEY:-}"
BUCKET="${DATASYN_R2_BUCKET:-dataSyn-r2}"

if [[ -z "${ACCOUNT_ID}" || -z "${ACCESS_KEY}" || -z "${SECRET_KEY}" ]]; then
  echo "Set DATASYN_R2_ACCOUNT_ID, DATASYN_R2_ACCESS_KEY, DATASYN_R2_SECRET_KEY"
  exit 1
fi

mkdir -p .dataSyn
cat > .dataSyn/r2.env <<EOF
DATASYN_STORAGE=r2
DATASYN_R2_ACCOUNT_ID=${ACCOUNT_ID}
DATASYN_R2_ACCESS_KEY=${ACCESS_KEY}
DATASYN_R2_SECRET_KEY=${SECRET_KEY}
DATASYN_R2_BUCKET=${BUCKET}
EOF

echo "Wrote R2 config to .dataSyn/r2.env. Create the bucket in the Cloudflare dashboard."
