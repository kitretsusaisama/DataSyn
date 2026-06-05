#!/usr/bin/env bash
# Bootstrap Google Drive as the storage backend. Phase 1+.
# Phase 0+ uses storage=fake and does not need this.

set -euo pipefail

echo "[bootstrap_drive] This is a Phase 1+ script. Phase 0+ uses the fake backend."

if ! command -v gcloud >/dev/null 2>&1; then
  echo "gcloud CLI not found. Install: https://cloud.google.com/sdk/docs/install"
  exit 1
fi

PROJECT="${DATASYN_GCP_PROJECT:-dataSyn-dev}"
BUCKET="${DATASYN_DRIVE_BUCKET:-dataSyn-artifacts}"

echo "Authenticating..."
gcloud auth application-default login

echo "Creating GCS bucket for staging: gs://${BUCKET}"
gsutil mb -p "${PROJECT}" -l us-central1 "gs://${BUCKET}" || true

echo "Wrote Drive config to .dataSyn/drive.env"
cat > .dataSyn/drive.env <<EOF
DATASYN_STORAGE=drive
DATASYN_GCP_PROJECT=${PROJECT}
DATASYN_DRIVE_BUCKET=${BUCKET}
EOF

echo "Done. Phase 1 worker can now use storage=drive."
