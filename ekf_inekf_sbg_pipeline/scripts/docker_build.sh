#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
docker build -t ekf-inekf-sbg-pipeline -f "$root/docker/Dockerfile" "$root"
