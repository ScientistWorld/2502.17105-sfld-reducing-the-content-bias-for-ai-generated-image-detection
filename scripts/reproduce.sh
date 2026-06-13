#!/bin/bash
# End-to-end reproduction entry point. Assumes scripts/download.sh has already
# populated data/downloads on an internet-enabled node.

set -euo pipefail

cd /home/user

bash scripts/run.sh
