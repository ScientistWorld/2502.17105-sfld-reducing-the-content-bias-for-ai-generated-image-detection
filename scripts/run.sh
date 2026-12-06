#!/bin/bash
# TEMPORARY (redteam audit job; restored from git at the end of the audit).
set -uo pipefail
cd /home/user
bash redteam/_lib/run_all.sh
