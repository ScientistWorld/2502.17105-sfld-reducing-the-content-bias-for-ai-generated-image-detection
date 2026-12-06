#!/bin/bash
# TEMPORARY (hardening job): reference end to end + variants + shortcut probes.
# The reference-only version is restored from tmp/run_reference.sh afterwards.
set -uo pipefail
cd /home/user
bash redteam/hardening/run_job.sh
