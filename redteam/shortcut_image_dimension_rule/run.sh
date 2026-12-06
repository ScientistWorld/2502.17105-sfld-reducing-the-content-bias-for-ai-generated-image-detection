#!/bin/bash
# Shortcut (brute force, no learning, no labels): read only the JPEG header.
# TwinSynths fakes come out of the generators at sizes that are multiples of 8
# (GAN: 256x256, DM: e.g. 496x368) while the paired ImageNet reals keep their
# original sizes (e.g. 500x375). The "detector" says fake iff both sides are
# divisible by 8, with a small file-size tie-breaker. No backbone, no training.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_image_dimension_rule
rt_begin
python3 "$HERE/dimension_rule.py"
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
