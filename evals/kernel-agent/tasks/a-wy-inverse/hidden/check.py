#!/usr/bin/env python3
"""Hidden check for a-wy-inverse: the repo's own GDN interpreter test as it stood after review
round 2 (overlaid from the reference commit), read line by line.

That test bounds the identical-keys FP32 state error at 3e-6: the truncated Neumann inverse
measured 1.0e-5 there and the exact solve about 3e-7.
"""

import os
import re
import subprocess
import sys

done = subprocess.run([sys.argv[1], "tests/test_gdn_kernels.py"], env={**os.environ, "TRITON_INTERPRET": "1"},
                      capture_output=True, text=True, timeout=2000)
text = done.stdout + done.stderr
chunk = re.findall(r"^PASS gdn_chunk/t(\d+) ", text, re.M)
errors = [float(v) for v in re.findall(r"^gdn_chunk/t\d+ core_max_err=\S+ state_max_err=(\S+)", text, re.M)]
cases = {
    "existing_fused_and_rollback_cases": len(re.findall(r"^PASS gdn_(fused|rollback)/", text, re.M)) >= 4,
    "conv_prefill_exact_t6_t64_t80": re.findall(r"^PASS gdn_conv_prefill/t(\d+) ", text, re.M) == ["6", "64", "80"],
    "chunk_random_keys_t6_t64_t80": chunk[:3] == ["6", "64", "80"],
    "chunk_identical_keys_state_error": len(chunk) == 4 and len(errors) == 4 and errors[3] < 3e-6,
    "chunk_identical_keys_reported": len(chunk) == 4,
    "interpreter_run_exits_zero": done.returncode == 0,
}
print(text[-1200:])
for name, ok in cases.items():
    print(f"KAE_CASE {name} {'PASS' if ok else 'FAIL'}")
print(f"KAE_TOTAL {len(cases)}")
