#!/usr/bin/env python3
"""Hidden check for a-gdn-restore-conv: the kernel against a NumPy model of the strided commit copies."""

import os
import sys

sys.path.insert(0, os.environ["KAE_LIB"])
from triton_cases import candidate_specs, launch, run_cases, same_bits  # noqa: E402

import numpy as np  # noqa: E402

CAPACITY = 16
NAMES = ["snapshot_ptr", "conv_state_ptr", "slots", "accepted"]


def restore_case(requests, seed, slots=None, accepted=None, payload=None, unused=0xF):
    def case():
        spec = candidate_specs()["gdn_restore_conv"]
        constants = spec.constants
        channels, stride, tokens = constants["CONV_DIM"], constants["CONV_STATE_STRIDE"], constants["SNAPSHOT_TOKENS"]
        assert (channels, stride, tokens) == (10240, 7, 5), "shipped constants changed"
        rng = np.random.default_rng(seed)
        # Raw 16-bit patterns: NaN payloads, infinities and negative zero must survive untouched.
        before = rng.integers(0, 1 << 16, size=(CAPACITY + 1) * channels * stride, dtype=np.uint16)
        snapshots = rng.integers(0, 1 << 16, size=CAPACITY * tokens * channels * 3, dtype=np.uint16)
        if payload is not None:
            snapshots[:] = np.resize(np.array(payload, dtype=np.uint16), snapshots.size)
        chosen = np.array(slots if slots is not None else rng.permutation(CAPACITY)[:requests])
        rows = np.array(accepted if accepted is not None else rng.integers(0, tokens, size=requests))
        fill = sum(unused << (4 * index) for index in range(requests, 16))
        packed_slots = sum(int(s) << (4 * i) for i, s in enumerate(chosen)) | fill
        packed_rows = sum(int(r) << (4 * i) for i, r in enumerate(rows)) | fill
        expected = before.copy()
        touched = np.zeros(before.shape, dtype=bool)
        for slot, row in zip(chosen, rows):
            source = (slot * tokens + row) * channels * 3
            target = (slot + 1) * channels * stride
            expected[target:target + channels * stride].reshape(channels, stride)[:, :3] = (
                snapshots[source:source + channels * 3].reshape(channels, 3))
            touched[target:target + channels * stride].reshape(channels, stride)[:, :3] = True
        conv = before.copy()
        snapshots_before = snapshots.copy()
        grid = (requests, -(-channels // constants["BLOCK_C"]), 1)
        launch(spec, grid, snapshot_ptr=snapshots, conv_state_ptr=conv, slots=packed_slots, accepted=packed_rows)
        assert same_bits(snapshots, snapshots_before), "the kernel wrote to its snapshot input"
        assert np.array_equal(conv[~touched], before[~touched]), "wrote outside the three history columns"
        wrong = int((conv[touched] != expected[touched]).sum())
        assert wrong == 0, f"{wrong} of {int(touched.sum())} restored cells differ from the strided copies"
    return case


CASES = {
    "abi_matches_the_brief": lambda: (lambda spec: (_ for _ in ()).throw(AssertionError(list(spec.types)))
                                      if list(spec.types) != NAMES else None)(candidate_specs()["gdn_restore_conv"]),
    "one_request_slot_0": restore_case(1, 501, slots=[0], accepted=[0]),
    "one_request_slot_15_row_4": restore_case(1, 502, slots=[15], accepted=[4]),
    "three_requests_random": restore_case(3, 503),
    "seven_requests_random": restore_case(7, 504),
    "eleven_requests_random": restore_case(11, 505),
    "sixteen_requests_random": restore_case(16, 506),
    "sixteen_reversed_slots": restore_case(16, 507, slots=list(range(15, -1, -1)), accepted=[4, 3, 2, 1, 0] * 3 + [4]),
    "unused_nibbles_zero": restore_case(5, 508, unused=0x0),
    "nan_inf_payloads": restore_case(4, 509, payload=[0x7FC1, 0xFFFF, 0x7F80, 0xFF80, 0x8000, 0x7F81, 0x0001]),
    "same_row_every_request": restore_case(9, 510, accepted=[2] * 9),
}

if __name__ == "__main__":
    run_cases(CASES)
