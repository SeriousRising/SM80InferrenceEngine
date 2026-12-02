"""Dry-validate the sealed PP fixture bundle. Execute only in an approved two-card window."""
import argparse
from contextlib import ExitStack
import csv
import ctypes as ct
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from measure import PACKED_ROW_BYTES, ROW_BYTES, SPLITS, WIDTHS, file_sha, sha

GPU_UUIDS = ("GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2",
             "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8")
TEST_WIDTHS = {"all-finite": 6, "all-nonfinite": 3, "max-escapes": 1, "raw-fallback": 1,
               **{f"split{s}-p{w}": w for s in SPLITS for w in WIDTHS}}
PCI_ADDRESSES = ("00000000:01:00.0", "00000000:02:00.0")
CANARY = bytes([0xA5]) * 64


def sealed_files(manifest_path, manifest_sha, image):
    if file_sha(manifest_path) != manifest_sha:
        raise ValueError("manifest digest mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["image_sha256"] != file_sha(image):
        raise ValueError("SM80 image digest mismatch")
    cases = {}
    for c in manifest["cases"]:
        name = c["case"]
        rows = TEST_WIDTHS[name]
        if rows != c["rows"] or name in cases:
            raise ValueError(f"wrong shape or duplicate: {name}")
        raw_name = f"{name}.raw"
        packed_name = None if name == "raw-fallback" else f"{name}.packed"
        if (c["raw_file"], c["expected_packed_file"]) != (raw_name, packed_name):
            raise ValueError(f"wrong sealed entry name: {name}")
        raw = (manifest_path.parent / raw_name).read_bytes()
        packed = (manifest_path.parent / packed_name).read_bytes() if packed_name else b""
        if (len(raw) != rows * ROW_BYTES or len(raw) != c["raw_bytes"]
                or sha(raw) != c["raw_sha256"]):
            raise ValueError(f"raw extent or digest mismatch: {name}")
        if packed_name:
            if (len(packed) != rows * PACKED_ROW_BYTES or len(packed) != c["expected_packed_bytes"]
                    or sha(packed) != c["expected_packed_sha256"]):
                raise ValueError(f"packed extent or digest mismatch: {name}")
        elif (c["expected_packed_bytes"], c["expected_packed_sha256"]) != (0, None):
            raise ValueError(f"invalid raw fixture receipt: {name}")
        cases[name] = (c, raw, packed)
    if set(cases) != set(TEST_WIDTHS):
        raise ValueError("incomplete GPU test matrix")
    return cases


def preflight():
    def query(fields):
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-{fields}", "--format=csv,noheader,nounits"],
            text=True, timeout=15)
        return list(csv.reader(io.StringIO(output), skipinitialspace=True))

    info = query("gpu=index,uuid,pci.bus_id,compute_cap,memory.used,power.limit")
    if len(info) != 2 or tuple(row[1] for row in info) != GPU_UUIDS:
        raise ValueError("visible GPU identity or order differs from the pinned two-card profile")
    for ordinal, (index, _, pci, capability, memory, power) in enumerate(info):
        if (index != str(ordinal) or pci != PCI_ADDRESSES[ordinal] or capability != "8.0"
                or int(memory) > 1024 or float(power) != 175):
            raise ValueError(f"unexpected SM80 ordinal, capability or memory: {info}")
    if query("compute-apps=pid,gpu_uuid"):
        raise ValueError("visible GPUs have CUDA compute processes")
    return info


def run(image, cases):
    # Import only for execution. The desktop dry verifier has no CUDA dependency.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/hy4_ordered_bf16_cuda"))
    from driver import Driver, Handle, HPtr, Int, IPtr, Ptr, Uint

    size = ct.c_size_t

    class Rank(Driver):
        def __init__(self, index):
            super().__init__(index)
            self.context = Handle()
            try:
                self.call("cuCtxGetCurrent", [HPtr], ct.byref(self.context))
                self.report = self.identity()
                if (self.report["uuid"] != GPU_UUIDS[index][4:].replace("-", "")
                        or self.report["sms"] != 74):
                    raise ValueError(f"CUDA rank {index} does not match pinned card identity")
            except BaseException:
                self.close()
                raise

        def activate(self):
            self.call("cuCtxSetCurrent", [Handle], self.context)

        def alloc(self, scope, count, source=None):
            out = self.allocate(scope, count, source)
            scope.callback(self.activate)
            return out

        def h2d(self, dst, src, count):
            self.call("cuMemcpyHtoDAsync_v2", [Ptr, Handle, size, Handle],
                      dst, src, count, self.stream)

        def d2h(self, dst, src, count):
            self.call("cuMemcpyDtoHAsync_v2", [Handle, Ptr, size, Handle],
                      dst, src, count, self.stream)

        def pinned(self, scope, count):
            return self.resource(scope, "cuMemAllocHost_v2", "cuMemFreeHost",
                                 [HPtr, size], count)

    def active_close(rank):
        rank.activate()
        rank.close()

    with ExitStack() as owners:
        left = Rank(0)
        owners.callback(active_close, left)
        right = Rank(1)
        owners.callback(active_close, right)
        accessible = Int()
        right.call("cuDeviceCanAccessPeer", [IPtr, Int, Int],
                   ct.byref(accessible), right.device, left.device)
        if not accessible.value:
            raise RuntimeError("rank 1 cannot access rank 0 for the peer lane")
        right.call("cuCtxEnablePeerAccess", [Handle, Uint], left.context, 0)
        left.activate()
        pack = left.function(left.module(image), "hy4_pp_pack")
        pack_resources = left.resources(pack, 128)
        right.activate()
        unpack = right.function(right.module(image), "hy4_pp_unpack")
        resources = [pack_resources, right.resources(unpack, 128)]
        if any(r["binary_version"] != 80 or r["local_bytes_per_thread"] or
               r["static_shared_bytes"] or not r["max_blocks_per_sm"] for r in resources):
            raise RuntimeError(f"unexpected SM80 resources: {resources}")
        print(json.dumps({"cards": [left.report, right.report], "kernel_resources": resources}),
              flush=True)

        for receipt, raw, expected in cases.values():
            rows = receipt["rows"]
            tiles = rows * (ROW_BYTES // 256)
            grid = ((tiles + 3) // 4, 1, 1)
            raw_size = len(raw)
            packed_size = rows * PACKED_ROW_BYTES
            raw_image = np.frombuffer(raw + CANARY, np.uint8)

            with ExitStack() as buffers:
                left.activate()
                source = left.alloc(buffers, raw_size + len(CANARY), raw_image)
                send = left.alloc(buffers, packed_size + len(CANARY))
                flag = left.alloc(buffers, 4)
                stage0 = left.pinned(buffers, raw_size)
                flag_host = left.pinned(buffers, 4)
                source_fence = left.resource(buffers, "cuEventCreate", "cuEventDestroy_v2",
                                             [HPtr, Uint], 2)
                buffers.callback(left.activate)
                left.fill(send, packed_size + len(CANARY), CANARY[0])
                left.sync()
                right.activate()
                output = right.alloc(buffers, raw_size + len(CANARY))
                recv = right.alloc(buffers, packed_size + len(CANARY))
                stage1 = right.pinned(buffers, raw_size)
                # Both timestamps belong to the destination context. Wait for start
                # before submitting source work so that it brackets the whole handoff.
                start_event, end_event = [
                    right.resource(buffers, "cuEventCreate", "cuEventDestroy_v2", [HPtr, Uint], 0)
                    for _ in range(2)
                ]
                buffers.callback(right.activate)
                right.fill(output, raw_size + len(CANARY), CANARY[0])
                right.fill(recv, packed_size + len(CANARY), CANARY[0])
                right.sync()

                def fence_readback():
                    left.call("cuEventRecord", [Handle, Handle], source_fence, left.stream)
                    left.call("cuEventSynchronize", [Handle], source_fence)

                def handoff(path, use_pack):
                    right.activate()
                    right.call("cuEventRecord", [Handle, Handle], start_event, right.stream)
                    right.call("cuEventSynchronize", [Handle], start_event)
                    begin = time.perf_counter_ns()
                    left.activate()
                    if use_pack:
                        left.fill(flag, 4, 0)
                        left.launch(pack, grid, 128, [Ptr(source), Ptr(send), Uint(tiles), Ptr(flag)])
                        left.d2h(flag_host, flag, 4)
                        fence_readback()
                    elif path == "peer":
                        left.sync()
                    mode = ct.cast(flag_host, ct.POINTER(Uint)).contents.value if use_pack else 1
                    if mode != (0 if use_pack and expected else 1):
                        raise RuntimeError("GPU fallback flag differs from the reference")
                    encoded = mode == 0
                    tx, rx, payload = (send, recv, packed_size) if encoded else (source, output, raw_size)
                    source_ready = time.perf_counter_ns()
                    if path == "host":
                        left.d2h(stage0, tx, payload)
                        fence_readback()
                        ct.memmove(stage1, stage0, payload)
                        right.activate()
                        right.h2d(rx, stage1, payload)
                    else:
                        right.activate()
                        right.call("cuMemcpyPeerAsync", [Ptr, Handle, Ptr, Handle, size, Handle],
                                   rx, right.context, tx, left.context, payload, right.stream)
                    if encoded:
                        right.launch(unpack, grid, 128, [Ptr(recv), Ptr(output), Uint(tiles)])
                    right.call("cuEventRecord", [Handle, Handle], end_event, right.stream)
                    right.sync()
                    end = time.perf_counter_ns()
                    elapsed_ms = ct.c_float()
                    right.call("cuEventElapsedTime", [ct.POINTER(ct.c_float), Handle, Handle],
                               ct.byref(elapsed_ms), start_event, end_event)
                    destination_clock_us = elapsed_ms.value * 1000
                    if not math.isfinite(destination_clock_us) or destination_clock_us <= 0:
                        raise RuntimeError("invalid destination-clock handoff time")
                    return {"mode": "packed" if encoded else "raw", "copy_bytes": payload,
                            "rank0_control_d2h_bytes": 4 if use_pack else 0,
                            "peer_bytes": payload if path == "peer" else 0,
                            "rank0_payload_d2h_bytes": payload if path == "host" else 0,
                            "rank1_payload_h2d_bytes": payload if path == "host" else 0,
                            "host_memcpy_bytes": payload if path == "host" else 0,
                            "source_ready_us": (source_ready - begin) / 1000,
                            "transfer_and_unpack_us": (end - source_ready) / 1000,
                            "destination_clock_us": destination_clock_us,
                            "wall_us": (end - begin) / 1000}

                def verify(use_pack):
                    if right.read(output, raw_size + len(CANARY), np.uint8).tobytes() != raw + CANARY:
                        raise RuntimeError("destination words or canary differ")
                    if use_pack and expected and right.read(
                            recv, packed_size + len(CANARY), np.uint8).tobytes() != expected + CANARY:
                        raise RuntimeError("wire representation or receive canary differs")
                    left.activate()
                    if left.read(source, raw_size + len(CANARY), np.uint8).tobytes() != raw + CANARY:
                        raise RuntimeError("rank 0 input was modified")
                    actual = left.read(send, packed_size + len(CANARY), np.uint8).tobytes()
                    if (actual[-len(CANARY):] != CANARY
                            or (use_pack and expected and actual != expected + CANARY)):
                        raise RuntimeError("pack representation or send canary differs")

                try:
                    for path in ("peer", "host"):
                        samples = [[], [], []]
                        for i in range(9):
                            # Flank packed mode with the same raw path and payload.
                            for arm, use_pack in enumerate((False, True, False)):
                                if i == 0:
                                    right.activate()
                                    right.fill(output, raw_size, 0x27 + arm)
                                    right.sync()
                                sample = handoff(path, use_pack)
                                if i == 0:
                                    verify(use_pack)
                                if i >= 2:
                                    samples[arm].append(sample)
                        p50 = [statistics.median(s["wall_us"] for s in arm) for arm in samples]
                        device_p50 = [statistics.median(s["destination_clock_us"] for s in arm) for arm in samples]
                        print(json.dumps({**receipt, "path": path, "median_wall_us": p50,
                                          "median_destination_clock_us": device_p50,
                                          "device_scratch_bytes": [packed_size + 4, packed_size],
                                          "experiment_device_canary_bytes": [128, 128],
                                          "pinned_scratch_bytes": [raw_size + 4, raw_size],
                                          "samples_by_arm": samples}), flush=True)
                finally:
                    # Attempt both fences before any buffer destructor, including partial enqueue.
                    try:
                        left.activate()
                        left.sync()
                    finally:
                        right.activate()
                        right.sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cases = sealed_files(args.manifest, args.manifest_sha256, args.image)
    print(json.dumps({"case_count": len(cases), "manifest_sha256": args.manifest_sha256,
                      "cuda_requested": args.execute}), flush=True)
    if args.execute:
        print(json.dumps({"preflight": preflight()}), flush=True)
        run(args.image, cases)


if __name__ == "__main__":
    main()
