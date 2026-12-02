"""Compact inputs and exact word comparisons for strict Q1 expansion."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from kernels.hy4_prefill_cuda.fixture import digest, pages_for, physical

FORMAT = "hy4-q1-expand-kv/v1"
GUARD_WORDS = 32
CANARY = np.uint16(0x5AA5)
POISON = np.uint16(0x7FC1)
SYMBOL = "hy4_q1_expand_kv_v1"
SCALAR = "hy4_fidelity_expand_kv"
SCALAR_CUBIN = "ece36336ef8e9aa64d251ac3408a02bf6a1665f917b2f47c2cfec36cdd4dc03f"
PACK_PINS = {
    "mla": "50d33d0f8ec2473e409812723c2b56de83c7be2ed5508f424200ba170dd97648",
    "mla_fidelity": "a03c65ac3a07b09ed49fedde339af8afc7eecc34906a7cc16907483cc730199a",
    "direct_q1": "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3",
}
CONTROL_SOURCES = {
    "kernels/hy4_mla_cuda/fidelity.cu": "587d43e9c1d361e301ba1e4aa72e05c4495d1e2ef0904fd3caeb5217816f7144",
    "kernels/hy4_mla_cuda/fidelity.cuh": "02e639a7fa7caf61dd358e3e0368013fafc6792e7451dd732666f95b88666fe0",
    "kernels/hy4_mla_cuda/fidelity_host.cpp": "650d67d3f53e87c6e8a2641dfde3739f453de785da131f33e773133a4caa76d0",
    "kernels/hy4_prefill_cuda/direct_host.cpp": "2a9534c7a2ac68cd796d3e7db904dd9215a6b28153ba3c727c042e1726973bde",
}


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pin(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"unexpected SHA-256 for {path}: {actual}")
    return actual


def visible_count(heads, context):
    own, tail = divmod(context-1, 4)
    return 4*min(511, own) + tail+1 if heads == 32 else min(context, 512)


def word_check(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("raw comparison requires identical dtype and shape")
    a = actual.view("u4") if actual.dtype == np.float32 else actual
    b = expected.view("u4") if expected.dtype == np.float32 else expected
    mismatches = a != b
    result = {"words": b.size, "bit_mismatches": int(mismatches.sum())}
    if expected.dtype == np.uint16:
        near = (b & 0x7fff) <= 0x3a80
        result.update(near_zero_words=int(near.sum()), near_zero_mismatches=int((mismatches & near).sum()))
    result["passed"] = not bool(mismatches.any())
    if not result["passed"]:
        i = int(np.argmax(mismatches))
        result["first_mismatch"] = [i, int(a.flat[i]), int(b.flat[i])]
    return result


def padded(data, *, fill=CANARY):
    size = data.size if isinstance(data, np.ndarray) else int(np.prod(data))
    words = np.full(size + 2*GUARD_WORDS, fill, "u2")
    if isinstance(data, np.ndarray):
        words[GUARD_WORDS:-GUARD_WORDS] = data.reshape(-1)
    return words


@dataclass
class Case:
    name: str
    provenance: dict
    data: dict
    weights: np.ndarray
    offset: int

    @property
    def context(self):
        return len(self.data["kv"])

    @property
    def heads(self):
        return len(self.weights)

    @property
    def past(self):
        return self.context - self.offset - 1

    @property
    def slots(self):
        if self.heads == 64:
            return np.arange(max(0, self.context-512), self.context, dtype="i4")
        ids = self.data["selected"].reshape(-1)
        active = ids[ids >= 0]
        slots = (4*active[:, None] + np.arange(4, dtype="i4")).reshape(-1)
        return slots[slots < self.context]

    @property
    def visible(self):
        return visible_count(self.heads, self.context)

    def physical(self):
        pages = pages_for(self.past) if self.heads == 32 else None
        old, stride = physical(self.data["kv"], self.past, 64, pages)
        staged = np.concatenate((self.data["kv"][self.past:],
                                 self.data.get("future_kv", np.empty((0, 576), "u2"))))
        return old, stride, pages, staged


def load_cases(archive, names=None):
    meta = json.loads(archive["metadata"].item())
    if meta["format"] != FORMAT or not meta["cases"]:
        raise ValueError("expected a sealed Q1 operand fixture")
    if names is not None and (not names or len(set(names)) != len(names) or not set(names) <= meta["cases"].keys()):
        raise ValueError("unknown or repeated Q1 fixture cases")
    weights = {}
    for name in names if names is not None else meta["cases"]:
        info = meta["cases"][name]
        prefix = f"{name}/"
        arrays = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
        if digest(arrays) != info["payload_sha256"]:
            raise ValueError(f"raw operand payload differs for {name}")
        key = info["weight"]
        if key not in weights:
            weights[key] = archive["weight/"+key]
            if digest({"weight": weights[key]}) != meta["weights"][key]:
                raise ValueError(f"projection weights differ for {key}")
        case = Case(name, info["provenance"], arrays, weights[key], info["offset"])
        e = arrays["expansion"]
        if (case.heads not in (32, 64) or len(case.slots) != case.visible
                or np.any(np.diff(case.slots) <= 0) or case.past < 0
                or e.shape != (case.visible, case.heads, 448)):
            raise ValueError(f"invalid compact layout for {name}")
        yield case


def adversarial(visible, heads):
    x = np.zeros((visible, 576), "u2")
    x[:, 512:] = POISON
    x[:, :4] = 0x3f80
    x[:, [11, 10, 13, 15, 14, 17, 19]] = [0x1a80, 0x1a00, 0x1e00, 0x3f80, 0x5f80, 0x0001, 0x3f80]
    w = np.zeros((heads, 448, 512), "u2")
    columns = [0, 31, 32, 63, 64, 447]
    for h in (0, heads-1):
        w[h, columns[0], :4] = [0x3f80, 0x4f80, 0x4000, 0xcf80]
        w[h, columns[1], :2] = [0x3b80, 0x3f80]
        w[h, columns[2], :2] = [0x3c40, 0x3f80]
        w[h, columns[3], [11, 10, 13]] = [0x1a00, 0x9a00, 0x1e00]
        w[h, columns[4], [15, 14]] = [0xff00, 0x5f80]
        w[h, columns[5], 17] = 0xbf80 if h else 0x3f80
    # NaN * zero would affect every channel. Test nonfinite input in one weight row.
    w[0, 65, 19] = 0x7fc1
    # Change the sign of a small term on the final real row of a partial tile.
    x[-1, 17] = 0x8001
    return x, w, columns


def adversarial_checks(output, columns):
    expected = np.array([0 if len(output) == 1 else 0x4000, 0x3f80, 0x3f82, 0, 0x7f00, 1], "u2")
    liveness = np.broadcast_to(expected, (len(output), 2, len(columns))).copy()
    liveness[:, 1, -1] = 0x8001
    liveness[-1, 0, -1], liveness[-1, 1, -1] = 0x8001, 1
    got = output[:, [0, output.shape[1]-1]][:, :, columns]
    return {"explicit_words": word_check(got, liveness),
            "nan": {"passed": bool(np.all((output[:, 0, 65] & 0x7fff) > 0x7f80))}}
