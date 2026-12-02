"""Build the standalone iHC component from pinned local W12, W15, W17 and W20 artifacts."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_DIR = Path("runtime/src/executor/hy4")
SHARED = HERE.parent / "hy4_ordered_bf16_cuda"
sys.path[:0] = [str(HERE), str(SHARED), str(ROOT)]
from fixtures import digest, file_digest, safetensors_header, tensor

from gate import HIDDEN, WIDTH, HostOracle, exact, outputs, route, save
from tools.hy4_reference_identity import VerifiedShards, release_shards
from tools.hy4_reference_weights import Checkpoint

W17_ELF = "7292a227186d07c69d37c88e4549d1eb3530a4094102464dd883bf346a768418"
W17_RECEIPT = "809bb52b638a6a47c86d41095164f53fad12e28ec735a10555b6cb8e10b4d6a9"
W17_EVENTS = "7854df70b0f751c4a1092f094bdf1a92db758edee86be4d7a12e08b7fedcd00d"
W20_ELF = "ec4176b4de96c8ba281e9709e158c47e70ddf5cf7923dcdeda32b8bcb2f65c79"
W15_JOBS = "e03d21705f2c0e26c5728dbadfad446bdcbb8f8eb60e9f1478c704ac2b66b50c"
BASE_PTX = "87ab6588ec8acb3d1da901f747efe77d316ae41bfc8150ac4216f38ea3bf2e82"
BASE_CUBIN = "89a7d191b05726f2fdb8c800018545e83724408e63df16bc096a2d45dc9cfc6e"
W11_CUBIN = "2a99a301d42367f2911ad2db36a03ec54231f303d486af05f11bf2dcec114f8c"
W12_WITNESS = "90043347203bf4d5de1b4c53fae0b030b6e7aac33c00d67a6f146e123656de8b"
ROUTER = Path("kernels/hy4_moe_cuda/fidelity_router.cuh")


def read(path):
    return json.loads(path.read_text())


def pin(path, sha):
    if file_digest(path) != sha:
        raise ValueError(f"pinned file differs: {path}")
    return path


def copy(src, dest, sha=None):
    if sha is not None:
        pin(src, sha)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def run(*argv, log):
    with log.open("w") as f:
        subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def build(out, args, w15_pins):
    cu = args.cuda_bin.resolve()
    audit = out / "build"
    audit.mkdir()
    run(cu / "nvcc", "--version", log=audit / "toolkit.log")
    if "V12.9.86" not in (audit / "toolkit.log").read_text():
        raise ValueError("use the original CUDA 12.9.86 toolchain")

    provenance = args.w17_bundle / "provenance"
    receipt = copy(provenance / "release-receipt.json", out / "evidence/w17-release.json", W17_RECEIPT)
    receipt = read(receipt)
    if receipt["binary_sha256"] != W17_ELF:
        raise ValueError("W17 receipt names a different serving ELF")
    archive = copy(provenance / "release-src.tar.gz", out / "evidence/w17-release-src.tar.gz",
                   receipt["source_archive_sha256"])
    manifest = copy(provenance / "release-SHA256SUMS", out / "evidence/w17-release-SHA256SUMS",
                    receipt["source_manifest_sha256"])
    sources = {name: sha for sha, name in (line.split(maxsplit=1)
                                         for line in manifest.read_text().splitlines())}
    with tarfile.open(archive) as tar:
        for name in ("ordered_hc.cu", "ordered_hc.ptx", "ordered.rs", "aten_scalar_exp.h"):
            path = BASE_DIR / name
            member = tar.extractfile("release-src/" + str(path)).read()
            if digest(member) != sources[str(path)]:
                raise ValueError(f"archived source failed its digest: {path}")
            if name != "ordered.rs":
                pin(ROOT / path, digest(member))
            dest = out / "source" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(member)
    for path in (ROUTER, BASE_DIR / "LICENSE-ARM-EXP.txt"):
        copy(ROOT / path, out / "source" / path)
    for name in ("ordered_ihc.cu", "oracle.cpp"):
        path = (HERE / name).relative_to(ROOT)
        copy(ROOT / path, out / "source" / path)
    baseline = out / "source" / BASE_DIR / "ordered_hc.ptx"
    ptx = pin(baseline, BASE_PTX).read_bytes()
    w20_process = copy(args.w20_run / "process.json", out / "evidence/w20-process.json",
                       "4ec73c584e7dca933c524323c31234a1d164de754dc2bcdbf0d2394f062b187e")
    if read(w20_process)["frozen"]["binary_sha256"] != W20_ELF:
        raise ValueError("W20 process names a different serving ELF")
    offsets = {}
    for label, path, sha in (("w17", args.w17_bundle / "sm80-serve", W17_ELF),
                             ("w15", args.w15 / "bin/merged", w15_pins["bin/merged"]),
                             ("w20", args.w20_elf, W20_ELF)):
        elf = copy(path, out / (label + ".elf"), sha).read_bytes()
        if not elf.startswith(b"\x7fELF") or elf.count(ptx) != 1:
            raise ValueError(f"one exact ordered iHC PTX is required in {label}")
        offsets[label] = elf.index(ptx)
        if label == "w17":
            (out / "w17.ptx").write_bytes(elf[offsets[label]:offsets[label] + len(ptx)])
    source = out / "source"
    common = ["-ptx", "-arch=compute_80", "-O3", "--fmad=false", "--ftz=false"]
    run(cu / "nvcc", *common, source / BASE_DIR / "ordered_hc.cu",
        "-o", audit / "source-rebuild.ptx", log=audit / "source-rebuild.log")
    if (audit / "source-rebuild.ptx").read_bytes() != ptx + b"\n":
        raise ValueError("rebuilding W17 source differs from the ELF PTX beyond the final newline")
    selected = source / HERE.relative_to(ROOT)
    run(cu / "nvcc", *common, selected / "ordered_ihc.cu",
        "-o", audit / "candidate.ptx", log=audit / "candidate-nvcc.log")
    for label, path, count in (("w17", out / "w17.ptx", 3),
                               ("source-rebuild", audit / "source-rebuild.ptx", 3),
                               ("candidate", audit / "candidate.ptx", 3)):
        cubin = out / (label + ".cubin")
        log = audit / (label + "-ptxas.log")
        run(cu / "ptxas", "-arch=sm_80", "-O3", "-v", path, "-o", cubin, log=log)
        resources = audit / (label + "-resources.log")
        run(cu / "cuobjdump", "--dump-resource-usage", cubin, log=resources)
        run(cu / "cuobjdump", "--dump-sass", cubin, log=audit / (label + ".sass"))
        reports = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                             log.read_text())
        local = re.findall(r"\bLOCAL:(\d+)", resources.read_text())
        if reports != [("0", "0", "0")] * count or local != ["0"] * count:
            raise ValueError(f"{label} must have zero stack, local and spills")
    retained = pin(args.w12 / "ordered_hc-v1.cubin", BASE_CUBIN).read_bytes()
    if (out / "w17.cubin").read_bytes() != retained or (out / "source-rebuild.cubin").read_bytes() != retained:
        raise ValueError("ELF PTX, rebuilt source and retained W12 scalar-v1 cubins differ")
    copy(args.w12 / "w11-ordered_hc.cubin", out / "w11-control.cubin", W11_CUBIN)
    run(cu / "cuobjdump", "--dump-resource-usage", out / "w11-control.cubin",
        log=audit / "w11-resources.log")
    run("g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
        "-fPIC", "-shared", selected / "oracle.cpp", "-o", out / "oracle.so",
        log=audit / "host.log")
    return {"elf_sha256": W17_ELF, "elf_offset": offsets["w17"],
            "other_elf_offsets": offsets, "ptx_sha256": BASE_PTX, "ptx_bytes": len(ptx),
            "normalized_source_ptx": "one compiler-added trailing newline",
            "offline_cubin_sha256": BASE_CUBIN, "offline_matches_w12": True,
            "candidate_cubin_sha256": file_digest(out / "candidate.cubin")}


def events(out, args):
    expected = read(copy(args.w17_events, out / "evidence/w17-events.json", W17_EVENTS))
    plan = copy(args.w17_run / "run-plan.json", out / "evidence/w17-run-plan.json")
    if read(plan)["elf_sha256"] != W17_ELF:
        raise ValueError("W17 events were not collected from the frozen ELF")
    profile = args.w17_run / "serial-k5-profile"
    raw = copy(profile / "cuda-profile.jsonl", out / "evidence/w17-cuda-profile.jsonl",
               expected["profile_sha256"])
    actual = {}
    for wave, entry in expected["waves"].items():
        scope = read(copy(profile / wave / "cuda-events.json", out / f"evidence/w17-{wave}.json",
                          entry["summary_sha256"]))
        if scope["every"] != 16 or not scope["coverage"]["attribution_complete"]:
            raise ValueError(f"incomplete event attribution for {wave}")
        ids = set(scope["coverage"]["observed_request_ids"])
        rows = {}
        with raw.open("rb") as f:
            f.seek(scope["from_byte"])
            while f.tell() < scope["through_byte"]:
                record = json.loads(f.readline())
                if record["record"] != "fence":
                    continue
                for batch in record["batches"]:
                    for obs in batch["observations"]:
                        dispatch = obs["dispatch"]
                        if dispatch["name"] != "hy4_ordered_hc":
                            continue
                        domain = obs["scope"]
                        if domain["response_id"] not in ids or any(
                                obs[key] for key in ("failed_dispatch", "dropped_samples", "incomplete")):
                            raise ValueError(f"invalid iHC event in {wave}")
                        if dispatch["block"] != [32, 1, 1] or dispatch["grid"][1:] != [1, 1]:
                            raise ValueError("unexpected baseline iHC launch geometry")
                        key = f"{record['rank']}/{domain['phase']}"
                        rows.setdefault(key, []).append({
                            "grid": dispatch["grid"], "eligible": obs["eligible"],
                            "timed": obs["timed"], "cuda_ms_sum": obs["cuda_ms_sum"] or 0.0})
            if f.tell() != scope["through_byte"]:
                raise ValueError("trace scope ended inside a record")
        for key, observations in rows.items():
            wanted = next(item for item in entry["wave_scoped_kernels"][key]
                          if item["name"] == "hy4_ordered_hc")
            for k in ("timed", "eligible"):
                if wanted[k] != sum(row[k] for row in observations):
                    raise ValueError(f"event count differs for {wave}/{key}/{k}")
            if abs(wanted["sampled_ms"] - sum(row["cuda_ms_sum"] for row in observations)) > 1e-9:
                raise ValueError(f"event duration differs for {wave}/{key}")
        actual[wave] = rows
    save(out / "evidence/w17-ihc-launches.json", actual)


def weights(checkpoint):
    model = Checkpoint(checkpoint)
    pins = release_shards()
    selected = {name: model.weight_map[name] for name in model.weight_map
                if name.startswith(("model.layers.0.", "model.layers.35.", "model.layers.36.",
                                    "model.hc_head.", "model.norm.weight"))
                and ("hc_" in name or "layernorm.weight" in name or name == "model.norm.weight")}
    if not model.pinned_metadata or model.shards != pins.keys():
        raise ValueError("expected the official pinned checkpoint")
    model._verified = VerifiedShards(model.root, {n: pins[n] for n in set(selected.values())})
    return model, selected


def field(source, name):
    entry = source["fields"][name]
    return np.asarray(entry["data"], dtype={"BF16": "<u2", "F32": "<f4"}[entry["dtype"]])


def freeze_cases(out, args, w15_pins):
    model, selected = weights(args.checkpoint)
    data = out / "data"
    data.mkdir()
    oracle = HostOracle(out / "oracle.so")
    cases, originals, trained = [], {}, {}

    def put(label, array):
        array = np.ascontiguousarray(array)
        relative = f"data/{label}.bin"
        path = out / relative
        if path.exists() and path.read_bytes() != array.tobytes():
            raise ValueError(f"conflicting raw fixture data: {label}")
        path.write_bytes(array.tobytes())
        return relative

    def w15(relative, name):
        originals[name] = copy(args.w15 / relative, out / "evidence" / name, w15_pins[relative])
        return originals[name]

    def parameter(name):
        raw = model.raw(name)
        if raw.dtype not in (np.dtype("<u2"), np.dtype("<f4")):
            raise ValueError(f"unsupported parameter dtype: {name}, {raw.dtype}")
        trained[name] = {"shard": selected[name], "sha256": digest(raw.tobytes()),
                         "data": put(name, raw), "shape": raw.shape}
        return raw, trained[name]["data"]

    def emit(name, op, raw, source, anchors=None, params=None, timed=False, **options):
        case = {"name": name, "op": op, "rows": raw["x"].shape[0],
                "origin": source, "timed": timed, **options}
        raw |= oracle.run(case, raw)
        if anchors:
            case["independent_checks"] = {
                key: exact(f"{name} independent {key}", raw[key], values.reshape(raw[key].shape))
                for key, values in anchors.items()}
        if route(case) != "baseline":
            for key, actual in oracle.run(case, raw, staged=True).items():
                exact(f"{name} staged {key}", actual, raw[key])
        case["data"] = {key: params[key] if params and key in params else put(f"{name}.{key}", v)
                        for key, v in raw.items()}
        if set(outputs(case)) - case["data"].keys():
            raise ValueError("missing expected outputs")
        cases.append(case)
        return raw

    def mix(name, layer, input_, source, anchors=None, timed=False, **options):
        head = layer == "head"
        if head:
            prefix = "model.hc_head.hc_head"
        else:
            index, branch = layer
            kind = {"attn": "attn", "ffn": "mlp"}[branch]
            prefix = f"model.layers.{index}.hc_{kind}_layer.hc_pre.hc"
        x = np.ascontiguousarray(input_.reshape(-1, WIDTH))
        gates = 4 if head else 8
        raw, param = {"x": x, "collapsed": np.empty((len(x), HIDDEN), dtype="<u2")}, {}
        if not head:
            raw["post"] = np.empty((len(x), 4), dtype="<f4")
        for name_, suffix in (("weights", "_fn"), ("base", "_base"), ("scale", "_scale")):
            raw[name_], param[name_] = parameter(prefix + suffix)
        return emit(name, "mix", raw, source, anchors, param, timed, gates=gates, **options)

    def norm(name, weight, x, anchor, source, timed):
        gain, filename = parameter(weight)
        width = gain.size
        x = x.reshape(-1, width)
        return emit(name, "norm", {"x": x, "weights": gain, "output": np.empty_like(x)},
                    source, {"output": anchor} if anchor is not None else None,
                    {"weights": filename}, timed, width=width, in_place=True)

    w20_projection_receipts = (
        "c34be7c61cebbea05166458ebeb5151d9c375e986361eed2db0aae7dac9e21a8",
        "e6da758360289420ab4854b62a420f83976b42a91885757ce98e23903884eca4",
    )
    comp_manifest = copy(args.w20_fixtures / "manifest.json", out / "evidence/w20-component.json",
                         "9c6c0c6224a5619065e0bc5d3848622a2ca1f6d38f790a4f880b5c9060377e36")
    for card, sha in enumerate(w20_projection_receipts):
        receipt = read(copy(args.w20_components / f"ordered-target-q1-gpu{card}.json",
                            out / f"evidence/w20-component-card{card}.json", sha))
        result, = [r for r in receipt["results"] if r["label"] == "cached-q1-l36-q_a_proj"]
        if receipt["manifest_sha256"] != file_digest(comp_manifest) or (
                result["origin"] != ["cases/layer-36.json", "attn.input", "attn.q_a"]):
            raise ValueError("W20 projection did not consume the W15 layer-36 operand")
    w20_x = "data/cached-q1-l36-q_a_proj-x.bin"
    w20_input = copy(args.w20_fixtures / w20_x, out / "evidence/w20-l36-q-a-input.bin",
                     read(comp_manifest)["files"][w20_x])
    cold32_result = read(copy(args.w20_run / "cold32/run.json", out / "evidence/w20-cold32.json",
                              "d1d50a138ea57a5fd7cc348b66610bfcbbce55a17fc68ce97c6b90ba3100e42d"))
    if not cold32_result["passed"]:
        raise ValueError("W20 cold32 comparison did not pass")

    q1 = read(w15("cases/layer-36.json", "w15-layer-36.json"))
    if q1["layer"] != 36 or q1["past"] != 32 or len(q1["tokens"]) != 33 or (
            cold32_result["verdicts"][0]["expected_output_ids"][0] != q1["tokens"][-1]):
        raise ValueError("W20 cold32 decision and cached W15 stage differ")
    exact("W20 projection's original normalized attention input",
          field(q1, "attn.input"), np.fromfile(w20_input, dtype="<u2"))
    q1_name = "W15 layer-36 cached Q1, reused by the W20 projection check"
    for branch, input_name in (("attn", "input"), ("ffn", "attn.streams")):
        mix(f"cold32-q1-l36-{branch}", (36, branch), field(q1, input_name), q1_name,
            {key: field(q1, f"{branch}.{key}") for key in ("post", "collapsed")}, True)
    norm("cold32-q1-l36-attn-norm", "model.layers.36.input_layernorm.weight",
         field(q1, "attn.collapsed"), field(q1, "attn.input"), q1_name, True)
    norm("cold32-q1-l36-q-norm", "model.layers.36.self_attn.q_a_layernorm.weight",
         field(q1, "attn.q_a"), field(q1, "attn.qnorm"), q1_name, True)

    for label, path in (("bos", "captures/bos.safetensors"),
                        ("cold32-q1", "cold/cold32_q1_2.safetensors"),
                        ("token2340", "q1/dfly_seed713_t09_next_q1.safetensors")):
        ref = w15(path, f"w15-{label}.safetensors")
        capture = copy(args.replayed / (label + ".safetensors"),
                       out / f"evidence/replayed-{label}.safetensors")
        meta = safetensors_header(capture)[0]["__metadata__"]
        if meta["source_sha256"] != file_digest(ref):
            raise ValueError(f"{label} replay has the wrong source")
        exact(label + " layer-0 boundary", tensor(capture, "boundary"),
              tensor(ref, "layer.0.streams"))
        if label == "token2340":
            token_ids = [token for call in json.loads(meta["schedule_calls"]) for token in call["query"]]
            if token_ids != [120000, 220, 2340]:
                raise ValueError("wrong token-2340 witness schedule")
        for branch in ("attn", "ffn"):
            is_witness = label == "token2340" and branch == "attn"
            result = mix(f"{label}-l0-{branch}", (0, branch), tensor(capture, branch + ".streams"),
                         f"pinned eager CPU replay of {path}",
                         {key: tensor(capture, f"{branch}.{key}") for key in ("post", "collapsed")},
                         label != "token2340", w11_control=is_witness)
            if is_witness:
                original = copy(args.w12 / "ihc-trained-gate.bin", out / "evidence/w12-trained-gate.bin",
                                W12_WITNESS).read_bytes()
                order = ("x", "weights", "base", "scale", "post", "collapsed")
                if original != b"".join(result[key].tobytes() for key in order) or (
                        int(result["post"].view("<u4")[0, 3]) != 0x3DD7F0D2):
                    raise ValueError("token 2340 differs from the original W12 witness")

    source = "W15 cold32 layer-35 stage"
    q32 = read(w15("cases/layer-35.json", "w15-layer-35.json"))
    for branch, input_name in (("attn", "input"), ("ffn", "attn.streams")):
        x = field(q32, input_name).reshape(-1, WIDTH)
        mix(f"cold32-prefill-l35-{branch}", (35, branch), x, source,
            {key: field(q32, f"{branch}.{key}") for key in ("post", "collapsed")})
        for rows in (2, 3, 7, 8, 9):
            mix(f"cold32-slice-{rows}-l35-{branch}", (35, branch), x[:rows],
                f"first {rows} genuine rows of {source}, with a new logical launch width")

    prefill = w15("cold/cold32_prefill.safetensors", "w15-cold32-prefill.safetensors")
    eager_head = copy(args.replayed / "hyper-head.safetensors",
                      out / "evidence/replayed-hyper-head.safetensors")
    head_sources = safetensors_header(eager_head)[0]["__metadata__"]
    for label, ref in (("bos", originals["w15-bos.safetensors"]),
                       ("cold32-q1", originals["w15-cold32-q1.safetensors"]),
                       ("cold32-prefill", prefill)):
        full = tensor(ref, "layer.41.streams").reshape(-1, WIDTH)
        expected = tensor(ref, "target.hidden").reshape(-1, HIDDEN)
        single = label != "cold32-prefill"
        x = full[-1:] if single else full
        hidden = expected[-1:] if single else expected
        if head_sources[label] != file_digest(ref):
            raise ValueError(f"{label} HyperHead replay has the wrong capture source")
        origin = f"{ref.name} layer.41.streams, {'last cached query' if single else 'full prefill'}"
        result = mix(f"{label}-hyper-head", "head", x, origin,
                     {"collapsed": tensor(eager_head, label + ".collapsed")}, timed=single)
        norm(f"{label}-head-norm", "model.norm.weight", result["collapsed"], hidden, origin, single)
        if not single:
            cases[-2]["last_readout"] = x.shape[0] - 1
            cases[-1]["last_readout"] = x.shape[0] - 1
    mix("cold32-prefill-last-row-as-singleton-control", "head",
        tensor(prefill, "layer.41.streams").reshape(-1, WIDTH)[-1:],
        "W15 cold32 final stream row replayed with singleton arithmetic as a shape control")

    q36 = read(w15("cases/layer-0.json", "w15-layer-0.json"))
    chat = w15("captures/verified-chat-prefill-desktop.safetensors", "w15-q36.safetensors")
    if q36["source_sha256"] != file_digest(chat) or len(q36["tokens"]) != 36:
        raise ValueError("chat prefill layer stages are not from the W15 capture")
    for branch, input_name in (("attn", "input"), ("ffn", "attn.streams")):
        mix(f"q36-prefill-l0-{branch}", (0, branch), field(q36, input_name), "W15 Q36 layer 0",
            {key: field(q36, f"{branch}.{key}") for key in ("post", "collapsed")})

    x = np.full((9, WIDTH), 0x8000, dtype="<u2")
    x[:, [0, 1, 2, 3, 4, 6, 12284, 12287]] = [0x3F80] * 8
    x[0, :] = 0x8000
    x[-1, 5] = 0x0001
    w = np.zeros((8, WIDTH), dtype="<f4")
    w[0, [0, 1, 2, 3]] = [16777216, 1, -16777216, 2]
    w[1, [1, 2, 6, 12284, 12287]] = [1, 16777216, -16777216, 1, 0.5]
    b = np.array([0, -3, 0, 0, 0, 0, 0, 0], dtype="<f4")
    b.view("<u4")[-1] = 0xC091E5FE
    synthetic_mix = {}
    for rows in (1, 9):
        result = emit(f"signed-zero-dot-order-m{rows}", "mix",
                      {"x": x[-rows:] if rows == 1 else x, "weights": w, "base": b,
                       "scale": np.array([0.015625, 1], dtype="<f4"),
                       "post": np.empty((rows, 4), dtype="<f4"),
                       "collapsed": np.empty((rows, HIDDEN), dtype="<u2")},
                      "synthetic cancellation, signed zero, tiny value and vector/scalar-tail probe",
                      gates=8)
        synthetic_mix[rows] = result
        if rows == 9 and (np.any(result["collapsed"][0]) or
                          result["post"].view("<u4")[0, 3] == result["post"].view("<u4")[-1, 3]):
            raise ValueError("signed-zero or scalar-tail probe failed to distinguish the modes")
    if np.array_equal(synthetic_mix[1]["collapsed"][-1], synthetic_mix[9]["collapsed"][-1]):
        raise ValueError("cancellation probe must distinguish singleton and batched dot order")

    for width in (32, 512, 1056, 12288):
        x = np.resize(np.array([0x8000, 0, 0x0001, 0x8001, 0x3f80, 0xbf80, 0x3780],
                               dtype="<u2"), (3, width))
        gain = np.resize(np.array([0x3f80, 0xbf80, 0x8000, 0x3f81, 0x3f7f],
                                  dtype="<u2"), width)
        result = emit(f"signed-zero-norm-k{width}", "norm",
                      {"x": x, "weights": gain, "output": np.empty_like(x)},
                      "synthetic signed zeros, gradual underflow and logical-width controls",
                      width=width, in_place=False)
        if not np.any(result["output"] == 0x8000):
            raise ValueError("normalization control lost its negative zero")
    return cases, trained, model._verified.pins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "cuda-bin", "checkpoint", "w12", "w15", "w17-bundle", "w17-events",
                "w17-run", "w20-elf", "w20-run", "w20-components", "w20-fixtures", "replayed"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    out = args.bundle.resolve()
    out.mkdir(mode=0o700)
    for name in ("gate.py", "replay_q1.py"):
        copy(HERE / name, out / name)
    copy(SHARED / "driver.py", out / "driver.py")
    w15 = copy(args.w15 / "jobs.json", out / "evidence/w15-jobs.json", W15_JOBS)
    w15_pins = {entry["path"]: entry["sha256"] for entry in read(w15)["files"]}
    baseline = build(out, args, w15_pins)
    events(out, args)
    cases, trained, shards = freeze_cases(out, args, w15_pins)
    cards = [{"uuid": "GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "pci": "00000000:01:00.0"},
             {"uuid": "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8", "pci": "00000000:02:00.0"}]
    files = {str(path.relative_to(out)): file_digest(path) for path in sorted(out.rglob("*"))
             if path.is_file()}
    manifest = out / "manifest.json"
    save(manifest, {"schema": "hy4-ordered-ihc-component-v1",
                    "baseline": baseline, "cards": cards, "cases": cases,
                    "checkpoint_tensors": trained, "verified_checkpoint_shards": shards, "files": files})
    sha = file_digest(manifest)
    (out / "manifest.sha256").write_text(f"{sha}  manifest.json\n")
    jobs = []
    for ordinal in (0, 1):
        for events_ in (False, True):
            name = f"{'events' if events_ else 'parity'}-card{ordinal}"
            argv = ["python3", "-I", "gate.py", "--manifest-sha256", sha, "--execute",
                    "--device", str(ordinal), "--output", name + ".json"]
            if events_:
                argv += ["--events"]
            jobs.append({"name": name, "argv": argv, "card": cards[ordinal]})
    save(out / "jobs.json", {"manifest_sha256": sha, "cwd": "bundle root", "jobs": jobs})
    print(f"{len(cases)} frozen cases, manifest {sha}")


if __name__ == "__main__":
    main()
