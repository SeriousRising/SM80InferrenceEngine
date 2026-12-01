"""Build and qualify the standalone v2 pack without changing the v1 serving ABI."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np

from .fixture import TRAINED, compare, digest, faithful_work, logical_mask, metrics, work

V1_FIXTURE = "a34b8751a4514fb99809661e6c6b2e69ace275722e95b60bb79b778b29c0b9a2"
V1_DEVICE = "d9b8b616a9b669baf6efcc8b3f6149e1c5cb32959217fd962095235f9b154f3d"
V2 = "hy4-prefill-faithful/v2"
STAGE_NAMES = ("expansion","scaled","probability","ungated","sigmoid")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def old_receipt(args):
    if sha(args.baseline_receipt) != V1_DEVICE:
        raise ValueError("expected the original physical SM80 receipt")
    return json.loads(args.baseline_receipt.read_text())


def read_group(file, prefix):
    return {k[len(prefix):]:file[k] for k in file.files if k.startswith(prefix)}


def put(file, name, data):
    info = zipfile.ZipInfo(name+".npy")
    info.compress_type = zipfile.ZIP_DEFLATED
    with file.open(info,"w",force_zip64=True) as out:
        np.lib.format.write_array(out,np.ascontiguousarray(data) if np.ndim(data) else np.asarray(data),allow_pickle=False)


def same_arrays(got, expected):
    if got.dtype == np.int32:
        wrong = int(np.count_nonzero(got != expected))
        return dict(passed=wrong==0, elements=int(got.size), mismatches=wrong)
    result = metrics(got,expected)
    result["passed"] = result["bit_mismatches"]==0 and result["unexpected_nonfinite_or_mask"]==0
    return result


def freeze(args, original_names, validate):
    import torch
    from .faithful_reference import Host, pinned
    from .trained import capture
    from .cpu_reference import hf
    from .localize import witness

    if sha(args.baseline_fixture) != V1_FIXTURE:
        raise ValueError("expected the immutable original frozen operands")
    receipt = old_receipt(args)
    if args.fixture.resolve() == args.baseline_fixture.resolve():
        raise ValueError("the v2 fixture needs its own output path")
    if sha(args.reference) != receipt["source_sha256"]:
        raise ValueError("the trained BOS capture differs from the first physical gate")
    torch.set_num_threads(3)
    cfg = hf.HYV4FlashTextConfig.from_dict(json.loads((args.checkpoint/"config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    reports, hashes, stage_hashes, provenance, localization = {}, {}, {}, {}, {}
    args.fixture.parent.mkdir(parents=True,exist_ok=True)
    with (torch.inference_mode(), tempfile.TemporaryDirectory(dir=args.fixture.parent) as temp,
          np.load(args.baseline_fixture,allow_pickle=False) as original):
        path = Path(temp)/"fixture.npz"
        host = Host(temp)
        with zipfile.ZipFile(path,"w") as output:
            for name in (*original_names,*TRAINED):
                if name in TRAINED:
                    data, provenance[name] = capture(args.checkpoint,args.short_reference,name)
                else:
                    data = read_group(original,name+"/")
                    if digest(data)!=receipt["payload_sha256"][name]:
                        raise ValueError(f"original operand digest differs for {name}")
                expected, visible = pinned(data,cfg)
                if name in TRAINED:
                    data["expected"] = expected["gated"]
                    if data["q"].shape[1]==32:
                        data["pinned_mask"] = np.packbits(visible,axis=1,bitorder="little")
                validate(data,name)
                actual = host.run(data)
                checks = {"cpu_"+k:metrics(actual[k],array) for k,array in expected.items()}
                mismatches = int(np.count_nonzero(logical_mask(data)!=visible))
                checks["per_query_mask"] = dict(passed=mismatches==0,mismatches=mismatches,elements=int(visible.size))
                checks["pinned_vs_frozen"] = same_arrays(expected["gated"],data["expected"])
                if "archived" in data:
                    checks["pinned_vs_actual_model_o_proj_input"] = same_arrays(expected["gated"],data["archived"])
                if name in receipt["cases"]:
                    localization[name] = witness(data,expected,receipt["cases"][name])
                stages = {k:expected[k] for k in (*STAGE_NAMES,"raw_dots") if k in expected}
                hashes[name],stage_hashes[name] = digest(data),digest(stages)
                for key,array in data.items():
                    put(output,name+"/operands/"+key,array)
                for key,array in stages.items():
                    put(output,name+"/stages/"+key,array)
                reports[name] = dict(work=faithful_work(data),original_work=work(data),checks=checks)
                print(f"{name} CPU stages {all(v['passed'] for v in checks.values())}",flush=True)
            meta = dict(format=V2,baseline_fixture_sha256=V1_FIXTURE,baseline_receipt_sha256=V1_DEVICE,
                        source_sha256=sha(args.reference),short_source_sha256=sha(args.short_reference),
                        payload_sha256=hashes,stage_sha256=stage_hashes,trained_provenance=provenance)
            put(output,"metadata",np.array(json.dumps(meta,sort_keys=True)))
        path.replace(args.fixture)
    return dict(mode="cpu-faithful",device_executed=False,cases=reports,original_witnesses=localization,**meta)


def first_stage(checks):
    def mismatch(keys):
        for key in keys:
            v = checks.get(key)
            if v and (v.get("bit_mismatches",0) or v.get("mismatches",0) or not v["passed"]):
                return key
        return None
    return dict(index=mismatch(("stage_raw_dots","index_vs_frozen","selected_vs_frozen",
                                "device_selection_vs_pinned_token_mask")),
                attention=mismatch((*sorted(k for k in checks if k.startswith("stage_expansion_")),
                                    "stage_scaled","stage_probability","stage_ungated",
                                    "stage_sigmoid","prefill_vs_pinned_eager")))


def execute(args, original_names, validate):
    from .device_gate import check, device

    receipt = old_receipt(args)
    names = (*original_names,*TRAINED)
    if args.fixture_sha256 and sha(args.fixture)!=args.fixture_sha256:
        raise ValueError("v2 fixture SHA-256 differs")
    packs = {"candidate":args.pack, "original":args.original_pack,
             "candidate_trace":args.pack/"trace-faithful", "original_trace":args.pack/"trace-original"}
    manifests = {k:sha(v/"manifest.json") for k,v in packs.items()}
    if manifests["original"]!=receipt["manifest_sha256"] or sha(args.mla_pack/"manifest.json")!=receipt["scalar_manifest_sha256"]:
        raise ValueError("use the two production comparator images from the first physical gate")
    cases = {}
    with np.load(args.fixture,allow_pickle=False) as archive, ExitStack() as stack:
        meta = json.loads(archive["metadata"].item())
        if (meta["format"]!=V2 or set(meta["payload_sha256"])!=set(names) or
            meta["baseline_fixture_sha256"]!=V1_FIXTURE or meta["baseline_receipt_sha256"]!=V1_DEVICE):
            raise ValueError("incomplete faithful fixture")
        devices = {k:stack.enter_context(device(args.device,v,args.mla_pack,trace=k.endswith("_trace")))
                   for k,v in packs.items()}
        for name in names:
            data,stages = (read_group(archive,f"{name}/{group}/") for group in ("operands","stages"))
            validate(data,name)
            expected_stage_keys = set(STAGE_NAMES)|({"raw_dots"} if "iq" in data else set())
            if (set(stages)!=expected_stage_keys or digest(data)!=meta["payload_sha256"][name] or
                digest(stages)!=meta["stage_sha256"][name] or
                (name in receipt["cases"] and digest(data)!=receipt["payload_sha256"][name])):
                raise ValueError(f"{name} frozen operands or stage references differ")
            obs, runs = {}, {}
            for key, dev in devices.items():
                obs[key] = {}
                with dev.scope():
                    runs[key] = check(dev,data,stages=stages if key.endswith("_trace") else None,
                                      observed=obs[key],scalar=key=="candidate")
            scalar_output = obs["candidate"].pop("scalar_gated")
            runs["original"]["prefill_vs_scalar"] = compare(obs["original"]["gated"], scalar_output)
            runs["original"]["scalar_vs_pinned_eager"] = runs["candidate"]["scalar_vs_pinned_eager"]
            checks = dict(runs["candidate"])
            checks.update({k:v for k,v in runs["candidate_trace"].items() if k.startswith("stage_")})
            for variant in ("candidate","original"):
                for key,value in obs[variant].items():
                    checks[f"{variant}_instrumentation_preserved_{key}"] = same_arrays(obs[variant+"_trace"][key],value)
            if name in receipt["cases"]:
                prior = receipt["cases"][name]["checks"]
                repeated = {k:runs["original"].get(k)==v for k,v in prior.items()}
                checks["original_physical_receipt_repeated"] = dict(passed=all(repeated.values()),measures=repeated)
            cases[name] = dict(checks=checks,work=faithful_work(data),original_release=runs["original"],
                               original_trace=runs["original_trace"],original_first_difference=first_stage(runs["original_trace"]),
                               candidate_first_difference=first_stage(runs["candidate_trace"]))
            print(f"{name} candidate original strict gates {all(v['passed'] for v in checks.values())}",flush=True)
            if args.json:
                partial = args.json.with_name(args.json.name+".partial")
                partial.parent.mkdir(parents=True,exist_ok=True)
                tmp = partial.with_name(partial.name+".tmp")
                tmp.write_text(json.dumps(dict(complete=False,cases=cases,manifests=manifests),allow_nan=False)+"\n")
                tmp.replace(partial)
    pinned = ("index_vs_frozen","selected_vs_frozen","device_selection_vs_pinned_token_mask",
              "prefill_vs_pinned_eager","prefill_vs_archived_o_proj_input")
    pinned_pass = all(check["passed"] for case in cases.values() for key,check in case["checks"].items()
                      if key in pinned or key.startswith("stage_"))
    return dict(mode="device-faithful",complete=True,device_executed=True,candidate_vs_pinned_passed=pinned_pass,
                sm=80,ordinal=args.device,cases=cases,
                manifests=manifests,scalar_manifest_sha256=sha(args.mla_pack/"manifest.json"),**meta)
