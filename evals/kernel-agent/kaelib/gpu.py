"""Track B: render the VM131 window script for a finished agent run. Nothing here touches a GPU."""

from .tasks import EVAL_ROOT, main_root


def plan(task, run_id, workspace, artifacts):
    spec = task["gpu"]
    values = {"RUN": run_id, "TASK": task["id"], "ROOT": str(main_root()), "ARTIFACTS": str(artifacts),
              "WORKSPACE": str(workspace), "BASE": task["base_commit"], "EVAL": str(EVAL_ROOT),
              "CAND_FLAGS": spec.get("candidate_flags", "")}
    if spec["mode"] == "vllm":
        values.update(VARIANT=spec["variant"], CELLS=spec["cells"])
    else:
        tests = []
        for index, command in enumerate(spec.get("device_tests", [])):
            tests.append(
                f'for d in 0 1; do ssh vm131 "cd ~/SM80kae-cand && sudo docker run --rm --network none --gpus \'\\"device=$d\\"\' '
                f'--entrypoint /opt/v/bin/python -v \\$PWD:/repo -v \\$HOME/SM80InferrenceEngine/.local:/repo/.local -w /repo $IMAGE '
                f'{command} > $V/device-{index}-$d.log 2>&1"; gate device_test "$?"; done')
        values["DEVICE_TESTS"] = "\n".join(tests) or "gate device_test 0  # the task lists no device test"
        steps = []
        for step in spec.get("perf_steps", []):
            for index, side in enumerate(("base", "cand", "cand", "base")):
                steps.append(f"perf {step['name']} {step['rank']} {step['requests']} {index} {side}")
        values["PERF_STEPS"] = "\n".join(steps) or ": # no perf-step metric for this task"
        cells = [f"  serve $side $pass {cell['mode']} {cell['cells']} {cell['flags']}" for cell in spec.get("serve", [])]
        values["SERVE_CELLS"] = "\n".join(cells) or "  : # no serving metric for this task"
    text = (EVAL_ROOT / f"gpu/window-{spec['mode']}.sh.tmpl").read_text()
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", value)
    if "@@" in text:
        raise ValueError("unfilled placeholder in the window script")
    return text
