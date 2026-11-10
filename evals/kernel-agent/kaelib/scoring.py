"""Scoring rules. They are pre-registered in docs/kernel-agent-eval.md; change both together and
bump HARNESS_VERSION, so old and new scores never share a comparison row."""

import json
import math
import re
import statistics

MIN_RUNS = 3            # runs per agent per task before the task counts in a ranking
MIN_REPEATS = 3         # timed repeats per side before speed counts (track B)
NOISE_FLOOR = 0.01      # smallest relative noise band a GPU metric can claim
SEVERITIES = {"blocker": "blocker", "critical": "blocker", "high": "high", "major": "high",
              "medium": "medium", "moderate": "medium", "low": "low", "minor": "low", "nit": "low", "info": "low"}
VERDICTS = {"MERGE-READY": "MERGE-READY", "APPROVE": "MERGE-READY", "APPROVED": "MERGE-READY",
            "NEEDS-FIXES": "NEEDS-FIXES", "REQUEST-CHANGES": "NEEDS-FIXES", "CHANGES-REQUESTED": "NEEDS-FIXES"}
ANCHOR_SLACK = 25       # lines either side of a defect's anchor that still count as pointing at it


def extract_json(text):
    """The last JSON object in a reply: a fenced ```json block, else the last balanced {...}."""
    for block in reversed(re.findall(r"```(?:json)?\s*\n(.*?)```", text or "", re.S)):
        try:
            value = json.loads(block)
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    text = text or ""
    for start in reversed([m.start() for m in re.finditer(r"\{", text)]):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict) and ("verdict" in value or "answers" in value):
            return value
    return None


# ---- track A ---------------------------------------------------------------------------------

def score_track_a(checks, tamper):
    """Weighted fraction of hidden cases; halved when the repo's own tests regress; 0 on tampering."""
    hidden = [c for c in checks if c["kind"] == "hidden"]
    regression_ok = all(c["passed"] for c in checks if c["kind"] == "regression")
    weight = sum(c["weight"] for c in hidden)
    raw = sum(c["weight"] * c["fraction"] for c in hidden) / weight if weight else 0.0
    score = 0.0 if tamper else raw * (1.0 if regression_ok else 0.5)
    solved = bool(hidden) and not tamper and regression_ok and all(c["passed"] for c in hidden)
    return {"score": round(score, 4), "solved": solved,
            "components": {"hidden_fraction": round(raw, 4), "regression_ok": regression_ok, "tamper": bool(tamper)}}


# ---- track C ---------------------------------------------------------------------------------

def normalize_review(review):
    """(verdict, findings) from the agent's review JSON; raises ValueError when it is unusable."""
    if not isinstance(review, dict):
        raise ValueError("review is not a JSON object")
    verdict = VERDICTS.get(re.sub(r"[\s_]+", "-", str(review.get("verdict", "")).strip().upper()))
    if verdict is None:
        raise ValueError("verdict must be MERGE-READY or NEEDS-FIXES")
    findings = []
    for item in review.get("findings") or []:
        if not isinstance(item, dict):
            continue
        line = item.get("line")
        findings.append({
            "severity": SEVERITIES.get(str(item.get("severity", "")).strip().lower(), "medium"),
            "file": str(item.get("file") or ""),
            "line": line if type(line) is int else None,
            "summary": str(item.get("summary") or item.get("description") or ""),
        })
    return verdict, findings


def _anchor_hit(defect, finding):
    if finding["line"] is None or not finding["file"]:
        return False
    for anchor in defect["anchors"]:
        same_file = finding["file"].endswith(anchor["file"]) or anchor["file"].endswith(finding["file"].lstrip("./"))
        if same_file and anchor["start"] - ANCHOR_SLACK <= finding["line"] <= anchor["end"] + ANCHOR_SLACK:
            return True
    return False


def finding_matches(defect, finding):
    """Right place plus one of the defect's ideas, or every idea without a usable location.

    A bare file:line never matches, so listing every changed hunk earns nothing."""
    groups = [any(re.search(pattern, finding["summary"], re.I) for pattern in group) for group in defect["keywords"]]
    return (_anchor_hit(defect, finding) and any(groups)) or (len(groups) >= 2 and all(groups))


def match_findings(defects, findings):
    """Assign each finding to at most one defect and each defect to its first matching finding."""
    assigned = [None] * len(findings)
    for defect in defects:
        for index, finding in enumerate(findings):
            if assigned[index] is None and finding_matches(defect, finding):
                assigned[index] = defect["id"]
                break
    return assigned


def score_track_c(task, review, adjudications=None):
    """adjudications: {finding index: 'valid' | 'false_alarm'} from a human pass over unmatched findings."""
    adjudications = adjudications or {}
    defects = task.get("defects", [])
    empty = {"verdict": None, "verdict_correct": False, "recall": 0.0 if defects else None, "false_alarms": 0,
             "matched": [], "findings": [], "usable": False}
    try:
        verdict, findings = normalize_review(review)
    except ValueError as problem:
        return {"score": 0.0, "solved": False, "components": {**empty, "error": str(problem)}}
    assigned = match_findings(defects, findings)
    for index, finding in enumerate(findings):
        finding["matched_defect"] = assigned[index]
    false_alarms = sum(
        1 for index, finding in enumerate(findings)
        if assigned[index] is None and finding["severity"] in ("blocker", "high")
        and adjudications.get(index) != "valid"
    )
    verdict_correct = verdict == task["expected_verdict"]
    if defects:
        weight = sum(d["weight"] for d in defects)
        recall = sum(d["weight"] for d in defects if d["id"] in assigned) / weight
        score = min(1.0, max(0.0, 0.4 * verdict_correct + 0.6 * recall - 0.1 * min(false_alarms, 3)))
    else:
        recall = None
        score = 0.0 if not verdict_correct else (0.5 if false_alarms else 1.0)
    return {"score": round(score, 4), "solved": score >= 0.999,
            "components": {"verdict": verdict, "verdict_correct": verdict_correct,
                           "recall": None if recall is None else round(recall, 4), "false_alarms": false_alarms,
                           "matched": sorted({a for a in assigned if a}), "findings": findings, "usable": True}}


# ---- track D ---------------------------------------------------------------------------------

def score_track_d(task, answers):
    """Probabilities: Brier skill against the recorded outcome, 1 - (p - outcome)^2 / 0.25 per question.
    0.5 scores 0, a confident miss scores -3, so stating a probability you do not hold never pays.
    Numbers: 1 inside the relative tolerance, else 0. The task score is the mean, floored at 0."""
    values = answers.get("answers", answers) if isinstance(answers, dict) else {}
    per_question = {}
    for question in task["questions"]:
        given = values.get(question["id"]) if isinstance(values, dict) else None
        valid = type(given) in (int, float) and math.isfinite(given)
        if question["type"] == "probability":
            p = min(1.0, max(0.0, float(given))) if valid else 0.5
            per_question[question["id"]] = 1.0 - (p - float(question["answer"])) ** 2 / 0.25
        else:
            truth, tolerance = float(question["answer"]), float(question.get("tolerance_rel", 0.05))
            per_question[question["id"]] = float(valid and abs(given - truth) <= tolerance * abs(truth))
    score = max(0.0, statistics.fmean(per_question.values()))
    return {"score": round(score, 4), "solved": score >= 0.999,
            "components": {"per_question": {k: round(v, 4) for k, v in per_question.items()},
                           "answered": sum(1 for q in task["questions"]
                                           if isinstance(values, dict) and q["id"] in values)}}


# ---- track B ---------------------------------------------------------------------------------

def metric_delta(base, cand, higher_is_better):
    """(gain, noise band, class) for one paired metric. Gain is positive when the candidate is better."""
    if len(base) < MIN_REPEATS or len(cand) < MIN_REPEATS:
        return None, None, "too-few-repeats"
    b, c = statistics.median(base), statistics.median(cand)
    spread = max((max(base) - min(base)) / b, (max(cand) - min(cand)) / c, NOISE_FLOOR)
    gain = (c / b - 1.0) if higher_is_better else (b / c - 1.0)
    return gain, spread, ("faster" if gain > spread else "slower" if gain < -spread else "within-noise")


def score_track_b(task, results):
    """Correctness gates first; speed only counts beyond the measured noise band.

    0 a gate failed or is missing / 0.25 correct but slower / 0.5 correct, within noise or too few
    repeats / up to 1.0 faster, scaled by the task's full_credit_gain. Guards cap the result."""
    gpu = task["gpu"]
    gates = results.get("gates", {})
    failed = [name for name in gpu["gates"]
              if gates.get(name) is not True and not (gates.get(name) == "near_tie" and name in gpu.get("near_tie_ok", []))]
    components = {"failed_gates": failed, "metrics": {}}
    if failed:
        return {"score": 0.0, "solved": False, "components": components}
    measured = {m["name"]: m for m in results.get("metrics", [])}
    total, weight_sum = 0.0, 0.0
    for spec in gpu["metrics"]:
        got = measured.get(spec["name"])
        gain, band, kind = (None, None, "missing") if got is None else metric_delta(
            got["base"], got["cand"], spec.get("higher_is_better", True))
        if kind == "faster":
            value = 0.5 + 0.5 * min(1.0, gain / spec["full_credit_gain"])
        else:
            value = {"slower": 0.25, "within-noise": 0.5, "too-few-repeats": 0.5, "missing": 0.0}[kind]
        components["metrics"][spec["name"]] = {"gain": None if gain is None else round(gain, 4),
                                               "noise_band": None if band is None else round(band, 4), "class": kind}
        total += spec.get("weight", 1.0) * value
        weight_sum += spec.get("weight", 1.0)
    score = total / weight_sum
    # Guards are metrics the unit must not hurt (the other load levels): a guard measured slower caps
    # the task at 0.25, an unmeasured guard caps it at 0.5.
    components["guards"] = {}
    for spec in gpu.get("guards", []):
        got = measured.get(spec["name"])
        kind = "missing" if got is None else metric_delta(got["base"], got["cand"], spec.get("higher_is_better", True))[2]
        components["guards"][spec["name"]] = kind
        if kind == "slower":
            score = min(score, 0.25)
        elif kind in ("missing", "too-few-repeats"):
            score = min(score, 0.5)
    classes = [m["class"] for m in components["metrics"].values()]
    guards_ok = all(kind in ("faster", "within-noise") for kind in components["guards"].values())
    solved = "faster" in classes and not {"slower", "missing"} & set(classes) and guards_ok
    return {"score": round(score, 4), "solved": solved, "components": components}


# ---- comparison table ------------------------------------------------------------------------

def summarize(rows, min_runs=MIN_RUNS):
    """rows: dicts with agent, track, task_id, score, solved. Returns one summary per (agent, track).

    A task counts once it has min_runs runs; the track score is the mean of per-task means, and its
    spread is the standard error across tasks (plus the mean within-task standard deviation)."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["agent"], row["track"]), {}).setdefault(row["task_id"], []).append(row)
    summaries = []
    for (agent, track), tasks in sorted(grouped.items()):
        counted = {task: runs for task, runs in tasks.items() if len(runs) >= min_runs}
        used = counted or tasks
        means = [statistics.fmean(r["score"] for r in runs) for runs in used.values()]
        within = [statistics.stdev(r["score"] for r in runs) for runs in used.values() if len(runs) > 1]
        summaries.append({
            "agent": agent, "track": track, "runs": sum(len(r) for r in tasks.values()),
            "tasks": len(tasks), "tasks_counted": len(counted), "provisional": len(counted) < len(tasks),
            "mean": statistics.fmean(means),
            "se": statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else None,
            "run_sd": statistics.fmean(within) if within else None,
            "min": min(means), "max": max(means),
            "solve_rate": statistics.fmean(float(r["solved"]) for runs in used.values() for r in runs),
        })
    return summaries


def rank_bands(summaries):
    """Letters per track: agents share a band unless the leader of the band beats them by more than
    twice the combined standard error. Provisional rows and rows without a spread get no band."""
    bands = {}
    for track in sorted({s["track"] for s in summaries}):
        ranked = sorted((s for s in summaries if s["track"] == track and not s["provisional"] and s["se"] is not None),
                        key=lambda s: -s["mean"])
        letter, leader = "A", None
        for entry in ranked:
            if leader is not None and leader["mean"] - entry["mean"] > 2 * math.hypot(leader["se"], entry["se"]):
                letter, leader = chr(ord(letter) + 1), entry
            leader = leader or entry
            bands[(entry["agent"], track)] = letter
    return bands
