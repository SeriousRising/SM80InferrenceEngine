"""Agent adapters: a config file maps an agent name to a command or an OpenAI-compatible endpoint.

Keys never live in the file. Command adapters inherit the caller's environment; the endpoint
adapter reads the variable named by `api_key_env` when the run starts.
"""

import fnmatch
import json
import os
import re
import signal
import subprocess
import time
from urllib import error, request

KINDS = ("command", "openai-chat")
COMMON = {"kind", "model", "effort", "sampling", "tracks", "expected_models", "helper_models",
          "fallback_patterns", "notes"}
FIELDS = {
    "command": COMMON | {"command", "prompt_via", "transcript_format", "env_required"},
    "openai-chat": COMMON | {"base_url", "api_key_env", "max_prompt_chars", "extra_body"},
}
TRANSCRIPTS = ("claude-stream-json", "jsonl", "text")
SECRET_VALUE = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|Bearer\s+\S{16,}|eyJ[A-Za-z0-9_-]{20,}|hvs\.[A-Za-z0-9]{16,})")
SECRET_KEY = re.compile(r"(api[_-]?key|token|secret|password|authorization)$", re.I)
# Review transcripts say "falls back to the Triton kernel" all the time, so only model-level phrases count.
DEFAULT_FALLBACK = [r"(?i)model[_ -]?fallback", r"(?i)fallback[_ -]?model",
                    r"(?i)fall(?:ing|s|en)?[ -]?back to (?:the )?(?:model\b|claude|opus|sonnet|haiku|gpt)"]


class ConfigError(Exception):
    pass


def _reject_secrets(value, path):
    if isinstance(value, dict):
        for key, item in value.items():
            if SECRET_KEY.search(key) and isinstance(item, str) and item:
                raise ConfigError(f"{path}.{key}: keys do not belong in the config; name an environment variable with api_key_env")
            _reject_secrets(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_secrets(item, f"{path}[{index}]")
    elif isinstance(value, str) and SECRET_VALUE.search(value):
        raise ConfigError(f"{path}: looks like a credential; adapters read keys from the environment at run time")


def parse_config(text):
    try:
        config = json.loads(text)
    except json.JSONDecodeError as problem:
        raise ConfigError(f"agents config is not JSON: {problem}") from None
    agents = config.get("agents") if isinstance(config, dict) else None
    if not isinstance(agents, dict) or not agents:
        raise ConfigError("agents config needs a non-empty 'agents' object")
    _reject_secrets(config, "config")
    for name, agent in agents.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ConfigError(f"agent name {name!r}: use letters, digits, dot, dash, underscore")
        kind = agent.get("kind")
        if kind not in KINDS:
            raise ConfigError(f"{name}: kind must be one of {KINDS}")
        unknown = sorted(set(agent) - FIELDS[kind])
        if unknown:
            raise ConfigError(f"{name}: unknown fields {unknown}")
        if not isinstance(agent.get("model"), str) or not agent["model"]:
            raise ConfigError(f"{name}: model is required (the id recorded with every run)")
        if not set(agent.get("tracks", "ABCD")) <= set("ABCD"):
            raise ConfigError(f"{name}: tracks must be drawn from A, B, C, D")
        if kind == "command":
            command = agent.get("command")
            if not (isinstance(command, list) and command and all(isinstance(part, str) for part in command)):
                raise ConfigError(f"{name}: command must be a non-empty list of strings")
            if agent.get("prompt_via", "stdin") not in ("stdin", "arg", "file"):
                raise ConfigError(f"{name}: prompt_via must be stdin, arg or file")
            if agent.get("prompt_via") == "arg" and not any("{prompt}" in part for part in command):
                raise ConfigError(f"{name}: prompt_via arg needs a {{prompt}} placeholder")
            if agent.get("transcript_format", "text") not in TRANSCRIPTS:
                raise ConfigError(f"{name}: transcript_format must be one of {TRANSCRIPTS}")
        else:
            if not str(agent.get("base_url", "")).startswith(("http://", "https://")):
                raise ConfigError(f"{name}: base_url must be an http(s) URL")
            if not set(agent.get("tracks", "CD")) <= set("CD"):
                raise ConfigError(f"{name}: a chat endpoint cannot edit files; tracks must be C and/or D")
    return agents


def load_config(path):
    with open(path) as handle:
        return parse_config(handle.read())


def build_command(agent, prompt, prompt_file, workspace):
    values = {"model": agent["model"], "effort": agent.get("effort", ""), "prompt": prompt,
              "prompt_file": str(prompt_file), "workspace": str(workspace)}
    command = []
    for part in agent["command"]:  # plain replacement: commands may contain other braces (JSON, shell)
        for key, value in values.items():
            part = part.replace("{" + key + "}", value)
        command.append(part)
    return command


def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _json_objects(text):
    text = text.strip()
    try:
        return [json.loads(text)]
    except ValueError:
        objects = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    objects.append(json.loads(line))
                except ValueError:
                    pass
        return objects


def parse_transcript(text, fmt):
    """Models seen, token counts and cost, as far as the transcript reports them (None = not reported)."""
    usage = {"models": [], "tokens_in": None, "tokens_out": None, "cost_usd": None, "final_text": None}
    if fmt == "text":
        usage["final_text"] = text
        return usage
    objects = _json_objects(text)
    models = []
    for item in (node for top in objects for node in _walk(top)):
        for key in ("model", "model_id", "modelId"):
            if isinstance(item.get(key), str) and item[key] and item[key] not in models:
                models.append(item[key])
        if isinstance(item.get("modelUsage"), dict):
            models.extend(m for m in item["modelUsage"] if m not in models)
    usage["models"] = [m for m in models if m != "<synthetic>"]
    final = next((o for o in reversed(objects) if isinstance(o, dict) and (o.get("type") == "result" or "usage" in o)), None)
    if final:
        counts = final.get("usage") or {}
        tokens_in = [counts.get(k) for k in ("input_tokens", "prompt_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")]
        if any(isinstance(v, int) for v in tokens_in[:2]):
            usage["tokens_in"] = sum(v for v in tokens_in if isinstance(v, int))
        out = counts.get("output_tokens", counts.get("completion_tokens"))
        usage["tokens_out"] = out if isinstance(out, int) else None
        cost = final.get("total_cost_usd", final.get("cost_usd"))
        usage["cost_usd"] = float(cost) if isinstance(cost, (int, float)) else None
        if isinstance(final.get("result"), str):
            usage["final_text"] = final["result"]
    return usage


def fallback_status(agent, models, text):
    """(1/0/None, detail): 1 when a model outside expected_models/helper_models answered, None when the
    provider reported no model id, so a fallback cannot be ruled out."""
    hits = [p for p in agent.get("fallback_patterns", DEFAULT_FALLBACK) if re.search(p, text)]
    expected = agent.get("expected_models") or [agent["model"], agent["model"] + "*"]
    helpers = agent.get("helper_models", [])
    foreign = [m for m in models
               if not any(fnmatch.fnmatch(m, p) for p in expected) and not any(fnmatch.fnmatch(m, p) for p in helpers)]
    note = "possible fallback mention in the transcript (check by hand)" if hits else ""
    if foreign:
        return 1, "; ".join(filter(None, ["other models answered: " + ", ".join(foreign), note]))
    return (0, note) if models else (None, "; ".join(filter(None, ["no model id in the transcript", note])))


def run_command(agent, prompt, workspace, out_dir, budget_seconds, extra_env=None):
    prompt_file = out_dir / "prompt.md"
    prompt_file.write_text(prompt)
    missing = [name for name in agent.get("env_required", []) if not os.environ.get(name)]
    if missing:
        raise ConfigError(f"environment variables not set: {missing}")
    command = build_command(agent, prompt, prompt_file, workspace)
    # The ceiling keeps the agent's own git commands inside its checkout even if it deletes .git:
    # the workspace sits inside the main repository.
    env = {**os.environ, "KAE_WORKSPACE": str(workspace), "KAE_BUDGET_SECONDS": str(int(budget_seconds)),
           "GIT_CEILING_DIRECTORIES": str(workspace.resolve().parent), **(extra_env or {})}
    started = time.monotonic()
    timed_out = False
    with open(out_dir / "transcript.out", "wb") as stdout, open(out_dir / "transcript.err", "wb") as stderr:
        process = subprocess.Popen(
            command, cwd=workspace, env=env, stdout=stdout, stderr=stderr, start_new_session=True,
            stdin=subprocess.PIPE if agent.get("prompt_via", "stdin") == "stdin" else subprocess.DEVNULL,
        )
        try:
            process.communicate(prompt.encode() if process.stdin else None, timeout=budget_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            for sig in (signal.SIGTERM, signal.SIGKILL):  # the whole session: agents spawn helpers
                try:
                    os.killpg(process.pid, sig)
                    process.wait(timeout=15)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
    text = (out_dir / "transcript.out").read_text(errors="replace")
    errors = (out_dir / "transcript.err").read_text(errors="replace")
    usage = parse_transcript(text, agent.get("transcript_format", "text"))
    fallback, detail = fallback_status(agent, usage["models"], text + errors)
    return {**usage, "wall_seconds": time.monotonic() - started, "timed_out": timed_out,
            "exit_code": process.returncode, "fallback": fallback, "fallback_detail": detail,
            "command": [part if part != prompt else "<prompt>" for part in command]}


def run_chat(agent, prompt, out_dir, budget_seconds):
    """One request to /chat/completions. The reply is the transcript; the runner extracts its JSON block."""
    limit = agent.get("max_prompt_chars", 400_000)
    body = {"model": agent["model"], "messages": [{"role": "user", "content": prompt[:limit]}],
            **agent.get("sampling", {}), **agent.get("extra_body", {})}
    headers = {"content-type": "application/json"}
    key_name = agent.get("api_key_env")
    if key_name:
        if not os.environ.get(key_name):
            raise ConfigError(f"environment variable {key_name} is not set")
        headers["authorization"] = "Bearer " + os.environ[key_name]
    started = time.monotonic()
    result = {"models": [], "tokens_in": None, "tokens_out": None, "cost_usd": None, "final_text": "",
              "timed_out": False, "exit_code": 0, "command": ["POST", agent["base_url"].rstrip("/") + "/chat/completions"]}
    try:
        call = request.Request(result["command"][1], json.dumps(body).encode(), headers)
        reply = json.load(request.urlopen(call, timeout=budget_seconds))
        (out_dir / "transcript.out").write_text(json.dumps(reply, indent=1))
        result["final_text"] = reply["choices"][0]["message"].get("content") or ""
        result["models"] = [reply["model"]] if reply.get("model") else []
        counts = reply.get("usage") or {}
        result["tokens_in"], result["tokens_out"] = counts.get("prompt_tokens"), counts.get("completion_tokens")
    except TimeoutError:
        result["timed_out"], result["exit_code"] = True, 124
    except (error.URLError, OSError, KeyError, IndexError, ValueError) as problem:
        result["exit_code"] = 1
        result["timed_out"] = "timed out" in str(problem)
        (out_dir / "transcript.err").write_text(f"{type(problem).__name__}: {problem}\n")
    result["wall_seconds"] = time.monotonic() - started
    result["fallback"], result["fallback_detail"] = fallback_status(agent, result["models"], "")
    if len(prompt) > limit:
        result["fallback_detail"] = (result["fallback_detail"] + "; prompt truncated to max_prompt_chars").strip("; ")
    return result
