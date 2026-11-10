#!/usr/bin/env python3
"""Run one prompt through an Agent Client Protocol agent (`zcode-acp server`, `kimi acp`) and exit.

    acp_agent.py --model ID [--set option=value ...] -- AGENT_COMMAND...

The prompt comes on stdin and the agent works in the current directory. Stdout is a JSONL transcript
for the `jsonl` adapter format. Some ACP agents take the model and the reasoning effort only as
session options, which their one-shot command lines cannot set.
"""

import argparse
import json
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="OPTION=VALUE")
    parser.add_argument("agent", nargs="+")
    args = parser.parse_args()
    wanted = dict(item.split("=", 1) for item in args.set)
    prompt = sys.stdin.read()
    agent = subprocess.Popen(args.agent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    sent = 0

    def emit(record):
        print(json.dumps(record), flush=True)

    def call(method, params):
        """Send a request and serve the agent's own requests until the reply arrives."""
        nonlocal sent
        sent += 1
        agent.stdin.write(json.dumps({"jsonrpc": "2.0", "id": sent, "method": method, "params": params}) + "\n")
        agent.stdin.flush()
        for line in agent.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("id") == sent and "method" not in message:
                if "error" in message:
                    emit({"type": "error", "method": method, "error": message["error"]})
                    raise SystemExit(f"{method} failed: {message['error']}")
                return message.get("result") or {}
            if message.get("method") == "session/request_permission":
                options = message["params"].get("options", [])
                allow = next((o for o in options if str(o.get("kind", "")).startswith("allow")), options[0] if options else {})
                reply = {"outcome": {"outcome": "selected", "optionId": allow.get("optionId")}}
                agent.stdin.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": reply}) + "\n")
            elif "id" in message and "method" in message:  # fs and terminal requests: not offered in initialize
                error = {"code": -32601, "message": "method not supported by this client"}
                agent.stdin.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": error}) + "\n")
            else:
                emit(message.get("params", message))
            agent.stdin.flush()
        raise SystemExit(f"agent exited during {method} (exit code {agent.wait()})")

    call("initialize", {"protocolVersion": 1, "clientInfo": {"name": "kae", "version": "1"},
                        "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}})
    session = call("session/new", {"cwd": os.getcwd(), "mcpServers": []})
    session_id = session["sessionId"]
    options = {option["id"]: option for option in session.get("configOptions") or []}
    applied = {}
    model_option = next((key for key, option in options.items() if key == "model" or option.get("category") == "model"), None)
    if model_option:
        wanted = {model_option: args.model, **wanted}
    else:
        call("session/set_model", {"sessionId": session_id, "modelId": args.model})
        applied["model"] = args.model
    for key, value in wanted.items():
        if key == "mode" and key not in options:
            call("session/set_mode", {"sessionId": session_id, "modeId": value})
            applied[key] = value
            continue
        if key not in options:
            raise SystemExit(f"agent has no option {key!r}; it offers {sorted(options)}")
        result = call("session/set_config_option", {"sessionId": session_id, "configId": key, "value": value})
        current = {o["id"]: o.get("currentValue") for o in result.get("configOptions") or []}
        if current.get(key, value) != value:
            raise SystemExit(f"option {key} stayed at {current[key]!r}, wanted {value!r}")
        applied[key] = value
    # "settings" and not "model": the harness reads every "model" key as a model that answered.
    emit({"type": "session", "settings": applied})
    result = call("session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt}]})
    counts = result.get("usage") or {}
    usage = {"input_tokens": counts.get("inputTokens"), "output_tokens": counts.get("outputTokens")}  # the harness's names
    emit({"type": "result", "model": args.model, "stopReason": result.get("stopReason"), "usage": usage})
    agent.stdin.close()
    try:
        agent.wait(timeout=20)
    except subprocess.TimeoutExpired:
        agent.kill()
    return 0 if result.get("stopReason") == "end_turn" else 1


if __name__ == "__main__":
    sys.exit(main())
