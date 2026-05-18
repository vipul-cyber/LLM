import json
import os
import subprocess
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

# Restrict the agent to this folder (change it!)
WORKSPACE_ROOT = os.path.abspath(os.getenv("AGENT_WORKSPACE", r"C:\Users\vipul\agent-workspace"))
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "20"))

SYSTEM_PROMPT = f"""You are a local automation agent running on Windows.
You MUST follow these rules:
- You may only access files under WORKSPACE_ROOT: {WORKSPACE_ROOT}
- Prefer using tools. If you need shell, use run_powershell.
- Before running any shell command, ask for approval by calling request_approval with the exact command.
- Never exfiltrate secrets. If you see keys, redact them.
- Be concise and goal-oriented.
When you are done, respond with a final answer and stop.
"""

# ---------------- Tools ----------------

def _safe_path(path: str) -> str:
    ap = os.path.abspath(os.path.join(WORKSPACE_ROOT, path))
    if not ap.startswith(WORKSPACE_ROOT):
        raise ValueError("Path is outside workspace root.")
    return ap

def tool_list_dir(path: str = ".") -> Dict[str, Any]:
    ap = _safe_path(path)
    entries = []
    for name in os.listdir(ap):
        p = os.path.join(ap, name)
        entries.append({"name": name, "is_dir": os.path.isdir(p)})
    return {"path": ap, "entries": entries}

def tool_read_file(path: str, max_chars: int = 8000) -> Dict[str, Any]:
    ap = _safe_path(path)
    with open(ap, "r", encoding="utf-8", errors="replace") as f:
        data = f.read(max_chars)
    return {"path": ap, "content": data, "truncated": os.path.getsize(ap) > len(data)}

def tool_request_approval(command: str) -> Dict[str, Any]:
    # In a real app you'd prompt the user. For this starter, we just return a request.
    return {"needs_user_approval": True, "command": command}

def tool_run_powershell(command: str, timeout_s: int = 30) -> Dict[str, Any]:
    # Only call this AFTER user approval in your UI/CLI flow.
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        cwd=WORKSPACE_ROOT,
    )
    return {
        "command": command,
        "exit_code": completed.returncode,
        "stdout": completed.stdout[-8000:],
        "stderr": completed.stderr[-8000:],
    }

TOOLS = {
    "list_dir": tool_list_dir,
    "read_file": tool_read_file,
    "request_approval": tool_request_approval,
    "run_powershell": tool_run_powershell,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files/folders under the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file under the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_approval",
            "description": "Ask the user for approval before running a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_powershell",
            "description": "Run a PowerShell command in the workspace root (only after approval).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]

# ---------------- Ollama (OpenAI-compatible-ish chat) ----------------
# We'll use Ollama's /v1/chat/completions which supports tools on recent versions.

class ChatMsg(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    name: Optional[str] = None

def ollama_chat(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "temperature": 0.2,
    }
    with httpx.Client(timeout=60) as client:
        r = client.post(f"{OLLAMA_URL}/v1/chat/completions", json=payload)
        r.raise_for_status()
        return r.json()

def run_agent(goal: str):
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": goal},
    ]

    for step in range(MAX_STEPS):
        resp = ollama_chat(messages)
        msg = resp["choices"][0]["message"]

        # If the model is asking to call tools
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            messages.append(msg)  # assistant message containing tool_calls

            for tc in tool_calls:
                fn = tc["function"]["name"]
                args = json.loads(tc["function"].get("arguments") or "{}")

                result = TOOLS[fn](**args)
                # If approval requested, stop and ask the user in CLI
                if fn == "request_approval":
                    print("\nAPPROVAL REQUIRED:")
                    print(result["command"])
                    ok = input("Run it? (y/n): ").strip().lower() == "y"
                    if not ok:
                        tool_out = {"approved": False, "reason": "User denied."}
                    else:
                        tool_out = {"approved": True}
                    messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(tool_out)}
                    )
                    if ok:
                        # Run the command now
                        runres = tool_run_powershell(result["command"])
                        messages.append(
                            {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(runres)}
                        )
                    continue

                messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)}
                )

            continue

        # Otherwise it's a final / normal assistant response
        text = msg.get("content") or ""
        print(text)
        return

    print("Stopped: reached max steps.")

if __name__ == "__main__":
    print(f"Workspace root: {WORKSPACE_ROOT}")
    goal = input("Goal: ").strip()
    run_agent(goal)