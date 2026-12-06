"""Windows Codex CLI driver. Remote CPU allocation supplies only the W3 MCP tools."""
import argparse
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path


def chat_messages(prompt, items, final):
    messages = [dict(role="system", content=prompt["system"]), dict(role="user", content=prompt["question"])]
    for item in items:
        if item["type"] == "agent_message":
            messages.append(dict(role="assistant", content=item["text"]))
        elif item["type"] == "mcp_tool_call":
            name = item["tool"]
            cid = item["id"]
            arguments = item["arguments"]
            call = dict(id=cid, type="function", function=dict(name=name, arguments=(
                arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False))))
            messages.append(dict(role="assistant", content="", tool_calls=[call]))
            result = item.get("result") or {}
            parts = result.get("content", [])
            content = "\n".join(part["text"] for part in parts if part.get("type") == "text")
            messages.append(dict(role="tool", tool_call_id=cid, content=content or str(item.get("error") or "")))
    if messages[-1]["role"] != "assistant" or messages[-1].get("content", "").strip() != final.strip():
        messages.append(dict(role="assistant", content=final))
    return messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--remote-dir", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--python", required=True, help="Remote Python with the SQL-agent dependencies")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--first-attempt", type=int, default=1)
    parser.add_argument("--manifest", default="teacher_public.jsonl")
    parser.add_argument("--only", nargs="+", help="Retry these preselected task IDs")
    args = parser.parse_args()
    out = args.dir.resolve()
    codex = Path(shutil.which("codex.cmd")).parent / "node_modules/@openai/codex/bin/codex.js"
    ssh = ["-d", "Ubuntu", "--exec", "ssh", "-T", "-S", args.socket, "-o", "BatchMode=yes", args.host]
    remote = [*ssh, "srun", "--overlap", "--jobid", args.job, "-N1", "-n1", "-c8",
              args.python, args.remote_dir + "/teacher_tools.py"]
    prompts = [json.loads(l) for l in (out / args.manifest).read_text(encoding="utf-8").splitlines()]
    if Counter(p.get("tenant") for p in prompts) != dict(tpcds_sf10=10, tpch_sf10=5, tpch_sf100=5):
        raise ValueError("The balanced 10/5/5 public manifest is required")

    def solve(pair):
        index, prompt = pair
        folder = out / prompt["qid"]
        folder.mkdir(exist_ok=True)
        if (folder / "verified.json").exists():
            return
        for n in range(args.first_attempt, args.first_attempt + args.attempts):
            attempt = folder / f"attempt-{n}"
            if (attempt / "grade.json").exists():
                continue
            attempt.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory() as work:
                system = Path(work) / "system.txt"
                system.write_text(prompt["system"], encoding="utf-8")
                mcp = [*remote, "serve", str(index), str(n)]
                command = ["node", str(codex), "exec", "--ignore-user-config", "--ephemeral", "--json",
                           "--skip-git-repo-check", "--disable", "shell_tool", "--disable", "plugins",
                           "-s", "read-only", "-m", args.model, "-C", work,
                           "-c", "model_reasoning_effort=\"high\"",
                           "-c", "web_search=\"disabled\"",
                           "-c", "model_instructions_file=" + json.dumps(str(system)),
                           "-c", "mcp_servers.w3.command=\"wsl.exe\"",
                           "-c", "mcp_servers.w3.args=" + json.dumps(mcp),
                           "-c", "mcp_servers.w3.required=true", "-c", "mcp_servers.w3.startup_timeout_sec=240",
                           "-c", "mcp_servers.w3.tool_timeout_sec=120",
                           "-o", str(attempt / "final.txt"), "-"]
                with (attempt / "events.jsonl").open("wb") as stdout, (attempt / "cli.log").open("wb") as stderr:
                    proc = subprocess.run(command, input=prompt["question"].encode(), stdout=stdout, stderr=stderr,
                                          cwd=work, timeout=1500)
            if proc.returncode:
                raise RuntimeError(f"{prompt['qid']} CLI failed, see {attempt}")
            events = [json.loads(l) for l in (attempt / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            items = [e["item"] for e in events if e["type"] == "item.completed"]
            calls = [i for i in items if i["type"] == "mcp_tool_call"]
            if not calls or any(i.get("server") != "w3" for i in calls):
                raise RuntimeError(f"{prompt['qid']} lacks the intended W3 tool trajectory")
            final = (attempt / "final.txt").read_text(encoding="utf-8").strip()
            result = subprocess.run(["wsl.exe", *remote, "grade"], input=json.dumps(dict(qid=prompt["qid"], final=final))+"\n",
                                    capture_output=True, encoding="utf-8", check=True, timeout=300)
            grade = json.loads(result.stdout)
            (attempt / "grade.json").write_text(json.dumps(grade), encoding="utf-8")
            print(prompt["qid"], "attempt", n, "correct", grade["correct"], flush=True)
            if grade["correct"]:
                record = dict(qid=prompt["qid"], tenant=prompt["tenant"], messages=chat_messages(prompt, items, final),
                              tools=[dict(type="function", function=s) for s in prompt["tools"]],
                              model=args.model, attempt=n, items=items, final=final, grade=grade)
                (folder / "verified.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
                return

    with ThreadPoolExecutor(args.workers) as pool:
        pending = ((i, p) for i, p in enumerate(prompts) if not args.only or p["qid"] in args.only)
        for _ in pool.map(solve, pending):
            pass
    verified = sorted(out.glob("teacher-*/verified.json"))
    if len(verified) == 20:
        (out / "verified_traces.jsonl").write_text("".join(p.read_text(encoding="utf-8")+"\n" for p in verified),
                                                  encoding="utf-8")
    print(f"Verified {len(verified)}/20", flush=True)


if __name__ == "__main__":
    main()
