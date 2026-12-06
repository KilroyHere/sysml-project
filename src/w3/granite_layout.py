"""Build Granite admission layouts with the running vLLM tokenizer and archived first turns."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import urllib.request

from granite_final_prompt import system_prompt


MODEL = "ibm-granite/granite-4.2-8b"


def post(path, **payload):
    request = urllib.request.Request("http://127.0.0.1:9120/" + path,
                                     data=json.dumps(dict(model=MODEL, **payload)).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def smoke():
    name = "list_tables"
    result = post("v1/chat/completions", messages=[dict(role="user", content="Call list_tables now.")],
                  tools=[dict(type="function", function=dict(name=name, parameters=dict(type="object", properties={})))],
                  tool_choice="auto", temperature=0, max_tokens=128, chat_template_kwargs={"enable_thinking": False})
    call, = result["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == name and json.loads(call["function"]["arguments"]) == {}, result
    print("Granite structured tool call OK", flush=True)


def build(trace, output):
    keys = {}
    layouts = {}
    trie = {}
    for file in trace.glob("agents-*.jsonl"):
        with file.open("rb") as stream:
            for line in stream:
                if b'"event":"fewshot_selection"' in line[:210]:
                    e = json.loads(line)
                    keys[e["task_id"]] = "|".join([e["tenant"].split("_")[0], *e["presented"]])
                elif b'"event":"model_request"' in line[:210]:
                    e = json.loads(line)
                    if e["turn"] != 1 or keys[e["task_id"]] in layouts:
                        continue
                    messages = e["messages_added"]
                    assert messages[0]["role"] == "system"
                    messages[0]["content"] = system_prompt(messages[0]["content"])
                    assert messages[-1]["role"] == "user"
                    options = dict(tools=e["options"]["tools"], chat_template_kwargs={"enable_thinking": False})
                    # Keep the same last-user position as a real request. Granite
                    # renders historical assistant turns differently after the last user.
                    probe = [*messages[:-1], dict(role="user", content="~Prefix boundary probe")]
                    prefix = post("tokenize", messages=probe, add_generation_prompt=True, **options)["tokens"]
                    live = post("tokenize", messages=messages, add_generation_prompt=True, **options)["tokens"]
                    common = next((i for i, (a,b) in enumerate(zip(prefix, live)) if a != b), min(len(prefix), len(live)))
                    if len(prefix) - common > 32 or messages[-1]["content"].startswith("~"):
                        raise ValueError((keys[e["task_id"]], len(prefix), common))
                    n = common // 16 * 16
                    assert n > 0
                    blocks = []
                    parent = 0
                    for off in range(0, n, 16):
                        parent = trie.setdefault((parent, tuple(live[off:off+16])), len(trie)+1)
                        blocks.append(parent)
                    layouts[keys[e["task_id"]]] = dict(blocks=blocks, digest=hashlib.sha256(array("I",live[:n]).tobytes()).hexdigest())
    assert len(keys) == 1000 and set(keys.values()) == set(layouts)
    output.write_text(json.dumps(dict(block_tokens=16, layouts=layouts)))
    print(f"Built {len(layouts)} Granite prefix layouts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trace:
        build(args.trace,args.output)
    else:
        smoke()
