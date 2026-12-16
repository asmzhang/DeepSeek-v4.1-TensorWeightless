#!/usr/bin/env python3
"""IP-569 Stage 2 quality gate for MoE pruning arms (ADAPT_BYPASS / EXPERT_TOPP).

Six checks against 127.0.0.1:8000: arithmetic without thinking, strict JSON, a Python function,
a required tool call, 32K needle recall, and one thinking question with a corruption check.
"""
import argparse
import json
import os
import re
import urllib.request

URL = os.environ.get("ENGINE_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("MODEL_NAME", "DeepSeek-V4.1-Flash-1214")


def call(messages, *, max_tokens=256, temperature=0.0, thinking=False, alpha=1.0, tools=None, tool_choice=None):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "glp_alpha": alpha,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body["tools"] = tools
    if tool_choice:
        body["tool_choice"] = tool_choice
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks = []

    # 1. Exact modular arithmetic
    r = call([{"role": "user", "content": "Compute (17^3 + 29 * 41) mod 97. Reply with ONLY the integer."}])
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    # 17^3 = 4913; 29*41 = 1189; sum = 6102; 6102 mod 97 = 88
    checks.append({"name": "math_mod97", "pass": "88" in txt, "got": txt[:80]})

    # 2. Exact JSON output
    r = call([{"role": "user", "content": 'Return ONLY valid minified JSON with keys "sum" (integer 13+29) and "parity" ("even" or "odd").'}])
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    ok_json = False
    try:
        obj = json.loads(m.group(0)) if m else {}
        ok_json = obj.get("sum") == 42 and obj.get("parity") == "even"
    except Exception:
        pass
    checks.append({"name": "exact_json", "pass": ok_json, "got": txt[:120]})

    # 3. Python algorithm correctness
    r = call([{"role": "user", "content": "Write ONLY a Python function `def fib_sum(n):` returning the sum of the first n Fibonacci numbers where fib(1)=1, fib(2)=1, fib(3)=2. No markdown fences."}], max_tokens=200)
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", txt, flags=re.S)
    ok_code = False
    try:
        ns = {}
        exec(code, ns)
        ok_code = (ns["fib_sum"](1) == 1 and ns["fib_sum"](5) == 12 and ns["fib_sum"](8) == 54)
    except Exception as e:
        txt = f"{e}: {txt[:80]}"
    checks.append({"name": "python_fib_sum", "pass": ok_code, "got": txt[:120]})

    # 4. Native tool call
    tools = [{
        "type": "function",
        "function": {
            "name": "get_gpu_metrics",
            "description": "Fetch GPU temperature and memory for a cluster node.",
            "parameters": {
                "type": "object",
                "properties": {"node": {"type": "string"}, "metric": {"type": "string", "enum": ["temp", "vram"]}},
                "required": ["node", "metric"],
            },
        },
    }]
    r = call(
        [{"role": "user", "content": "Check the GPU temperature on gpu-node-1."}],
        tools=tools,
        tool_choice="required",
        max_tokens=128,
    )
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    ok_tool = False
    if tcs:
        fn = tcs[0].get("function") or {}
        try:
            a = json.loads(fn.get("arguments") or "{}")
            ok_tool = fn.get("name") == "get_gpu_metrics" and "gpu-node-1" in str(a.get("node", "")).lower() and a.get("metric") == "temp"
        except Exception:
            pass
    checks.append({"name": "tool_call", "pass": ok_tool, "got": str(tcs)[:140]})

    # 5. 32K needle-in-a-haystack recall
    filler = "Routine telemetry frame recorded nominal thermal and voltage levels across all nodes.\n"
    haystack = (filler * 950) + "SECRET_NEEDLE_CODE: 739184.\n" + (filler * 950)
    r = call([{"role": "user", "content": haystack + "What is the SECRET_NEEDLE_CODE? Reply with ONLY the 6-digit number."}], max_tokens=32)
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    checks.append({"name": "niah_32k", "pass": "739184" in txt, "got": txt[:80]})

    # 6. No-corruption check on thinking-on reasoning
    r = call([{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Reply concisely."}], max_tokens=512, thinking=True)
    msg = r["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    bad_tok = "<｜begin▁of▁sentence｜>" in txt or "lossloss" in txt
    ok_think = (not bad_tok) and ("0.05" in txt or "5 cent" in txt.lower())
    checks.append({"name": "think_reasoning", "pass": ok_think, "got": txt[:120]})

    passed = sum(1 for c in checks if c["pass"])
    out = {"tag": args.tag, "passed": passed, "total": len(checks), "all_pass": passed == len(checks), "checks": checks}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
