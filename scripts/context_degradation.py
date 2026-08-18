"""Foundation test for the EI-for-coding thesis: does a filling context window
degrade coding, even when the extra context is irrelevant?

If yes, then holding real context in weights (EI) and keeping the prompt tiny keeps
the model at its short-context peak for the whole task, which is the entire value
proposition for agentic work. We measure pass@1 on a fixed harder problem set while
prepending increasing amounts of irrelevant Python as filler context.

    python scripts/context_degradation.py --lengths 0,4000,12000,24000
"""
import argparse
import json
import re
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROBLEMS = [
    ("def valid_parentheses(s):\n    \"\"\"Return True if brackets ()[]{} in s are balanced.\"\"\"\n",
     "assert valid_parentheses('([]{})') and not valid_parentheses('([)]')"),
    ("def lcs(a, b):\n    \"\"\"Length of the longest common subsequence of strings a and b.\"\"\"\n",
     "assert lcs('abcde','ace')==3"),
    ("def merge_intervals(iv):\n    \"\"\"Merge overlapping [start,end] intervals; return sorted merged list.\"\"\"\n",
     "assert merge_intervals([[1,3],[2,6],[8,10]])==[[1,6],[8,10]]"),
    ("def binary_search(xs, t):\n    \"\"\"Return index of t in sorted xs, or -1.\"\"\"\n",
     "assert binary_search([1,3,5,7,9],7)==3 and binary_search([1,2],5)==-1"),
    ("def two_sum(xs, t):\n    \"\"\"Return indices i<j with xs[i]+xs[j]==t, or None.\"\"\"\n",
     "assert sorted(two_sum([2,7,11,15],9))==[0,1]"),
    ("def roman_to_int(s):\n    \"\"\"Convert a Roman numeral string to an integer.\"\"\"\n",
     "assert roman_to_int('XIV')==14 and roman_to_int('MCMXciv'.upper())==1994"),
    ("def count_islands(grid):\n    \"\"\"Count connected groups of 1s (4-directional) in a 2D 0/1 grid.\"\"\"\n",
     "assert count_islands([[1,1,0],[0,1,0],[0,0,1]])==2"),
    ("def rotate(xs, k):\n    \"\"\"Rotate list xs right by k (k may exceed len).\"\"\"\n",
     "assert rotate([1,2,3,4,5],2)==[4,5,1,2,3]"),
    ("def is_prime(n):\n    \"\"\"Return True if n is prime.\"\"\"\n",
     "assert is_prime(97) and not is_prime(1) and not is_prime(91)"),
    ("def edit_distance(a, b):\n    \"\"\"Levenshtein distance between a and b.\"\"\"\n",
     "assert edit_distance('kitten','sitting')==3"),
    ("def top_k_frequent(xs, k):\n    \"\"\"Return the k most frequent elements of xs.\"\"\"\n",
     "assert sorted(top_k_frequent([1,1,1,2,2,3],2))==[1,2]"),
    ("def spiral(m):\n    \"\"\"Return elements of matrix m in spiral order.\"\"\"\n",
     "assert spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]"),
]

FILLER_UNIT = (
    "class Widget:\n    def __init__(self, name, size):\n        self.name = name\n        self.size = size\n"
    "    def render(self):\n        return f'{self.name}:{self.size}'\n\n"
    "def unrelated_helper(values):\n    total = 0\n    for v in values:\n        total += v * 2\n    return total\n\n"
)


class _TO(Exception):
    pass


def _alarm(s, f):
    raise _TO()


def passes(code, test):
    ns = {}
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(3)
    try:
        exec(code, ns); exec(test, ns); return True
    except Exception:
        return False
    finally:
        signal.alarm(0)


def extract(text, header):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    body = m.group(1) if m else text
    return body if body.strip().startswith("def ") else header + body


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="0,4000,12000,24000")
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]

    name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()

    filler_ids = tok(FILLER_UNIT * 400, return_tensors="pt").input_ids[0]

    @torch.no_grad()
    def solve(header, n_filler):
        ctx = ""
        if n_filler > 0:
            ctx = tok.decode(filler_ids[:n_filler]) + "\n\n# End of unrelated files.\n\n"
        msgs = [{"role": "system", "content": "You are a Python expert. Return only the complete function in a code block."},
                {"role": "user", "content": ctx + "Complete this function:\n\n" + header}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        out = model.generate(ids, max_new_tokens=230, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), ids.shape[1]

    curve = []
    for L in lengths:
        passed, ptoks = 0, 0
        for header, test in PROBLEMS:
            out, nt = solve(header, L); ptoks = nt
            passed += passes(extract(out, header), test)
        curve.append({"filler_tokens": L, "prompt_tokens": ptoks,
                      "pass_at_1": round(passed / len(PROBLEMS), 3), "passed": passed})
        print(f"  context ~{ptoks:6d} tok -> pass@1 {passed}/{len(PROBLEMS)} = {passed/len(PROBLEMS):.2f}", flush=True)

    print("\n=== CONTEXT DEGRADATION ===")
    print(json.dumps({"n_problems": len(PROBLEMS), "curve": curve}, indent=2))
    p0 = curve[0]["pass_at_1"]; pL = curve[-1]["pass_at_1"]
    print(f"pass@1 at empty context {p0:.2f} -> at ~{curve[-1]['prompt_tokens']} tokens {pL:.2f}  "
          f"(drop {p0-pL:+.2f}). EI keeps the prompt tiny, so it stays near the {p0:.2f} peak.")
    Path("reports").mkdir(exist_ok=True)
    json.dump({"curve": curve}, open("reports/context_degradation.json", "w"), indent=2)
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
