"""Coding capability tax: Qwen2.5-3B-Instruct base vs EI adapter, pass@1.

EI is a user-fact memory, orthogonal to code generation; we already saw the adapter
mildly raises generic perplexity. This measures the effect on code directly with a
small self-contained HumanEval-style set (no dataset download): the model completes
each function, and we execute it against hidden asserts in a timed sandbox.

    python scripts/coding_eval.py --run runs_abstain/seed_E1/0 --seed 0
"""
import argparse
import re
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1
from engram.train import checkpoint

PROBLEMS = [
    ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
     "assert add(2,3)==5 and add(-1,1)==0"),
    ("def is_even(n):\n    \"\"\"Return True if n is even.\"\"\"\n",
     "assert is_even(4) and not is_even(7)"),
    ("def reverse_string(s):\n    \"\"\"Return the string s reversed.\"\"\"\n",
     "assert reverse_string('abc')=='cba'"),
    ("def factorial(n):\n    \"\"\"Return n! for n>=0.\"\"\"\n",
     "assert factorial(5)==120 and factorial(0)==1"),
    ("def max_of_list(xs):\n    \"\"\"Return the maximum element of a non-empty list.\"\"\"\n",
     "assert max_of_list([3,7,2])==7"),
    ("def count_vowels(s):\n    \"\"\"Return the number of vowels (aeiou) in s.\"\"\"\n",
     "assert count_vowels('hello')==2"),
    ("def fib(n):\n    \"\"\"Return the nth Fibonacci number, fib(0)=0, fib(1)=1.\"\"\"\n",
     "assert fib(10)==55 and fib(0)==0"),
    ("def is_palindrome(s):\n    \"\"\"Return True if s reads the same forwards and backwards.\"\"\"\n",
     "assert is_palindrome('racecar') and not is_palindrome('hello')"),
    ("def gcd(a, b):\n    \"\"\"Return the greatest common divisor of a and b.\"\"\"\n",
     "assert gcd(12,18)==6"),
    ("def flatten(xss):\n    \"\"\"Flatten a list of lists into a single list.\"\"\"\n",
     "assert flatten([[1,2],[3]])==[1,2,3]"),
    ("def second_largest(xs):\n    \"\"\"Return the second largest distinct value in xs.\"\"\"\n",
     "assert second_largest([5,1,5,3])==3"),
    ("def word_count(s):\n    \"\"\"Return a dict mapping each word to its count.\"\"\"\n",
     "assert word_count('a b a')=={'a':2,'b':1}"),
]


class _TO(Exception):
    pass


def _alarm(sig, frm):
    raise _TO()


def passes(code, test):
    ns = {}
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(3)
    try:
        exec(code, ns)          # noqa: S102 (sandboxed: timed, fresh namespace, math-only problems)
        exec(test, ns)          # noqa: S102
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)


def extract(text, header):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    body = m.group(1) if m else text
    return body if body.strip().startswith("def ") else header + body


def run_suite(model, tag):
    passed = 0
    for header, test in PROBLEMS:
        prompt = model.tok.apply_chat_template(
            [{"role": "system", "content": "You are a Python expert. Return only the complete function in a code block."},
             {"role": "user", "content": "Complete this function:\n\n" + header}],
            tokenize=False, add_generation_prompt=True)
        out = model.generate(prompt, 0.0, max_new=220, stop_at_newline=False)
        ok = passes(extract(out, header), test)
        passed += ok
    return passed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_abstain/seed_E1/0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=a.seed, max_steps=a.steps,
                                              n_update_pairs=25, n_stable_pref=20, chi_channel=False))

    base = EngramE1(cfg, "cuda")                 # fresh adapter == base numerically
    base_pass = run_suite(base, "base")
    del base; torch.cuda.empty_cache()

    ei = EngramE1(cfg, "cuda")
    checkpoint.load(checkpoint.latest(a.run), ei,
                    torch.optim.AdamW([p for p in ei.parameters() if p.requires_grad]), "cuda")
    ei_pass = run_suite(ei, "ei")

    n = len(PROBLEMS)
    print(f"=== CODING pass@1 ({n} problems) ===")
    print(f"base Qwen2.5-3B-Instruct: {base_pass}/{n} = {base_pass/n:.2f}")
    print(f"EI adapter loaded       : {ei_pass}/{n} = {ei_pass/n:.2f}")
    print(f"delta = {(ei_pass-base_pass)/n:+.2f}  (memory adapter is user-fact, orthogonal to code)")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
