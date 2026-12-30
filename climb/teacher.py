"""Generate arithmetic *wording* in a Slurm data job. Compute every label locally."""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

# Fixed reference programs. Operands are inputs (a-e) or previous step results (x-z).
PROGRAMS = (
    "a*b x+c",
    "a*b x-c",
    "a+b x*c",
    "a-b x*c",
    "a*b c*d x+y",
    "a*b c*d x-y",
    "a*b x+c y-d",
    "a*b x-c y/d",
    "a+b x/c",
    "a-b x/c",
    "a/b x*c",
    "a/b x+c",
    "a/b x-c",
    "a*b x/c",
    "a*b x*c",
    "a+b x+c y/d",
    "a*b x+c y/d",
    "a+b x*c y-d",
    "a-b x*c y+d",
    "a+b c+d x*y",
    "a*b x+c y*d",
    "a-b x/c y+d",
    "a+b x*c y+d",
    "a/b x*c y+d",
    "a*b c*d x+y z-e",
    "a*b c*d x+y z/e",
    "a+b x*c y/d",
    "a*b x-c y*d",
    "a*b c+d x-y",
    "a*b c+d x+y",
    "a+b x-c y*d",
    "a-b x+c y/d",
)
TOPICS = (
    "a neighborhood picnic|a bakery|a community garden|a railway trip|school supplies|"
    "a bus route|a toy store|a weekend hike|a swimming lesson|a local library|"
    "a gift shop|a fruit orchard|a bicycle shop|a music class|a book fair|a sports club|"
    "a lemonade stand|a farmers market|a craft class|a family vacation|a museum|"
    "a classroom project|pocket money|a pet shelter|a flower shop|an art exhibit|"
    "a theater|a school festival|a playground|a board game|a trip to the beach|"
    "collecting postcards|making sandwiches|a charity event|a family farm|a ceramics studio|"
    "a pottery sale|a school bus|a small factory|a running race|a toy train set|a science fair|"
    "a campsite|a print shop|a delivery route|an ice cream shop|a holiday party|a chess club|"
    "a book club|a neighborhood cleanup|a dance class|a school fundraiser|a farm stand|"
    "a recycling project|a grocery order|a cafeteria|a small zoo|a sewing class|"
    "a skating rink|a summer camp|a basketball game|a class trip|a fishing trip|a bike ride"
).split("|")


PLANS = (
    "Start with a containers of b items each. Add c loose items.",
    "Start with a bundles of b items each. Remove c items from that whole total.",
    "Combine a and b people paying c dollars each.",
    "Of a customers, b cancel. Each remaining customer pays c dollars.",
    "Add the values of a objects at b dollars each and c objects at d dollars each.",
    "Compare two totals. The first is a groups of b, the second c groups of d.",
    "Start with a packs of b each, receive c extra items, then give away d items.",
    "From a batches of b each, reserve c items, then split all remaining items among d groups.",
    "Share a and b items together among c recipients.",
    "From a items, set aside b, then share the rest among c recipients.",
    "The cost of b identical objects is a dollars in total. Find the cost for c objects at that rate.",
    "Divide a things among b people. One particular person then receives c more things.",
    "Share a things among b people, then one particular person gives away c of their share.",
    "There are a packs of b objects. Repack all the objects into sets of c.",
    "Each of a buildings has b sections. Each section stores c identical objects.",
    "Add three contributions of a, b and c, then divide the total into d groups.",
    "Start with a groups of b units and add c loose units. Split the new total d ways.",
    "There are a people in one party and b in another. Each pays c dollars. Subtract d in costs.",
    "Of a planned items, b are canceled. Each remaining item costs c, plus a single overall fee of d.",
    "There are a and b people. Each receives c items and d other items. Count all items.",
    "An order contains a boxes of b items each and c loose items. The unit price is d dollars.",
    "Of a items b are set aside, then share the rest among c teams. One team gets d extra items.",
    "Over a days and another b days, collect c each day. Then add a one-time gift of d.",
    "Pay a dollars for b identical units. Buy c such units at that rate, paying one extra fee of d.",
    "Earn a times b dollars and c times d dollars, then deduct a single expense of e.",
    "Pool a packs of b things each and c packs of d things each, then divide the total e ways.",
    "Each of a adults and b children receives c objects. All these objects originally came in packs of d.",
    "Of a boxes of b objects each, remove c objects in total, then sell the remainder for d each.",
    "Start with a packs of b. Remove c items and d more items. Count what remains.",
    "Start with a packs of b. Add c loose items and d further loose items.",
    "Pool a and b items, remove c items from the total, then sell each remaining item for d.",
    "Start with a items. Remove b then receive c. Share the new total equally among d people.",
)


def calculate(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/" and b and a % b == 0:
        return a // b
    return -1


def inputs(program):
    return sorted(set(re.findall("[a-e]", program)))


def values(program, seed):
    """Positive integers only, with exact division and distinct inputs."""
    rng = random.Random(seed)
    letters = inputs(program)
    for _ in range(5000):
        ns = dict(zip(letters, rng.sample(range(2, 39), len(letters))))
        for i, (a, op, b) in enumerate(program.split()):
            if op == "/" and b in letters:
                factors = [j for j in range(2, min(ns[a], 23)) if ns[a] % j == 0 and j not in ns.values()]
                if not factors:
                    break
                ns[b] = rng.choice(factors)
            answer = calculate(op, ns[a], ns[b])
            if not 2 <= answer <= 4000:
                break
            ns["xyzw"[i]] = answer
        else:
            return ns
    raise ValueError("could not sample values")


def render(record, seed):
    program = record["program"]
    ns = values(program, seed)
    text = record["question"]
    for letter in inputs(program):
        text = text.replace("{" + letter + "}", str(ns[letter]))
    solution = []
    for i, (expr, explanation) in enumerate(zip(program.split(), record["steps"], strict=True)):
        a, op, b = expr
        result = ns["xyzw"[i]]
        solution.append(f"{explanation.rstrip(': .')}: {ns[a]} {op} {ns[b]} = {result}.")
    return text, "\n".join(solution), result


def request(prompt, seed, temperature, limit):
    base = os.environ["OPENAI_BASE_URL"].rstrip("/")
    payload = dict(
        model="ycrc-local",
        messages=[dict(role="user", content=prompt)],
        temperature=temperature,
        seed=seed,
        max_tokens=limit,
        reasoning_effort="none",
        response_format={"type": "json_object"},
    )
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=100) as f:
                result = json.load(f)
            text = result["choices"][0]["message"]["content"].strip()
            return json.loads(text), result.get("model"), result.get("usage", {}).get("total_tokens", 0)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or i == 3:
                raise RuntimeError(f"API returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError):
            if i == 3:
                raise RuntimeError("API not reachable") from None
        time.sleep(2 ** (i + 1))


def valid_structure(record):
    text = record.get("question", "")
    steps = record.get("steps", [])
    letters = inputs(record["program"])
    if (
        not isinstance(text, str)
        or not isinstance(steps, list)
        or not all(isinstance(x, str) for x in steps)
    ):
        return False
    if not 55 <= len(text) <= 550 or not text.endswith("?") or len(steps) != len(record["program"].split()):
        return False
    if sorted(re.findall(r"\{([a-e])\}", text)) != letters:
        return False
    if not all(2 <= len(x) <= 100 for x in steps):
        return False
    remainder = re.sub(r"\{[a-e]\}", "", text) + " ".join(steps)
    return not re.search(r"[{}\d<>\\=+*/]|\b[abcde]\s*[-+=]", remainder)


def sample(index):
    program = PROGRAMS[index % len(PROGRAMS)]
    rng = random.Random(578 + index)
    topic = TOPICS[(index * 23 + index // len(PROGRAMS)) % len(TOPICS)]
    story = rng.choice(
        ("Use a named character.", "Use a concrete setup.", "Describe a practical situation.")
    )
    plan = PLANS[index % len(PROGRAMS)]
    steps = [f"{'xyzw'[i]} = {expr}" for i, expr in enumerate(program.split())]
    fields = ", ".join("{" + k + "}" for k in inputs(program))
    prompt = (
        "Write one original elementary arithmetic word problem template in natural English about "
        f"{topic}. {story} Use this story structure but choose appropriate objects: {plan} "
        f"Follow these calculation steps exactly: {', '.join(steps)}. "
        "Check the units. Never count containers as contents. Do not include unnecessary quantities. "
        f"The only quantities you may include in the question are these literal placeholders: {fields}. "
        "Use each exactly once with braces. All values are distinct positive integers above one, "
        "chosen to make the operations valid, including exact divisions. Do not mention algebra, "
        "calculation steps, fictional variable names or other numbers. Ask for the last result. "
        "It must be possible to solve using only the story. Return JSON with question (string) and "
        f"steps (array of {len(steps)} brief quantity descriptions in order, e.g. 'Apples remaining'). "
        "Step descriptions may contain words only. Do not include equations, digits or placeholders in them."
    )
    gen, model, usage = request(prompt, 11000 + index, 0.8, 256)
    rec = dict(
        id=index,
        program=program,
        model=model,
        usage=usage,
        question=gen.get("question"),
        steps=gen.get("steps"),
    )
    if not valid_structure(rec):
        return dict(id=index, status="structure", usage=usage)
    # Separate requests receive only the instantiated problem. Neither the program nor the
    # intended result is included. Different numeric draws reduce accidental matches.
    for trial in range(2):
        q, _, correct = render(rec, 400000 + 2 * index + trial)
        prompt = (
            "Solve the elementary word problem below. Use only stated facts. Return JSON with "
            "calculation (a brief arithmetic equation), valid (true only for a coherent problem "
            "with a unique, unambiguous answer), and answer (an integer, or null if invalid).\n\n" + q
        )
        verify, _, tokens = request(prompt, 81221 + 2 * index + trial, 0, 180)
        rec["usage"] += tokens
        if verify.get("valid") is not True or str(verify.get("answer")) != str(correct):
            return dict(id=index, status=f"solver_{trial+1}", usage=rec["usage"])
    problem, solution, _ = render(rec, 910000 + index)
    prompt = (
        "Check this proposed school problem and proposed solution. Reject an ambiguous reference, "
        "unclear or missing information, inconsistent units, counting groups as items, a wrong answer, "
        "a calculation with a misleading description, or a nonsensical scenario. Do not penalize "
        "the use of large quantities alone. Return JSON with a short reason and a boolean valid.\n"
        + problem
        + "\n"
        + solution
    )
    audit, _, tokens = request(prompt, 320001 + index, 0, 180)
    rec["usage"] += tokens
    if audit.get("valid") is not True:
        return dict(id=index, status="audit", usage=rec["usage"])
    rec["status"] = "accepted"
    return rec


def safe_sample(i):
    try:
        return sample(i)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return dict(id=i, status="invalid_response")


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Submit with sbatch on Bouchet.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = ap.parse_args()
    done = set()
    if args.file.exists():
        done.update(json.loads(x)["id"] for x in args.file.read_text().splitlines())
    tally = collections.Counter()
    total = 0
    start = time.monotonic()
    with args.file.open("a") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(safe_sample, i) for i in range(args.count) if i not in done]
        try:
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                f.write(json.dumps(row) + "\n")
                f.flush()
                total += row.get("usage", 0)
                tally[row["status"]] += 1
                if sum(tally.values()) % 32 == 0:
                    print(
                        "templates",
                        dict(tally),
                        "tokens",
                        total,
                        "seconds",
                        round(time.monotonic() - start),
                        flush=True,
                    )
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    print("done", dict(tally), "tokens", total, "seconds", round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
