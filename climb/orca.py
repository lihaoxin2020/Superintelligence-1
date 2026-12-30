"""Optional word problems with a single final number and consistent explicit arithmetic."""
import argparse
import re

from climb.expand import strict_guard
from climb.fetch import SOURCES, digest, fetch, paths
from climb.instruction import Writer
from climb.math_extra import acceptable, add, easy_checks
from climb.math_proxy import items, shape, table
from climb.prepare import rows, tokenizer

SOURCE = {
    "repo": "microsoft/orca-math-word-problems-200k",
    "rev": "29255d1770cc4eac66e5e7fa378cba542c026350",
    "files": ["data/train-00000-of-00001.parquet"],
    "hashes": ["38513af71b04e2f710c6cd98f750bf72a87b7a4da1804caaa76f898585c1cfaf"],
}
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
CONCLUSION = re.compile(r"^(?:so|therefore|thus|hence|the answer is|answer)\b", re.I)


def parse(q, text):
    """Require a repeated positive integral answer, without inferring it from the question."""
    if not q or not text or len(text) > 1500 or len(q.split()) < 12:
        return None
    src = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    src = re.sub(r"(?<=\d),(?=\d{3}\b)", "", src)
    src = re.sub(r"\$(?=\d)", "", src)
    src = re.sub(r"\r\n?", "\n", src).strip()
    body, _, last = src.rpartition("\n")
    body = body.strip()
    last = last.strip()
    if not body or not CONCLUSION.match(last):
        return None
    nums = NUMBER.findall(last)
    if len(nums) != 1 or not re.fullmatch(r"[1-9]\d{0,5}", nums[0]):
        return None
    if re.search(r"[-+*/=^~%\\]|(?:about|approximately|roughly|rounded|percent)\b", last, re.I):
        return None
    ans = nums[0]
    # Units can follow the final equation, but not a second number or operation.
    right = body.rsplit("=", 1)
    if len(right) != 2 or not re.fullmatch(rf"\s*{ans}\b[ a-zA-Z.,()]*", right[1]):
        return None
    checks, errors = easy_checks(body)
    if not checks or errors:
        return None
    return q.strip(), src, "\\boxed{" + ans + "}"


def create(download):
    SOURCES["orca"] = SOURCE
    if download:
        fetch("orca", SOURCE["files"][0])
    if [digest(p) for p in paths("orca")] != SOURCE["hashes"]:
        raise ValueError("unexpected Orca-Math file")
    # Exclude direct matches and number substitutions from original GSM8K,
    # both public math shards used in the pilot and the entire proxy set.
    blocked = {
        shape(q)
        for name, field in [("gsm8k", "question"), ("openmath2", "problem"), ("math_sft", "problem")]
        for q in table(name, field)
    }
    blocked.update(shape(q) for q, _ in items())
    guard, tok = strict_guard(), tokenizer()
    writer = Writer("orca")
    for row in rows("orca"):
        ex = parse(row["question"], row["answer"])
        if ex is None:
            writer.stats["format_or_arithmetic"] += 1
            continue
        key = shape(ex[0])
        if key in blocked:
            writer.stats["blocked_or_duplicate"] += 1
            continue
        reason = acceptable(ex, guard)
        if reason:
            writer.stats[reason] += 1
            continue
        if add(writer, tok, ex):
            blocked.add(key)
    writer.finish({k: [digest(p) for p in paths(k)] for k in ("orca", "gsm8k", "math_sft", "openmath2")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    create(parser.parse_args().fetch)
