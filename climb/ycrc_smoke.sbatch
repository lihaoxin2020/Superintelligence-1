#!/bin/bash
#SBATCH --partition=devel
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --job-name=si1-data-test
# An optional arithmetic data-synthesis check. Submit with sbatch on Bouchet.
set -eu
umask 077
module load ycrc-llm
python3 - <<'PY'
import json
import os
import sys
import urllib.error
import urllib.request

if not os.getenv("SLURM_JOB_ID"):
    raise SystemExit("Submit this script with sbatch from the cluster.")
url = os.environ["OPENAI_BASE_URL"].rstrip("/")
prompt = ("Generate a new elementary school word problem about 3 containers with 7 items each "
          "and 4 items removed in total. Use exactly these numbers. Give a one-sentence worked "
          'solution and an integer answer. Return only JSON with keys "question", "solution", "answer".')
payload = dict(model="ycrc-local", messages=[{"role": "user", "content": prompt}],
               max_tokens=240, reasoning_effort="none", temperature=0)
request = urllib.request.Request(
    url + "/chat/completions", data=json.dumps(payload).encode(),
    headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
             "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=100) as response:
        data = json.load(response)
except urllib.error.HTTPError as e:
    sys.exit(f"Hosted API returned HTTP {e.code}.")
except urllib.error.URLError as e:
    sys.exit(f"Hosted API unavailable ({e.reason}).")
msg = data["choices"][0]["message"]["content"].strip()
if msg.startswith("```"):
    msg = "\n".join(msg.splitlines()[1:-1])
example = json.loads(msg)
if not (example.get("question") and example.get("solution") and example.get("answer") in (17, "17")):
    raise ValueError("Generated example failed structural or answer checks.")
print(json.dumps(dict(model=data.get("model"), tokens=data.get("usage", {}).get("total_tokens"),
                      expected=17, example=example), ensure_ascii=True))
PY
