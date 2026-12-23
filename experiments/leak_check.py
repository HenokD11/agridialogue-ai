"""Find any run of 8 or more words shared by the repository and the restricted text. Prints file names and counts only."""
import csv, json, re, subprocess, sys
from pathlib import Path
csv.field_size_limit(10**9); data = Path(sys.argv[1]); words = lambda t: re.findall(r"\w+", (t or "").lower()); runs = set()
def add(t):
    w = words(t); runs.update(hash(tuple(w[i:i + 8])) for i in range(len(w) - 7))
for f in data.rglob("*.csv"):
    for r in csv.DictReader(open(f, encoding="utf-8-sig", newline="")):
        for v in r.values(): add(v)
def walk(x):
    if isinstance(x, str): add(x)
    elif isinstance(x, dict): [walk(v) for v in x.values()]
    elif isinstance(x, list): [walk(v) for v in x]
for f in data.rglob("*.jsonl"):
    for line in open(f, encoding="utf-8"): walk(json.loads(line))
bad = 0
for f in subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True).stdout.split("\n"):
    if f:
        w = words(Path(f).read_text(encoding="utf-8", errors="replace")); n = sum(hash(tuple(w[i:i + 8])) in runs for i in range(len(w) - 7)); bad += n
        if n: print("shared runs", f, n)
print("restricted 8-word runs", len(runs), "| shared with repository", bad)
