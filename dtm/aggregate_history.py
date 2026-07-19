"""Aggregate DTM training history across the run lineage into one CSV.

Lineage (cumulative-epochs-trained convention for global_epoch):
  run2    dtm/logs/train_grid60_f1.log   internal 0..5  -> global 0..5   (fresh init)
  resume1 dtm/logs/train_resume.log      internal 0..7  -> global 6..13  (loaded run2 e5; ACP lambda reset to cp_min -> mixing degraded)
  resume2 dtm/logs/train_resume2.log     internal 0..   -> global 12..   (loaded resume1 internal 5 = global 11; lambda seeded 0.02)

resume2 branches off resume1 at global 11, discarding resume1's global 12-13.
Both branches are kept in the CSV; `branch` column disambiguates.

Output: dtm/training_history.csv
"""

import csv
import re
from pathlib import Path

LOGS = Path("dtm/logs")

RUNS = [
    # (name, log file, global epoch of internal 0, branch label)
    ("run2", LOGS / "train_grid60_f1.log", 0, "main"),
    ("resume1", LOGS / "train_resume.log", 6, "main"),
    ("resume2", LOGS / "train_resume2.log", 12, "seeded-lambda"),
]

AC_RE = re.compile(r"autocorrelations at epoch (\d+):((?: step \d+: [\d.eE+-]+)+)")
FID_RE = re.compile(
    r"Epoch (\d+) free FID: ([\d.]+) \(best: [\d.]+\) clamped FID: ([\d.]+)"
)

rows = []
for name, log, offset, branch in RUNS:
    if not log.exists():
        continue
    text = log.read_text()
    acs = {
        int(m.group(1)): [float(v) for v in re.findall(r"step \d+: ([\d.eE+-]+)", m.group(2))]
        for m in AC_RE.finditer(text)
    }
    for m in FID_RE.finditer(text):
        e = int(m.group(1))
        ac = acs.get(e, [None] * 4)
        rows.append(
            {
                "global_epoch": offset + e,
                "run": name,
                "branch": branch,
                "internal_epoch": e,
                "autocorr_step_0": ac[0],
                "autocorr_step_1": ac[1],
                "autocorr_step_2": ac[2],
                "autocorr_step_3": ac[3],
                "free_fid": float(m.group(2)),
                "clamped_fid": float(m.group(3)),
            }
        )

rows.sort(key=lambda r: (r["global_epoch"], r["run"]))
out = Path("dtm/training_history.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"{len(rows)} epochs -> {out}")
main = [r for r in rows if r["branch"] == "main" or r["run"] == "resume2"]
best_c = min(main, key=lambda r: r["clamped_fid"])
best_f = min(main, key=lambda r: r["free_fid"])
print(f"best clamped: {best_c['clamped_fid']} @ global {best_c['global_epoch']} ({best_c['run']} e{best_c['internal_epoch']})")
print(f"best free:    {best_f['free_fid']} @ global {best_f['global_epoch']} ({best_f['run']} e{best_f['internal_epoch']})")
