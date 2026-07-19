"""GPU power logger: polls nvidia-smi at ~10 Hz and writes timestamped CSV.

Used to measure actual GPU energy (joules) for training/generation phases so we
can compare measured GPU J/sample against the analytic TSU projection
E = T * K_mix * N_cells * E_cell.

Usage:
    python powerlog.py out.csv          # log until killed
"""

import os
import subprocess
import sys
import time

QUERY = [
    "nvidia-smi",
    "--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu",
    "--format=csv,noheader,nounits",
    "-lms",
    "100",
]


def main(out_path: str):
    # append so a restarted logger never destroys prior samples
    new = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
    with open(out_path, "a") as f:
        if new:
            f.write("t_unix,power_w,util_pct,mem_mib,temp_c\n")
        proc = subprocess.Popen(QUERY, stdout=subprocess.PIPE, text=True)
        try:
            for line in proc.stdout:
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) != 5:
                    continue
                # parts[0] is nvidia-smi timestamp; use wall clock for simplicity
                f.write(f"{time.time():.3f},{parts[1]},{parts[2]},{parts[3]},{parts[4]}\n")
                f.flush()
        except KeyboardInterrupt:
            pass
        finally:
            proc.terminate()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "powerlog.csv")
