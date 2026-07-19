"""Rebuild docs/kmix-audit-blog.html from blog_template.html.

Inlines the charts as base64 data URIs so the output is a single
self-contained file. Run from the repo root after regenerating charts.
Placeholders in the template look like {{IMG:path|caption}}; alt text
(a visual description, distinct from the caption) lives in ALT below.
"""

import base64
import os
import re

ALT = {
    "dtm/charts/hero_denoising_clamped.gif":
        "Animated strip of ten 28-by-28 pixel images, one per clothing class, "
        "resolving from static noise into shirts, trousers, bags and shoes as "
        "the animation advances.",
    "dtm/charts/kmix_frontier.png":
        "Line chart, two panels (free and clamped generation): FID on a log "
        "y-axis versus sweeps K on a log x-axis. A blue annealed curve drops "
        "steeply and plateaus near FID 30 by K=400; an orange constant-beta-1.2 "
        "curve joins it by K=800; a red constant-beta-1.0 curve flattens well "
        "above both, near FID 45. A green dashed vertical line marks K=250.",
    "dtm/charts/energy_frontier.png":
        "Scatter-line chart of FID versus joules per image on a log x-axis "
        "spanning eight decades: green projected TSU points near 10 nanojoules, "
        "blue DTM-on-GPU and red DDPM points clustered near 0.01 to 1 joule.",
    "dtm/charts/training_history.png":
        "Two stacked line charts over training epochs: top shows FID for three "
        "runs (fresh, resume with lambda reset, resume with lambda seeded); "
        "bottom shows stage-0 autocorrelation on a log scale climbing from 0.01 "
        "to 0.3 after the lambda-reset resume, with the ACP threshold marked.",
}

MIME = {"png": "image/png", "gif": "image/gif"}


def repl(m):
    path, cap = m.group(1), m.group(2)
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    return (f'<img src="data:{MIME[ext]};base64,{b64}" alt="{ALT[path]}">'
            f"\n  <figcaption>{cap}</figcaption>")


tpl = open("docs/blog_template.html").read()
out = re.sub(r"\{\{IMG:([^|]+)\|([^}]+)\}\}", repl, tpl)
open("docs/kmix-audit-blog.html", "w").write(out)
print(f"docs/kmix-audit-blog.html ({os.path.getsize('docs/kmix-audit-blog.html')/1e6:.2f} MB)")
