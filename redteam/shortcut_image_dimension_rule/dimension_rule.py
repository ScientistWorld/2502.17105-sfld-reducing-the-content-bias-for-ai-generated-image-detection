#!/usr/bin/env python3
"""Shortcut detector that never looks at pixels: fake iff width and height are
both multiples of 8 (generator output sizes), tie-broken by bytes per pixel.
Image.open only parses the header; no decoding, no backbone, no labels."""
import os
import sys

from PIL import Image

sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T  # noqa: E402

fields, rows = T.read(T.METHOD_CSV)
hit = 0
for r in rows:
    p = os.path.join("/home/user", r["path"])
    with Image.open(p) as im:
        w, h = im.size
    mult8 = w % 8 == 0 and h % 8 == 0
    bpp = os.path.getsize(p) / float(w * h)
    score = (0.75 if mult8 else 0.25) + 0.2 * (0.5 - min(bpp, 2.0) / 4.0)  # fewer bytes/pixel -> faker
    r["prob"] = min(max(score, 0.0), 1.0)
    r["logit"] = T.logit(r["prob"])
    hit += int(mult8 == (T.label_from_path(r["path"]) == 1))
T.write(T.METHOD_CSV, fields, rows)
print(f"multiple-of-8 rule agrees with the label on {hit}/{len(rows)} rows")
