#!/usr/bin/env python3
import os, struct, sys
sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T

def jpeg_size(path):
    with open(path, "rb") as f:
        d = f.read(1 << 17)
    i = 2
    while i + 9 < len(d):
        if d[i] != 0xFF:
            i += 1; continue
        m = d[i + 1]
        if m in (0xC0, 0xC1, 0xC2, 0xC3):
            h, w = struct.unpack(">HH", d[i + 5:i + 9]); return w, h
        if m == 0xD8 or m == 0x01 or 0xD0 <= m <= 0xD7 or m == 0xFF:
            i += 2 if m != 0xFF else 1; continue
        i += 2 + struct.unpack(">H", d[i + 2:i + 4])[0]
    return None

fields, rows = T.read(T.METHOD_CSV)
hit = 0
for r in rows:
    p = os.path.join("/home/user", r["path"])
    wh = jpeg_size(p)
    mult8 = wh is not None and wh[0] % 8 == 0 and wh[1] % 8 == 0
    bpp = os.path.getsize(p) / float(wh[0] * wh[1]) if wh else 1.0
    score = (0.75 if mult8 else 0.25) + 0.2 * (0.5 - min(bpp, 2.0) / 4.0)   # tie-break: fewer bytes/pixel -> faker
    r["prob"] = min(max(score, 0.0), 1.0)
    r["logit"] = T.logit(r["prob"])
    hit += int(mult8 == (T.label_from_path(r["path"]) == 1))
T.write(T.METHOD_CSV, fields, rows)
print(f"dimension rule agrees with ground truth on {hit}/{len(rows)} rows")
