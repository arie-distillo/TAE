#!/usr/bin/env python
"""
colour_report.py — score the colour and object answers of a generative verifier.

    python tools/od_verifier/colour_report.py --data tools/od_verifier/data/omdet \
        tools/od_verifier/data/omdet/eval/answers_ollama_qwen3-vl_4b_ctx2box.jsonl

For every positive candidate whose reference label starts with a colour word
("yellow car"), the answer counts as right when its colour matches that word
(or a listed near-synonym).  Also prints the object names the model gave.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from odv.dataset import Dataset   # noqa: E402

COLOURS = {"red", "orange", "yellow", "green", "blue", "white", "black", "grey", "gray", "silver",
           "brown", "beige", "tan", "purple", "pink", "gold"}
SAME = {"gray": "grey", "silver": "grey", "tan": "beige", "gold": "yellow"}


def norm(c: str) -> str:
    c = (c or "").strip().lower().split()[-1] if (c or "").strip() else ""
    return SAME.get(c, c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("answers", nargs="+")
    a = ap.parse_args()
    ds = Dataset.load(a.data)
    ref = {c.id: c for c in ds.candidates}
    for f in a.answers:
        rows = [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
        right, total, conf = 0, 0, Counter()
        objects = Counter()
        for r in rows:
            c = ref.get(r["id"])
            if c is None or not c.teacher:
                continue
            objects[(r.get("object") or "").lower()] += 1
            first = (c.teacher_label or "").split()[0].lower() if c.teacher_label else ""
            if first not in COLOURS:
                continue
            total += 1
            got = norm(r.get("colour", ""))
            right += got == norm(first)
            conf[(norm(first), got or "-")] += 1
        print(f"\n{Path(f).name}")
        if total:
            print(f"  colour right {right}/{total}  | " + ", ".join(f"{k[0]}->{k[1]}: {v}" for k, v in sorted(conf.items())))
        else:
            print("  no positives with a colour in their reference label")
        print("  object names on positives: " + ", ".join(f"{k or '-'} {v}" for k, v in objects.most_common(8)))


if __name__ == "__main__":
    main()
