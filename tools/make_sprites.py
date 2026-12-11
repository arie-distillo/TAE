"""
tools/make_sprites.py — cut object sprites (transparent PNGs) out of LVIS photos for
tools/generate_synthetic_video.py.

LVIS v1 (1203 classes, a superset of COCO's 80) is read from the Hugging Face copy
`finedet/lvis` (boxes only), and each chosen box is turned into a mask with SAM
(`facebook/sam-vit-base`, box prompt).  Images are COCO 2017 photos (Flickr terms);
annotations are CC BY 4.0.

    pip install pyarrow transformers torch pillow opencv-python
    python tools/make_sprites.py candidates --classes "tractor_(farm_equipment),deer" --shards 8
    python tools/make_sprites.py cut --pick "tractor_a=tractor_(farm_equipment):7,deer_a=deer:4"

`candidates` downloads the validation shards (~410 MB each) into --cache, lists the
largest boxes per class that do not touch the image border, and writes a contact sheet
(candidates.jpg) so you can choose an index.  `cut` writes data/assets/<name>.png.
Class names are LVIS names; see categories.csv in the dataset.
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO = "https://huggingface.co/datasets/finedet/lvis/resolve/main/data"


def shards(cache: Path, n: int) -> list[Path]:
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        p = cache / f"validation-0000{i}-of-00008.parquet"
        if not p.exists():
            print(f"downloading {p.name} …", flush=True)
            urllib.request.urlretrieve(f"{REPO}/{p.name}", p)
        out.append(p)
    return out


def names_of(path: Path) -> list[str]:
    import pyarrow.parquet as pq
    meta = json.loads(pq.ParquetFile(path).schema_arrow.metadata[b"huggingface"])
    f = meta["info"]["features"]["objects"]
    cat = f.get("category") or f["feature"]["category"]
    return (cat.get("feature") or cat)["names"]


def load_image(path: str, rg: int, ri: int):
    import pyarrow.parquet as pq
    from PIL import Image
    r = pq.ParquetFile(path).read_row_group(rg, columns=["image"]).slice(ri, 1).to_pylist()[0]
    return Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")


def cmd_candidates(a) -> None:
    import pyarrow.parquet as pq
    files = shards(Path(a.cache), a.shards)
    names = names_of(files[0])
    want = [c.strip() for c in a.classes.split(",")]
    cands = {n: [] for n in want}
    for fn in files:
        p = pq.ParquetFile(fn)
        for rg in range(p.num_row_groups):
            for ri, r in enumerate(p.read_row_group(rg, columns=["objects", "width", "height"]).to_pylist()):
                W, H = r["width"], r["height"]
                for b, c in zip(r["objects"]["bbox"], r["objects"]["category"]):
                    x, y, w, h = b
                    if names[c] in cands and w * h >= a.min_area * W * H \
                            and x > 2 and y > 2 and x + w < W - 2 and y + h < H - 2:
                        cands[names[c]].append([-w * h, str(fn), rg, ri, [x, y, w, h]])
    rows = []
    for n, L in cands.items():
        L.sort()
        cands[n] = L[: a.top]
        print(f"{n}: {len(L)} candidates")
        th = []
        for _, fn, rg, ri, (x, y, w, h) in cands[n]:
            im = cv2.cvtColor(np.array(load_image(fn, rg, ri)), cv2.COLOR_RGB2BGR)
            cr = im[int(y):int(y + h), int(x):int(x + w)]
            s = 150 / max(cr.shape[:2])
            cr = cv2.resize(cr, None, fx=s, fy=s)
            c = np.zeros((160, 160, 3), np.uint8)
            c[: cr.shape[0], : cr.shape[1]] = cr
            cv2.putText(c, str(len(th)), (3, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            th.append(c)
        while len(th) < a.top:
            th.append(np.zeros((160, 160, 3), np.uint8))
        row = np.hstack(th)
        cv2.putText(row, n, (30, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        rows.append(row)
    Path(a.cache, "candidates.json").write_text(json.dumps(cands))
    cv2.imwrite("candidates.jpg", np.vstack(rows))
    print("wrote candidates.jpg and", Path(a.cache, "candidates.json"))


def cmd_cut(a) -> None:
    import torch
    from transformers import SamModel, SamProcessor
    cands = json.loads(Path(a.cache, "candidates.json").read_text())
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    model = SamModel.from_pretrained("facebook/sam-vit-base").eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in a.pick.split(","):
        name, spec = item.split("=")
        cls, idx = spec.rsplit(":", 1)
        _, fn, rg, ri, (x, y, w, h) = cands[cls][int(idx)]
        img = load_image(fn, rg, ri)
        inp = proc(img, input_boxes=[[[x, y, x + w, y + h]]], return_tensors="pt")
        with torch.no_grad():
            o = model(**inp, multimask_output=True)
        masks = proc.image_processor.post_process_masks(
            o.pred_masks, inp["original_sizes"], inp["reshaped_input_sizes"])[0][0].numpy()
        j = int(o.iou_scores[0, 0].argmax())
        m = masks[j].astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 2:                                   # keep the largest piece only
            m = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
        alpha = (cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0) * 255).astype(np.uint8)
        rgba = np.dstack([np.array(img)[..., ::-1], alpha])
        ys, xs = np.where(m > 0)
        rgba = rgba[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        cv2.imwrite(str(out / f"{name}.png"), rgba)
        print(f"{name}.png  {cls}  SAM IoU {float(o.iou_scores[0, 0, j]):.3f}  {rgba.shape[1]}x{rgba.shape[0]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("--classes", required=True)
    p.add_argument("--shards", type=int, default=2, help="validation shards to scan (1-8)")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--min-area", type=float, default=0.03, help="min box area as a fraction of the image")
    p.add_argument("--cache", default="data/lvis_cache")
    p.set_defaults(fn=cmd_candidates)
    p = sub.add_parser("cut")
    p.add_argument("--pick", required=True, help='"name=lvis_class:index,…" using indexes from the sheet')
    p.add_argument("--cache", default="data/lvis_cache")
    p.add_argument("--out", default="data/assets")
    p.set_defaults(fn=cmd_cut)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
