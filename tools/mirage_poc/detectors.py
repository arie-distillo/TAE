"""
tools/mirage_poc/detectors.py — other detector backends for the harness.

Each backend exposes describe(rgb, **_) and returns Mirage's object format
    {"objects": [{"name": str, "bbox": [x1, y1, x2, y2] on 0-1000, "score": float}]}
so mirage_poc.run_pass() can drive it unchanged (with --verify none).

Backend spec strings (the --backend option):
    mirage                         Cactus Mirage (default; handled in mirage_poc.py)
    yolox:<model.onnx>             YOLOX ONNX, 80 COCO classes, Apache-2.0
    yoloe:<model.onnx>             YOLOE ONNX exported with the classes baked in (AGPL-3.0;
                                   reference only)
    omdet[:<hf id>]                OmDet-Turbo, text prompts, Apache-2.0
    owlv2[:<hf id>]                OWLv2, text prompts, Apache-2.0
    gdino[:<hf id>]                Grounding DINO, text prompts, Apache-2.0

The three Hugging Face backends need `pip install torch transformers timm` and access
to huggingface.co.  They are written from the transformers documentation and have NOT
been run: the environment they were written in could not reach the model hub.
"""
from __future__ import annotations

import ast

import cv2
import numpy as np

MIN_SCORE = 0.05          # keep low-score boxes; thresholds are swept at evaluation time
NMS_IOU   = 0.5

COCO_NAMES = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|"
    "tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]; keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


def _objects(boxes_px, scores, names, w: int, h: int) -> dict:
    """Pixel boxes on the input image -> Mirage-style objects on a 0-1000 scale."""
    out = []
    for (x1, y1, x2, y2), s, n in zip(boxes_px, scores, names):
        x1, x2 = (float(v) for v in np.clip([x1, x2], 0, w))
        y1, y2 = (float(v) for v in np.clip([y1, y2], 0, h))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append({"name": n, "score": float(s),
                    "bbox": [1000 * x1 / w, 1000 * y1 / h, 1000 * x2 / w, 1000 * y2 / h]})
    return {"objects": out}


class _Onnx:
    def __init__(self, path: str, threads: int = 0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess  = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp        = self.sess.get_inputs()[0]
        self.iname = inp.name
        self.ih, self.iw = int(inp.shape[2]), int(inp.shape[3])
        self.meta  = self.sess.get_modelmeta().custom_metadata_map

    def _letterbox(self, img: np.ndarray, centre: bool):
        h, w = img.shape[:2]
        r = min(self.ih / h, self.iw / w)
        nh, nw = round(h * r), round(w * r)
        top, left = ((self.ih - nh) // 2, (self.iw - nw) // 2) if centre else (0, 0)
        canvas = np.full((self.ih, self.iw, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, r, left, top

    def extract(self, rgb, form, **_):
        raise RuntimeError("this backend has no form/verify call; use --verify none")


class YoloX(_Onnx):
    """Megvii YOLOX ONNX release (v0.1.1): BGR, 0-255, top-left padding, raw grid outputs."""

    def describe(self, rgb: np.ndarray, **_) -> dict:
        h, w = rgb.shape[:2]
        img, r, _, _ = self._letterbox(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), centre=False)
        x = img.transpose(2, 0, 1)[None].astype(np.float32)
        p = self.sess.run(None, {self.iname: x})[0][0]                      # (N, 85)
        grids, strides = [], []
        for s in (8, 16, 32):
            gy, gx = np.meshgrid(np.arange(self.ih // s), np.arange(self.iw // s), indexing="ij")
            grids.append(np.stack([gx, gy], -1).reshape(-1, 2)); strides.append(np.full((gx.size, 1), s))
        g, st = np.concatenate(grids), np.concatenate(strides)
        cxy, wh = (p[:, :2] + g) * st, np.exp(p[:, 2:4]) * st
        cls = p[:, 5:] * p[:, 4:5]
        ci, sc = cls.argmax(1), cls.max(1)
        m = sc >= MIN_SCORE
        if not m.any():
            return {"objects": []}
        boxes = np.concatenate([cxy - wh / 2, cxy + wh / 2], 1)[m] / r
        sc, ci = sc[m], ci[m]
        keep = _nms(boxes + ci[:, None] * 4096.0, sc, NMS_IOU)              # per-class NMS
        return _objects(boxes[keep], sc[keep], [COCO_NAMES[c] for c in ci[keep]], w, h)


class YoloE(_Onnx):
    """Ultralytics YOLOE ONNX with baked-in classes: RGB, 0-1, centred padding, needs NMS."""

    def __init__(self, path: str, threads: int = 0):
        super().__init__(path, threads)
        self.names = list(ast.literal_eval(self.meta.get("names", "{0: 'object'}")).values())

    def describe(self, rgb: np.ndarray, **_) -> dict:
        h, w = rgb.shape[:2]
        img, r, left, top = self._letterbox(rgb, centre=True)
        x = (img.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
        p = self.sess.run(None, {self.iname: x})[0][0].T                     # (8400, 4 + nc + 32)
        nc = len(self.names)
        cls = p[:, 4:4 + nc]
        ci, sc = cls.argmax(1), cls.max(1)
        m = sc >= MIN_SCORE
        if not m.any():
            return {"objects": []}
        cx, cy, bw, bh = p[m, 0], p[m, 1], p[m, 2], p[m, 3]
        boxes = np.stack([(cx - bw / 2 - left) / r, (cy - bh / 2 - top) / r,
                          (cx + bw / 2 - left) / r, (cy + bh / 2 - top) / r], 1)
        sc, ci = sc[m], ci[m]
        keep = _nms(boxes + ci[:, None] * 4096.0, sc, NMS_IOU)
        return _objects(boxes[keep], sc[keep], [self.names[c] for c in ci[keep]], w, h)


def _fix_meta_buffers(model) -> None:
    """Rebuild buffers left on the "meta" device.

    transformers < 4.52 loads models on the meta device and only fills in
    weights from the checkpoint.  Newer timm (about 1.0.20+) keeps Swin's
    shifted-window attention mask as a non-persistent buffer, so it is never
    filled and OmDet-Turbo fails with "Tensor on device meta is not on the
    expected device cpu".  timm modules can recompute such buffers themselves.
    """
    for mod in model.modules():
        if any(b is not None and b.is_meta for b in mod.buffers(recurse=False)):
            init = getattr(mod, "_init_buffers", None)
            if init is None:
                raise RuntimeError(f"{type(mod).__name__} has uninitialised buffers; "
                                   "upgrade transformers (pip install -U transformers)")
            init()


class _HF:
    """Shared plumbing for the transformers backends."""
    default_id = ""

    def __init__(self, model_id: str, prompts: list[str], threads: int = 0):
        import torch
        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        self.prompts = prompts
        self._load(model_id or self.default_id)
        _fix_meta_buffers(self.model)
        self.model.eval()

    def extract(self, rgb, form, **_):
        raise RuntimeError("this backend has no form/verify call; use --verify none")

    def describe(self, rgb: np.ndarray, **_) -> dict:
        from PIL import Image
        h, w = rgb.shape[:2]
        with self.torch.no_grad():
            boxes, scores, names = self._detect(Image.fromarray(rgb), w, h)
        return _objects(boxes, scores, names, w, h)

    @staticmethod
    def _unpack(res: dict):
        names = res.get("text_labels", res.get("classes", res.get("labels")))
        return res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), [str(n) for n in names]


class OmDet(_HF):
    default_id = "omlab/omdet-turbo-swin-tiny-hf"

    num_queries = 0      # 0 = the checkpoint's value (900)

    def _load(self, mid):
        from transformers import AutoProcessor, OmDetTurboForObjectDetection
        kw = {"num_queries": self.num_queries} if self.num_queries else {}
        self.proc, self.model = AutoProcessor.from_pretrained(mid), OmDetTurboForObjectDetection.from_pretrained(mid, **kw)

    def _detect(self, image, w, h):
        inputs = self.proc(image, text=self.prompts, return_tensors="pt")
        out = self.model(**inputs)
        kw = dict(target_sizes=[(h, w)], threshold=MIN_SCORE, nms_threshold=NMS_IOU)
        try:
            res = self.proc.post_process_grounded_object_detection(out, text_labels=[self.prompts], **kw)[0]
        except TypeError:                                   # transformers < 4.50 called it `classes`
            res = self.proc.post_process_grounded_object_detection(out, classes=[self.prompts], **kw)[0]
        return self._unpack(res)


class OwlV2(_HF):
    default_id = "google/owlv2-base-patch16-ensemble"

    def _load(self, mid):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.proc, self.model = Owlv2Processor.from_pretrained(mid), Owlv2ForObjectDetection.from_pretrained(mid)

    def _detect(self, image, w, h):
        texts = [[f"a photo of a {p}" for p in self.prompts]]
        inputs = self.proc(text=texts, images=image, return_tensors="pt")
        out = self.model(**inputs)
        side = max(w, h)                                    # OWLv2 pads the image to a square
        size = self.torch.tensor([[side, side]])
        try:
            res = self.proc.post_process_grounded_object_detection(
                outputs=out, target_sizes=size, threshold=MIN_SCORE, text_labels=texts)[0]
            names = [n.replace("a photo of a ", "") for n in res["text_labels"]]
        except (AttributeError, TypeError):
            res = self.proc.post_process_object_detection(outputs=out, target_sizes=size, threshold=MIN_SCORE)[0]
            names = [self.prompts[int(i)] for i in res["labels"]]
        boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
        if len(scores):
            keep = _nms(boxes, scores, NMS_IOU)
            boxes, scores, names = boxes[keep], scores[keep], [names[i] for i in keep]
        return boxes, scores, names


class GDino(_HF):
    default_id = "IDEA-Research/grounding-dino-tiny"

    def _load(self, mid):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(mid)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(mid)

    def _detect(self, image, w, h):
        text = " ".join(f"{p.lower()}." for p in self.prompts)          # "car. truck."
        inputs = self.proc(images=image, text=text, return_tensors="pt")
        out = self.model(**inputs)
        kw = dict(text_threshold=MIN_SCORE, target_sizes=[(h, w)])
        try:
            res = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=MIN_SCORE, **kw)[0]
        except TypeError:                                   # older name of the same argument
            res = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=MIN_SCORE, **kw)[0]
        return self._unpack(res)


def load_backend(spec: str, classes: dict[str, list[str]], threads: int = 0):
    """Build a backend from a --backend spec.  Text-prompted backends are prompted with class names."""
    kind, _, arg = spec.partition(":")
    prompts = list(classes)
    if kind == "yolox":
        return YoloX(arg, threads)
    if kind == "yoloe":
        return YoloE(arg, threads)
    if kind == "omdet":                     # omdet | omdet:<model id> | omdet:nq=<decoder queries>
        if arg.startswith("nq="):
            OmDet.num_queries, arg = int(arg[3:]), ""
        return OmDet(arg, prompts, threads)
    if kind == "owlv2":
        return OwlV2(arg, prompts, threads)
    if kind == "gdino":
        return GDino(arg, prompts, threads)
    raise SystemExit(f"unknown backend: {spec}")
