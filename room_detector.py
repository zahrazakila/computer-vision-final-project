"""
room_detector.py: deteksi dan penghitungan banyak aset (CPU / Monitor) dalam satu foto ruangan.
Tahap 1: YOLO (dilatih dari data publik) mencari letak semua kotak CPU dan Monitor.
Tahap 2 (opsional): ViT dari asset_classifier mengecek isi setiap kotak; kotak yang menurut ViT bukan CPU/Monitor dibuang,
dan kelas kotak mengikuti ViT.
"""
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from asset_classifier import load_image

DET_CLASSES = ["CPU", "Monitor"]
SHORT = ["C", "M"]
COLORS = {0: (37, 99, 235), 1: (234, 88, 12)}        # CPU biru, Monitor oranye
NMS_IOU = 0.5
TILE_OVERLAP = 0.25


def merge_duplicates(boxes, scores, iou_thr=0.5, ios_thr=0.8):
    """Buang kotak ganda: kotak yang IoU-nya > iou_thr dengan kotak lain yang lebih yakin, atau (jika ios_thr diisi)
    yang sebagian besar luasnya (> ios_thr) berada di dalam kotak lain, misalnya potongan objek dari mode ruangan luas."""
    if not len(boxes): return np.array([], dtype=int)
    order = np.argsort(-scores); keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in order:
        if keep:
            k = np.array(keep)
            xx1 = np.maximum(boxes[i, 0], boxes[k, 0]); yy1 = np.maximum(boxes[i, 1], boxes[k, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[k, 2]); yy2 = np.minimum(boxes[i, 3], boxes[k, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            iou = inter / (area[i] + area[k] - inter + 1e-9); ios = inter / (np.minimum(area[i], area[k]) + 1e-9)
            if (iou > iou_thr).any() or (ios_thr is not None and (ios > ios_thr).any()): continue
        keep.append(i)
    return np.array(keep, dtype=int)


def tile_origins(W, H, grid, overlap=TILE_OVERLAP):
    """Titik kiri-atas tiap potongan untuk grid g x g dengan overlap tertentu."""
    tw, th = int(np.ceil(W / (grid - (grid - 1) * overlap))), int(np.ceil(H / (grid - (grid - 1) * overlap)))
    xs = np.linspace(0, W - tw, grid).round().astype(int); ys = np.linspace(0, H - th, grid).round().astype(int)
    return [(int(x), int(y)) for y in ys for x in xs], tw, th


def _font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "arialbd.ttf"):
        try: return ImageFont.truetype(f, size)
        except Exception: pass
    try: return ImageFont.load_default(size=size)
    except Exception: return ImageFont.load_default()


def draw(pil, boxes, scores, cls, show_conf=True, header=True):
    """Gambar kotak + ID (C1, M1, ...) + ringkasan jumlah di pojok kiri atas."""
    im = load_image(pil).copy(); d = ImageDraw.Draw(im)
    W, H = im.size; lw = max(2, int(round(max(W, H) / 400))); font = _font(max(12, int(max(W, H) / 70)))
    num = Counter()
    for b, s, c in zip(boxes, scores, cls):
        c = int(c); num[c] += 1; col = COLORS[c]
        x1, y1, x2, y2 = map(float, b)
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        txt = f"{SHORT[c]}{num[c]}" + (f" {s:.2f}" if show_conf else "")
        tb = d.textbbox((0, 0), txt, font=font); tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 2 * lw if y1 - th - 2 * lw > 0 else y1
        d.rectangle([x1, ty, x1 + tw + 2 * lw, ty + th + 2 * lw], fill=col)
        d.text((x1 + lw, ty + lw - tb[1]), txt, fill="white", font=font)
    if header:   # pita ringkasan di atas foto (tidak menutupi objek)
        cl = np.asarray(cls); label = f"CPU: {int((cl == 0).sum())}    Monitor: {int((cl == 1).sum())}"
        big = _font(max(16, int(max(W, H) / 38))); tb = d.textbbox((0, 0), label, font=big)
        bar = tb[3] - tb[1] + 2 * max(8, int(H / 80))
        out = Image.new("RGB", (W, H + bar), (17, 24, 39)); out.paste(im, (0, bar))
        ImageDraw.Draw(out).text((max(8, int(W / 80)), (bar - (tb[3] - tb[1])) // 2 - tb[1]), label, fill="white", font=big)
        im = out
    return im


class RoomCounter:
    def __init__(self, yolo_weights, classifier=None, yolo_conf=0.25, yolo_conf_vit=0.10, vit_min=0.5, relabel=True, imgsz=640,
                 device=None):
        from ultralytics import YOLO
        import torch
        self.yolo = YOLO(str(yolo_weights)); self.clf = classifier
        self.yolo_conf, self.yolo_conf_vit, self.vit_min, self.imgsz = float(yolo_conf), float(yolo_conf_vit), float(vit_min), int(imgsz)
        self.relabel = bool(relabel)
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        cl = classifier.classes if classifier is not None else ["CPU", "Monitor", "Other"]
        self.i_cpu, self.i_mon, self.i_oth = cl.index("CPU"), cl.index("Monitor"), cl.index("Other")

    def _raw(self, pil, conf):
        r = self.yolo.predict(pil, conf=conf, imgsz=self.imgsz, iou=NMS_IOU, agnostic_nms=True, max_det=300,
                              verbose=False, device=self.device)[0]
        b = r.boxes
        return (b.xyxy.cpu().numpy().astype(float).reshape(-1, 4), b.conf.cpu().numpy().astype(float), b.cls.cpu().numpy().astype(int))

    def yolo_boxes(self, pil, conf=0.01, grid=1):
        """Kotak YOLO. grid>=2: foto utuh + g x g potongan (objek kecil di kejauhan menjadi lebih besar)."""
        pil = load_image(pil)
        boxes, scores, cls = self._raw(pil, conf)
        keep = merge_duplicates(boxes, scores, iou_thr=NMS_IOU, ios_thr=None)
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        if grid and grid > 1:
            W, H = pil.size; origins, tw, th = tile_origins(W, H, grid)
            B, S, C = [boxes], [scores], [cls]
            for x0, y0 in origins:
                b, s, c = self._raw(pil.crop((x0, y0, x0 + tw, y0 + th)), conf)
                if not len(b): continue
                b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
                m = max(4, 0.015 * max(tw, th))
                cut = (((x0 > 0) & (b[:, 0] <= x0 + m)) | ((y0 > 0) & (b[:, 1] <= y0 + m)) |
                       ((x0 + tw < W) & (b[:, 2] >= x0 + tw - m)) | ((y0 + th < H) & (b[:, 3] >= y0 + th - m)))
                B.append(b[~cut]); S.append(s[~cut]); C.append(c[~cut])
            boxes, scores, cls = np.concatenate(B), np.concatenate(S), np.concatenate(C)
            keep = merge_duplicates(boxes, scores, iou_thr=NMS_IOU, ios_thr=0.8)
            boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        return boxes, scores, cls

    def vit_probs(self, pil, boxes):
        """Peluang ViT (CPU, Monitor, Other) untuk potongan setiap kotak."""
        if self.clf is None or not len(boxes): return np.zeros((len(boxes), 3), np.float32)
        W, H = pil.size; crops = []
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
            x2, y2 = min(W, max(x1 + 2, int(np.ceil(x2)))), min(H, max(y1 + 2, int(np.ceil(y2))))
            crops.append(pil.crop((x1, y1, x2, y2)))
        return self.clf.predict(crops)

    def combine(self, boxes, scores, cls, probs, yolo_conf, vit_min, relabel=None):
        """Aturan tahap 2: kotak dipakai jika skor YOLO >= yolo_conf dan peluang 'CPU atau Monitor' menurut ViT >= vit_min.
        relabel=True: kelas kotak mengikuti kelas CPU/Monitor yang peluang ViT-nya lebih besar; False: kelas dari YOLO."""
        relabel = self.relabel if relabel is None else relabel
        keep = scores >= yolo_conf
        if probs is None: return boxes[keep], scores[keep], cls[keep]
        keep &= (1 - probs[:, self.i_oth]) >= vit_min
        new_cls = np.where(probs[:, self.i_cpu] >= probs[:, self.i_mon], 0, 1) if relabel else cls
        return boxes[keep], scores[keep], new_cls[keep]

    def detect(self, pil, grid=1, use_vit=True):
        pil = load_image(pil)
        use_vit = bool(use_vit and self.clf is not None)
        b, s, c = self.yolo_boxes(pil, conf=self.yolo_conf_vit if use_vit else self.yolo_conf, grid=grid)
        if use_vit and len(b):
            b, s, c = self.combine(b, s, c, self.vit_probs(pil, b), self.yolo_conf_vit, self.vit_min)
        order = np.lexsort((b[:, 1], b[:, 0], c)) if len(b) else np.array([], dtype=int)
        return b[order], s[order], c[order]

    @staticmethod
    def counts(cls):
        cls = np.asarray(cls); return {n: int((cls == i).sum()) for i, n in enumerate(DET_CLASSES)}
