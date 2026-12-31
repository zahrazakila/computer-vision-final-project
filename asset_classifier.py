"""
asset_classifier.py: modul klasifikasi foto aset IT (CPU / Monitor / Lainnya) dengan ViT-B/16 hasil fine-tuning.
Dipakai oleh notebook (pengecekan) dan oleh aplikasi (app.py). Model dimuat dari folder lokal, tanpa koneksi internet.
"""
import json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from PIL import Image, ImageOps
from transformers import ViTConfig, ViTModel
try:                                                     # foto iPhone (HEIC/HEIF)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

NAMA = {"CPU": "CPU", "Monitor": "Monitor", "Other": "Lainnya"}   # nama kategori yang tampil di aplikasi


def load_image(src):
    """Buka foto dan putar sesuai EXIF (foto HP sering tersimpan miring)."""
    im = src if isinstance(src, Image.Image) else Image.open(src)
    return ImageOps.exif_transpose(im).convert("RGB")


class _ViTNet(nn.Module):
    """Arsitektur sama dengan saat training: encoder ViT -> CLS token -> Dropout -> Dense(3)."""
    def __init__(self, cfg, n_classes, p_drop):
        super().__init__()
        self.vit = ViTModel(cfg, add_pooling_layer=False)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(cfg.hidden_size, n_classes))
    def forward(self, x):
        return self.head(self.vit(pixel_values=x).last_hidden_state[:, 0])


class AssetClassifier:
    def __init__(self, model_dir, device=None):
        d = Path(model_dir); card = json.load(open(d/"model_card.json"))
        self.classes = card["classes"]
        self.mean = np.array(card["mean"], np.float32); self.std = np.array(card["std"], np.float32)
        self.crop, self.size = int(card["crop_size"]), int(card["input_size"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = _ViTNet(ViTConfig.from_json_file(str(d/"config.json")), len(self.classes), float(card.get("head_dropout", 0.2)))
        sd = torch.load(d/"vit_aset.pt", map_location="cpu")
        self.net.load_state_dict({k: v.float() for k, v in sd.items()})
        self.net.to(self.device).eval()

    def _tensor(self, im):
        # preprocessing sama dengan data training: resize ke 128x128 (ukuran crop dataset), lalu 224x224, normalisasi
        im = load_image(im).resize((self.crop, self.crop), Image.BILINEAR).resize((self.size, self.size), Image.BILINEAR)
        a = (np.asarray(im, np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(a.transpose(2, 0, 1).copy())

    @torch.no_grad()
    def predict(self, images, batch=32):
        """images: list foto (path atau PIL). Return array peluang (N, 3) dengan urutan self.classes."""
        out = []
        for i in range(0, len(images), batch):
            x = torch.stack([self._tensor(im) for im in images[i:i + batch]]).to(self.device)
            out.append(self.net(x).float().softmax(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)

    def label(self, prob):
        """Kategori (nama tampilan) dan keyakinan dari satu baris peluang."""
        k = int(np.argmax(prob)); return NAMA[self.classes[k]], float(prob[k])
