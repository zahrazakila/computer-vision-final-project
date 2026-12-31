"""
app.py: aplikasi web stock opname aset IT (Gradio).
Petugas memotret aset satu per satu -> sistem menebak kategori (CPU / Monitor / Lainnya) -> petugas mengecek -> disimpan ke rekap
-> rekap jumlah per lokasi dan kategori diunduh sebagai Excel.
Mode foto ruangan (jika folder model_yolo/ ada): YOLO mencari semua CPU dan Monitor di satu foto, ViT mengecek setiap kotak.
Jalankan di laptop:  pip install -r requirements.txt  lalu  python app.py  (buka http://127.0.0.1:7860)
"""
import os, json, time, tempfile
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
import gradio as gr
from asset_classifier import AssetClassifier, load_image, NAMA

MODEL_DIR = os.environ.get("ASET_MODEL_DIR", str(Path(__file__).resolve().parent/"model_vit"))
CLF = AssetClassifier(MODEL_DIR)
LOW_CONF = float(os.environ.get("ASET_LOW_CONF", 0.60))        # keyakinan di bawah ini ditandai "Perlu dicek"
KATEGORI = ["CPU", "Monitor", "Lainnya"]
REKAP_COLS = ["Waktu", "Lokasi", "File", "Prediksi sistem", "Keyakinan (%)", "Status", "Kategori akhir"]

# ---- mode foto ruangan (opsional): aktif jika model deteksi tersedia ----
ROOM, ROOM_USE_VIT, draw_boxes = None, True, None
_ROOM_CFG = Path(__file__).resolve().parent/"model_yolo"/"room_config.json"
if _ROOM_CFG.exists():
    try:
        from room_detector import RoomCounter, draw as draw_boxes
        _rc = json.load(open(_ROOM_CFG))
        ROOM = RoomCounter(_ROOM_CFG.parent/_rc["weights"], CLF, yolo_conf=_rc["yolo_conf"], yolo_conf_vit=_rc["yolo_conf_vit"],
                           vit_min=_rc["vit_min"], relabel=_rc.get("relabel", True), imgsz=_rc.get("imgsz", 640))
        ROOM_USE_VIT = bool(_rc.get("use_vit", True))
    except Exception as e:
        print("Mode foto ruangan tidak aktif:", str(e)[:200])


def _status(conf): return "Perlu dicek" if conf < LOW_CONF else "OK"


def _ringkas(rekap):
    """Jumlah aset per lokasi dan kategori (berdasarkan kategori akhir setelah dicek petugas)."""
    if not rekap: return pd.DataFrame(columns=["Lokasi"] + KATEGORI + ["Total aset (CPU + Monitor)"])
    df = pd.DataFrame(rekap, columns=REKAP_COLS)
    t = df.pivot_table(index="Lokasi", columns="Kategori akhir", values="File", aggfunc="count", fill_value=0)
    t = t.reindex(columns=KATEGORI, fill_value=0)
    t["Total aset (CPU + Monitor)"] = t["CPU"] + t["Monitor"]
    t.loc["TOTAL"] = t.sum()
    return t.reset_index()


# ------------------------------------------------------------------ satu foto
def klasifikasi(img):
    if img is None: return None, "Ambil atau unggah foto aset dulu.", gr.update(value=None), None
    t0 = time.time(); prob = CLF.predict([img])[0]; secs = time.time() - t0
    lab, conf = CLF.label(prob)
    info = (f"**Prediksi: {lab}** (keyakinan {conf*100:.1f}%, {secs:.2f} detik). "
            + ("Keyakinan rendah, cek ulang kategorinya sebelum disimpan." if conf < LOW_CONF else "Jika sudah sesuai, klik Simpan ke rekap."))
    conf_dict = {NAMA[c]: float(p) for c, p in zip(CLF.classes, prob)}
    return conf_dict, info, gr.update(value=lab), {"prob": prob.tolist(), "secs": secs}


def simpan_satu(img, lokasi, kategori, hasil, rekap, nama_file):
    if img is None or not hasil: return rekap, _tabel(rekap), _ringkas(rekap), "Belum ada hasil klasifikasi untuk disimpan."
    lab, conf = CLF.label(np.array(hasil["prob"]))
    rekap = rekap + [[datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (lokasi or "-").strip() or "-", nama_file or f"foto_{len(rekap)+1}",
                      lab, round(conf * 100, 1), _status(conf), kategori or lab]]
    return rekap, _tabel(rekap), _ringkas(rekap), f"Tersimpan ({len(rekap)} foto di rekap)."


def _tabel(rekap): return pd.DataFrame(rekap, columns=REKAP_COLS)


# ------------------------------------------------------------------ banyak foto
def proses_banyak(files):
    if not files: return pd.DataFrame(columns=["File", "Prediksi sistem", "Keyakinan (%)", "Status", "Kategori akhir"]), ""
    paths = [f if isinstance(f, str) else f.name for f in files]
    t0 = time.time(); probs = CLF.predict([load_image(p) for p in paths]); secs = time.time() - t0
    rows = []
    for p, pr in zip(paths, probs):
        lab, conf = CLF.label(pr); rows.append([Path(p).name, lab, round(conf * 100, 1), _status(conf), lab])
    df = pd.DataFrame(rows, columns=["File", "Prediksi sistem", "Keyakinan (%)", "Status", "Kategori akhir"])
    n_cek = int((df.Status == "Perlu dicek").sum())
    info = (f"{len(df)} foto diproses dalam {secs:.1f} detik. CPU: {(df['Kategori akhir'] == 'CPU').sum()}, "
            f"Monitor: {(df['Kategori akhir'] == 'Monitor').sum()}, Lainnya: {(df['Kategori akhir'] == 'Lainnya').sum()}. "
            f"{n_cek} foto perlu dicek. Kolom 'Kategori akhir' bisa diubah sebelum disimpan.")
    return df, info


def simpan_banyak(df, lokasi, rekap):
    if df is None or len(df) == 0: return rekap, _tabel(rekap), _ringkas(rekap), "Belum ada hasil untuk disimpan."
    df = pd.DataFrame(df); now = datetime.now().strftime("%Y-%m-%d %H:%M:%S"); lok = (lokasi or "-").strip() or "-"
    new = []
    for _, r in df.iterrows():
        kat = str(r["Kategori akhir"]).strip().capitalize()
        kat = kat if kat in KATEGORI else str(r["Prediksi sistem"])
        new.append([now, lok, r["File"], r["Prediksi sistem"], float(r["Keyakinan (%)"]), r["Status"], kat])
    rekap = rekap + new
    return rekap, _tabel(rekap), _ringkas(rekap), f"{len(new)} foto disimpan ke rekap lokasi {lok}."


# ------------------------------------------------------------------ foto ruangan
def hitung_ruangan(img, luas, pakai_vit):
    if ROOM is None: return None, "Mode foto ruangan belum aktif (model deteksi belum tersedia).", None, None, None
    if img is None: return None, "Ambil atau unggah foto ruangan dulu.", None, None, None
    t0 = time.time(); b, s, c = ROOM.detect(img, grid=2 if luas else 1, use_vit=pakai_vit); secs = time.time() - t0
    n = ROOM.counts(c)
    info = (f"**CPU: {n['CPU']} | Monitor: {n['Monitor']}** ({secs:.1f} detik). Cek kotak di gambar. Jika ada unit yang terlewat atau "
            "kotak yang salah, ubah angka CPU/Monitor aktual sebelum menyimpan.")
    return draw_boxes(img, b, s, c, show_conf=False), info, {"cls": c.tolist(), "scores": s.tolist()}, n["CPU"], n["Monitor"]


def simpan_ruangan(lokasi, nama, hasil, cpu_akt, mon_akt, rekap):
    """Setiap kotak menjadi satu baris rekap. Selisih dengan jumlah aktual dicatat sebagai unit ditambah/dihapus petugas."""
    if not hasil: return rekap, _tabel(rekap), _ringkas(rekap), "Belum ada hasil deteksi untuk disimpan."
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S"); lok = (lokasi or "-").strip() or "-"
    nama = (nama or "").strip() or f"ruangan_{len(rekap) + 1}"
    cls, sc = np.array(hasil["cls"], int), np.array(hasil["scores"], float); new = []
    for k, (kat, akt) in enumerate((("CPU", cpu_akt), ("Monitor", mon_akt))):
        idx = np.where(cls == k)[0]; idx = idx[np.argsort(-sc[idx])]
        akt = len(idx) if akt is None else max(0, int(akt))
        for j, i in enumerate(idx):
            hapus = j >= akt                                    # kelebihan: kotak dengan skor terendah dianggap salah
            new.append([now, lok, f"{nama} #{kat[0]}{j + 1}", kat, round(sc[i] * 100, 1),
                        "Dihapus petugas" if hapus else _status(sc[i]), "Bukan aset (dihapus)" if hapus else kat])
        for j in range(len(idx), akt):                          # kekurangan: unit terlewat ditambahkan petugas
            new.append([now, lok, f"{nama} +{kat[0]}{j + 1 - len(idx)}", "(terlewat)", 0.0, "Ditambah petugas", kat])
    rekap = rekap + new
    return rekap, _tabel(rekap), _ringkas(rekap), f"Tersimpan: {len(new)} baris dari foto {nama}."


# ------------------------------------------------------------------ rekap
def unduh_excel(rekap):
    if not rekap: return None
    path = Path(tempfile.gettempdir())/f"rekap_stock_opname_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    with pd.ExcelWriter(path) as w:
        _ringkas(rekap).to_excel(w, sheet_name="Jumlah per lokasi", index=False)
        _tabel(rekap).to_excel(w, sheet_name="Detail per foto", index=False)
    return str(path)


def hapus_terakhir(rekap):
    rekap = rekap[:-1] if rekap else rekap
    return rekap, _tabel(rekap), _ringkas(rekap)


PANDUAN = """
### Cara memakai
1. Isi **Lokasi** (misalnya *Lantai 3 - Ruang Finance*).
2. **Satu foto:** ambil foto satu aset (kamera HP atau unggah), lalu klik **Klasifikasi**. Cek kategori yang ditebak sistem. Jika salah,
   ganti di pilihan **Kategori akhir**, lalu klik **Simpan ke rekap**.
3. **Banyak foto:** unggah semua foto aset di satu lokasi sekaligus, klik **Proses**, cek kolom **Kategori akhir** (bisa diubah),
   lalu klik **Simpan semua ke rekap**.
4. **Foto ruangan:** foto satu deret meja/ruangan, klik **Hitung**. Sistem memberi kotak dan menghitung CPU dan Monitor. Cek gambarnya,
   ubah angka **CPU aktual / Monitor aktual** jika ada yang terlewat atau salah, lalu **Simpan ke rekap**.
5. Buka tab **Rekap** untuk melihat jumlah per lokasi dan kategori, lalu klik **Unduh Excel**.

### Tips foto
* Satu foto berisi **satu aset** dan aset terlihat jelas, memenuhi sebagian besar foto (potong/crop jika perlu).
* Hindari foto terlalu gelap atau buram. Monitor boleh menyala atau mati.
* Foto dengan keyakinan di bawah 60% ditandai **Perlu dicek**.
* Kategori **Lainnya** (keyboard, kursi, printer, dll.) tidak dihitung sebagai CPU/Monitor.
"""

with gr.Blocks(title="Stock Opname Aset IT") as demo:
    gr.Markdown("# Stock Opname Aset IT\nMenghitung CPU dan Monitor dari foto ruangan, atau mengklasifikasi foto satu aset (CPU / Monitor / Lainnya) dengan Vision Transformer, lengkap dengan rekap jumlah per lokasi.")
    rekap = gr.State([])
    lokasi = gr.Textbox(label="Lokasi", placeholder="mis. Lantai 3 - Ruang Finance")
    with gr.Tab("Foto ruangan"):
        if ROOM is None: gr.Markdown("_Mode ini aktif jika folder `model_yolo/` (model deteksi) tersedia._")
        with gr.Row():
            with gr.Column():
                img_r = gr.Image(type="pil", label="Foto ruangan", sources=["upload", "webcam", "clipboard"])
                nama_r = gr.Textbox(label="Nama foto (opsional)")
                luas = gr.Checkbox(label="Mode ruangan luas (foto dipotong 2×2, untuk unit kecil di kejauhan)", value=False)
                pakai_vit = gr.Checkbox(label="Cek ulang setiap kotak dengan ViT", value=ROOM_USE_VIT)
                btn_r = gr.Button("Hitung", variant="primary")
            with gr.Column():
                out_r = gr.Image(type="pil", label="Hasil deteksi")
                info_r = gr.Markdown()
                with gr.Row():
                    cpu_akt = gr.Number(label="CPU aktual", precision=0); mon_akt = gr.Number(label="Monitor aktual", precision=0)
                hasil_r = gr.State(None)
                btn_simpan_r = gr.Button("Simpan ke rekap"); msg3 = gr.Markdown()
    with gr.Tab("Satu foto"):
        gr.Markdown("_Untuk foto **satu aset**. Foto ruangan berisi banyak aset: pakai tab **Foto ruangan**._")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Foto aset", sources=["upload", "webcam", "clipboard"])
                nama_file = gr.Textbox(label="Nama / kode aset (opsional)")
                btn = gr.Button("Klasifikasi", variant="primary")
            with gr.Column():
                out_label = gr.Label(label="Hasil", num_top_classes=3)
                out_info = gr.Markdown()
                kategori = gr.Dropdown(KATEGORI, label="Kategori akhir (ubah jika prediksi salah)")
                hasil = gr.State(None)
                btn_simpan = gr.Button("Simpan ke rekap")
                msg1 = gr.Markdown()
    with gr.Tab("Banyak foto"):
        files = gr.File(label="Foto-foto aset di satu lokasi", file_count="multiple", file_types=["image"])
        btn_proses = gr.Button("Proses", variant="primary")
        info_banyak = gr.Markdown()
        tabel_banyak = gr.Dataframe(label="Hasil per foto", interactive=True, wrap=True)
        btn_simpan_banyak = gr.Button("Simpan semua ke rekap")
        msg2 = gr.Markdown()
    with gr.Tab("Rekap"):
        ringkas = gr.Dataframe(label="Jumlah per lokasi dan kategori", interactive=False)
        detail = gr.Dataframe(label="Detail per foto", interactive=False, wrap=True)
        with gr.Row():
            btn_excel = gr.Button("Unduh Excel", variant="primary"); btn_undo = gr.Button("Hapus baris terakhir")
        file_excel = gr.File(label="File Excel")
    with gr.Tab("Panduan"):
        gr.Markdown(PANDUAN)

    btn.click(klasifikasi, img, [out_label, out_info, kategori, hasil])
    btn_simpan.click(simpan_satu, [img, lokasi, kategori, hasil, rekap, nama_file], [rekap, detail, ringkas, msg1])
    btn_proses.click(proses_banyak, files, [tabel_banyak, info_banyak])
    btn_simpan_banyak.click(simpan_banyak, [tabel_banyak, lokasi, rekap], [rekap, detail, ringkas, msg2])
    btn_r.click(hitung_ruangan, [img_r, luas, pakai_vit], [out_r, info_r, hasil_r, cpu_akt, mon_akt])
    btn_simpan_r.click(simpan_ruangan, [lokasi, nama_r, hasil_r, cpu_akt, mon_akt, rekap], [rekap, detail, ringkas, msg3])
    btn_excel.click(unduh_excel, rekap, file_excel)
    btn_undo.click(hapus_terakhir, rekap, [rekap, detail, ringkas])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("ASET_SHARE", "0") == "1")
