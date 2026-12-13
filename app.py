"""Text-based table extraction — fast for digital PDFs (Book1.pdf)."""
import re
import pdfplumber
import pandas as pd

DEV_RE  = re.compile(r"^[A-Za-z]{1,4}\d{0,3}$")
TERM_RE = re.compile(r"^-?(?:[A-Za-z]{1,3})?\d{1,3}[A-Za-z]?$")
LINE_RE = re.compile(
    r"^([A-Za-z]{1,4}\d{0,3})\s+(-?[A-Za-z0-9]{1,8})\s+"
    r"([A-Za-z]{1,4}\d{0,3})\s+(-?[A-Za-z0-9]{1,8})$"
)


def clean(x):
    if x is None:
        return ""
    x = str(x).replace("\n", " ").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", x).strip()


def is_header(cells):
    j = " ".join(cells).lower()
    return ("source" in j and "destination" in j) or \
           ("device" in j and "terminal" in j)


def validate(r):
    ok = (DEV_RE.match(r["source_device"]) and
          TERM_RE.match(r["source_terminal"]) and
          DEV_RE.match(r["destination_device"]) and
          TERM_RE.match(r["destination_terminal"]))
    return "OK" if ok else "CHECK"


TABLE_SETTINGS = [
    {},
    {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
    {"vertical_strategy": "text", "horizontal_strategy": "text",
     "text_tolerance": 2, "intersection_tolerance": 4},
]


def extract_connections(pdf_path):
    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            tables = []
            for st in TABLE_SETTINGS:
                try:
                    t = page.extract_tables(st) if st else page.extract_tables()
                except Exception:
                    t = []
                tables = [x for x in t if x and max(len(r) for r in x) >= 4]
                if tables:
                    break

            if tables:
                for tbl in tables:
                    for raw in tbl:
                        cells = [clean(c) for c in (raw or [])]
                        if len(cells) < 4 or is_header(cells):
                            continue
                        rec = dict(zip(
                            ["source_device", "source_terminal",
                             "destination_device", "destination_terminal"],
                            cells[:4]))
                        if not all(rec.values()):
                            continue
                        rec["page"] = pno
                        rec["flag"] = validate(rec)
                        rows.append(rec)
            else:
                txt = page.extract_text() or ""
                for line in txt.splitlines():
                    m = LINE_RE.match(clean(line))
                    if m:
                        rec = dict(zip(
                            ["source_device", "source_terminal",
                             "destination_device", "destination_terminal"],
                            m.groups()))
                        rec["page"] = pno
                        rec["flag"] = validate(rec)
                        rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["source_device", "source_terminal",
                                    "destination_device", "destination_terminal"])
    return df.sort_values("page", kind="stable").reset_index(drop=True)
    """
OCR pipeline: PDF → images → preprocess → cell detection → per-cell OCR.
Plus labels-only mode for diagram pages.
"""
import re
import numpy as np
import pandas as pd
import cv2
import pytesseract
from pdf2image import convert_from_path

# Windows par Tesseract ka path (Linux/Mac/Streamlit Cloud par COMMENTED rakhein):
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

DEV_RE  = re.compile(r"^[A-Za-z]{1,4}\d{0,3}$")
TERM_RE = re.compile(r"^-?(?:[A-Za-z]{1,3})?\d{1,3}[A-Za-z]?$")
LINE_RE = re.compile(
    r"^([A-Za-z]{1,4}\d{0,3})\s+(-?[A-Za-z0-9]{1,8})\s+"
    r"([A-Za-z]{1,4}\d{0,3})\s+(-?[A-Za-z0-9]{1,8})$"
)
LABEL_RE = re.compile(r"[A-Za-z]{1,4}\d{1,3}-[A-Za-z0-9]{1,6}")

CFG_CELL  = r"--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-."
CFG_BLOCK = r"--oem 3 --psm 6"


def preprocess(img, upscale=2.0):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    if upscale != 1.0:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale,
                          interpolation=cv2.INTER_CUBIC)
    try:
        gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    except Exception:
        pass
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th, upscale


def detect_cells(th):
    inv = 255 - th
    h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    h_l = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_k, iterations=2)
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
    v_l = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_k, iterations=2)
    grid = cv2.add(h_l, v_l)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 40 < w < th.shape[1] * 0.95 and h > 20:
            cells.append((x, y, w, h))
    return cells


def group_rows(cells, y_tol=20, min_cols=4):
    cells = sorted(cells, key=lambda b: (b[1], b[0]))
    rows = []
    for c in cells:
        cy = c[1] + c[3] // 2
        placed = False
        for r in rows:
            if abs(r[0] - cy) < y_tol * 3:
                r[1].append(c)
                placed = True
                break
        if not placed:
            rows.append([cy, [c]])
    out = []
    for _, row in sorted(rows, key=lambda r: r[0]):
        rs = sorted(row, key=lambda c: c[0])
        if len(rs) >= min_cols:
            out.append(rs)
    return out


def ocr_cell(th, box, scale=2.0):
    x, y, w, h = box
    pad = int(8 * scale)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(th.shape[1], x + w + pad), min(th.shape[0], y + h + pad)
    roi = 255 - th[y1:y2, x1:x2]
    roi = cv2.copyMakeBorder(roi, 15, 15, 15, 15,
                             cv2.BORDER_CONSTANT, value=255)
    try:
        txt = pytesseract.image_to_string(roi, config=CFG_CELL)
    except Exception:
        return ""
    return re.sub(r"\s+", "", txt).strip()


def parse_row(texts, page):
    if len(texts) < 4:
        return None
    a, b, c, d = texts[:4]
    if not (DEV_RE.match(a) and DEV_RE.match(c)):
        return None
    if not (TERM_RE.match(b) and TERM_RE.match(d)):
        return None
    return {"source_device": a, "source_terminal": b,
            "destination_device": c, "destination_terminal": d,
            "page": page, "flag": "OK"}


def extract_ocr_table(pdf_path, dpi=300):
    images = convert_from_path(pdf_path, dpi=dpi)
    rows = []
    for pno, pil in enumerate(images, 1):
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        th, scale = preprocess(img, upscale=2.0)
        cells = detect_cells(th)
        for row_cells in group_rows(cells):
            texts = [ocr_cell(th, c, scale) for c in row_cells]
            rec = parse_row(texts, pno)
            if rec:
                rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates(
        subset=["source_device", "source_terminal",
                "destination_device", "destination_terminal"]
    ).reset_index(drop=True)


def extract_ocr_fullpage(pdf_path, dpi=300):
    images = convert_from_path(pdf_path, dpi=dpi)
    rows = []
    for pno, pil in enumerate(images, 1):
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        th, _ = preprocess(img, upscale=2.0)
        txt = pytesseract.image_to_string(255 - th, config=CFG_BLOCK)
        for line in txt.splitlines():
            m = LINE_RE.match(re.sub(r"\s+", " ", line).strip())
            if not m:
                continue
            rec = dict(zip(
                ["source_device", "source_terminal",
                 "destination_device", "destination_terminal"],
                m.groups()))
            rec["page"] = pno
            rec["flag"] = "OK"
            rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates(
        subset=["source_device", "source_terminal",
                "destination_device", "destination_terminal"]
    ).reset_index(drop=True)


def extract_labels_ocr(pdf_path, dpi=300):
    images = convert_from_path(pdf_path, dpi=dpi)
    labels = []
    for pno, pil in enumerate(images, 1):
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        th, _ = preprocess(img, upscale=2.0)
        txt = pytesseract.image_to_string(255 - th, config=CFG_BLOCK)
        for tok in LABEL_RE.findall(txt):
            labels.append({"page": pno, "label": tok})
    return pd.DataFrame(labels).drop_duplicates()
    from extract_connections import extract_connections
from ocr_extractor import extract_ocr_table, extract_ocr_fullpage


def extract_any(pdf_path, dpi=300, mode="Auto"):
    """
    mode values (exact match with app.py):
      'Auto' | 'Table OCR' | 'Full-page OCR' | 'Text only'
    """
    if mode == "Auto":
        try:
            df = extract_connections(pdf_path)
            if not df.empty and df["flag"].eq("OK").mean() >= 0.8:
                df["via"] = "text"
                return df
        except Exception:
            pass
        df = extract_ocr_table(pdf_path, dpi=dpi)
        if not df.empty:
            df["via"] = "table-ocr"
            return df
        df = extract_ocr_fullpage(pdf_path, dpi=dpi)
        if not df.empty:
            df["via"] = "full-ocr"
        return df

    if mode == "Text only":
        return extract_connections(pdf_path)
    if mode == "Table OCR":
        return extract_ocr_table(pdf_path, dpi=dpi)
    if mode == "Full-page OCR":
        return extract_ocr_fullpage(pdf_path, dpi=dpi)
    raise ValueError(f"Unknown mode: {mode}")
    import io
import pandas as pd
import streamlit as st
from hybrid_extractor import extract_any
from ocr_extractor import extract_labels_ocr

st.set_page_config(page_title="Panel Wiring OCR", layout="wide")
st.title("⚡ Panel Wiring OCR Extractor")
st.caption("Scanned ya digital PDF dono — connections aur labels nikalta hai.")

with st.sidebar:
    st.header("⚙ Settings")
    dpi = st.slider("OCR DPI", 150, 400, 300, 50)
    mode = st.radio("Extraction mode",
                    ["Auto", "Table OCR", "Full-page OCR",
                     "Text only", "Labels only (diagrams)"])

files = st.file_uploader("PDF(s) upload karein", type=["pdf"],
                         accept_multiple_files=True)

if files:
    conn_frames, label_frames = [], []
    for f in files:
        with st.spinner(f"Processing: {f.name} (mode={mode})"):
            path = f"tmp_{f.name}"
            with open(path, "wb") as fh:
                fh.write(f.getbuffer())

            if mode in ("Auto", "Table OCR", "Full-page OCR", "Text only"):
                df = extract_any(path, dpi=dpi, mode=mode)
                if not df.empty:
                    df.insert(0, "file", f.name)
                    conn_frames.append(df)

            if mode in ("Labels only (diagrams)", "Auto"):
                lb = extract_labels_ocr(path, dpi=dpi)
                if not lb.empty:
                    lb.insert(0, "file", f.name)
                    label_frames.append(lb)

    if conn_frames:
        conn = pd.concat(conn_frames, ignore_index=True)
        st.subheader(f"🔗 Connections — {len(conn)} rows")
        st.dataframe(conn, use_container_width=True, height=420)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            conn.to_excel(xl, sheet_name="Connections", index=False)
        st.download_button("⬇ Connections (Excel)", buf.getvalue(),
                           "connections.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("⬇ Connections (CSV)",
                           conn.to_csv(index=False).encode("utf-8"),
                           "connections.csv", "text/csv")

    if label_frames:
        labels = pd.concat(label_frames, ignore_index=True)
        st.subheader(f"🏷️ Terminal Labels — {len(labels)} unique")
        st.dataframe(labels, use_container_width=True, height=280)

        buf2 = io.BytesIO()
        with pd.ExcelWriter(buf2, engine="openpyxl") as xl:
            labels.to_excel(xl, sheet_name="Labels", index=False)
        st.download_button("⬇ Labels (Excel)", buf2.getvalue(), "labels.xlsx")

    if not conn_frames and not label_frames:
        st.error("Kuch nahi mila — DPI barha kar dekhein, ya 'Table OCR' mode try karein.")
        pdfplumber==0.11.4
pandas==2.2.2
openpyxl==3.1.2
streamlit==1.36.0
pytesseract==0.3.13
pdf2image==1.17.0
opencv-python-headless==4.10.0.84
numpy==1.26.4
tesseract-ocr
tesseract-ocr-eng
poppler-utils
libgl1
libglib2.0-0
{
  "name": "Panel Wiring OCR",
  "image": "mcr.microsoft.com/devcontainers/python:3.11",
  "postCreateCommand": "sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng poppler-utils libgl1 libglib2.0-0 && pip install -r requirements.txt",
  "forwardPorts": [8501],
  "portsAttributes": {
    "8501": { "label": "Streamlit App", "onAutoForward": "openBrowser" }
  }
}
__pycache__/
*.pyc
tmp_*.pdf
connections.*
labels.*
*.xlsx
*.csv
*.json
.DS_Store
venv/
.streamlit/secrets.toml
# Panel Wiring OCR Extractor

Scanned/digital wiring PDFs se electrical connections aur terminal labels extract karta hai.

## Features
- 📄 Text-based PDFs → instant extraction
- 🔍 Scanned PDFs → Tesseract OCR
- 🏷️ Diagram pages → terminal labels
- 📊 Export: Excel / CSV
- 🌐 Streamlit UI

## Run in Codespaces
1. Code → Codespaces → Create
2. `streamlit run app.py`

## Run locally
```bash
pip install -r requirements.txt
sudo apt install tesseract-ocr poppler-utils
streamlit run app.py
