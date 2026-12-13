import io
import re
import pandas as pd
import streamlit as st
from PIL import Image

# OCR imports
try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_OK = True
except ImportError:
    OCR_OK = False

st.set_page_config(page_title="Panel Wiring Extractor", layout="wide")
st.title("Panel Wiring Extractor")
st.caption("Upload a wiring diagram PDF (like PNL-201-1.pdf) — extracts connections via OCR")

# Patterns to look for in OCR text
CONN_LINE = re.compile(
    r"^\s*([A-D]\d{2,3})\s*-\s*([A-Za-z0-9.\-]+(?:\s*-\s*[A-Za-z0-9.\-]+)*)\s*$"
)
BLOCK_MAP = {"A": "AA", "B": "BA", "C": "CA", "D": "DA"}


def parse_dest(dest):
    """Parse destination like RB.4, EC21, EA-TB4, A2"""
    dest = dest.strip().replace(" ", "")
    if not dest:
        return None
    m = re.match(r"^([A-Z]{1,4})[.\-]?([0-9A-Za-z]*)$", dest)
    if m:
        return m.group(1), m.group(2) or "-"
    return dest, "-"


def parse_conn_line(line):
    """Parse 'A01-A2-RB.4' → rows"""
    m = CONN_LINE.match(line)
    if not m:
        return []
    src_term = m.group(1).strip()
    rest = m.group(2)
    # split carefully: keep tokens like RB.4, EA-TB4 as single units
    # treat single-token segments like A2, A5 as internal terminals
    parts = re.findall(r"[A-Za-z]{1,4}[.\-]?[A-Za-z0-9]*", rest)
    if not parts:
        return []

    src_prefix = src_term[0]
    src_dev = BLOCK_MAP.get(src_prefix, src_prefix)

    rows = []
    for part in parts:
        d = parse_dest(part)
        if not d:
            continue
        dest_dev, dest_term = d
        rows.append({
            "source_device": src_dev,
            "source_terminal": "-" + src_term,
            "destination_device": dest_dev,
            "destination_terminal": dest_term,
        })
    return rows


def ocr_pdf(pdf_bytes, dpi=300):
    """Convert PDF to images → OCR → extract connection lines"""
    images = convert_from_path(io.BytesIO(pdf_bytes), dpi=dpi)
    all_rows = []
    raw_lines = []

    for pno, pil in enumerate(images, 1):
        # Upscale for better small-text OCR
        img = pil.convert("L").resize(
            (pil.width * 2, pil.height * 2), Image.LANCZOS
        )
        txt = pytesseract.image_to_string(
            img, config="--oem 3 --psm 6"
        )
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            if re.match(r"^[A-D]\d{2,3}-", line):
                raw_lines.append({"page": pno, "raw": line})
                for r in parse_conn_line(line):
                    r["page"] = pno
                    all_rows.append(r)

    return pd.DataFrame(all_rows), pd.DataFrame(raw_lines)


# ---------- UI ----------
if not OCR_OK:
    st.error(
        "OCR packages missing. Add to requirements.txt:\n"
        "```\npytesseract\npdf2image\nopencv-python-headless\npillow\n```\n"
        "And packages.txt:\n"
        "```\npoppler-utils\ntesseract-ocr\ntesseract-ocr-eng\n```"
    )
    st.stop()

dpi = st.sidebar.slider("OCR DPI", 200, 400, 300, 50)

files = st.file_uploader("Upload wiring diagram PDF(s)", type=["pdf"],
                         accept_multiple_files=True)

if files:
    all_conn, all_raw = [], []
    for f in files:
        with st.spinner(f"OCR: {f.name} (DPI={dpi}) — may take 30-60s..."):
            data = f.read()
            try:
                df, raw = ocr_pdf(data, dpi=dpi)
            except Exception as e:
                st.error(f"{f.name}: {e}")
                continue
            if not df.empty:
                df.insert(0, "file", f.name)
                all_conn.append(df)
            if not raw.empty:
                raw.insert(0, "file", f.name)
                all_raw.append(raw)

    if all_conn:
        out = pd.concat(all_conn, ignore_index=True)
        out = out.drop_duplicates(
            subset=["source_device", "source_terminal",
                    "destination_device", "destination_terminal"]
        ).reset_index(drop=True)

        st.subheader(f"Connections parsed: {len(out)}")
        st.dataframe(out, width="stretch", height=420)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            out.to_excel(xl, sheet_name="Connections", index=False)
        st.download_button("Download Excel", buf.getvalue(), "connections.xlsx")

    if all_raw:
        raw = pd.concat(all_raw, ignore_index=True)
        with st.expander(f"Raw OCR lines (verify): {len(raw)}"):
            st.dataframe(raw, width="stretch", height=300)
            st.download_button("Download raw lines CSV",
                               raw.to_csv(index=False).encode("utf-8"),
                               "raw_lines.csv", "text/csv")

    if not all_conn and not all_raw:
        st.error("Kuch nahi mila. DPI barha kar dekhein (400).")
