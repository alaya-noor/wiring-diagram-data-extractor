import io
import re
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Panel Wiring Extractor", layout="wide")
st.title("Panel Wiring Extractor")
st.caption("Upload a PDF to extract wiring connection tables")

DEV_RE = re.compile(r"^[A-Za-z]{1,4}\d{0,3}$")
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


def extract_pdfplumber(pdf_bytes):
    import pdfplumber
    rows = []
    settings = [
        {},
        {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
        {"vertical_strategy": "text", "horizontal_strategy": "text",
         "text_tolerance": 2, "intersection_tolerance": 4},
    ]
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            tables = []
            for cfg in settings:
                try:
                    t = page.extract_tables(cfg) if cfg else page.extract_tables()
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


def extract_pymupdf(pdf_bytes):
    import pymupdf
    rows = []
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        for pno, page in enumerate(doc, 1):
            txt = page.get_text()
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
    finally:
        doc.close()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates(subset=["source_device", "source_terminal",
                                      "destination_device", "destination_terminal"]).reset_index(drop=True)


st.sidebar.header("Settings")
method = st.sidebar.radio(
    "Extraction method",
    ["Auto", "pdfplumber (text tables)", "pymupdf (text fallback)"]
)

files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

if files:
    frames = []
    for f in files:
        with st.spinner(f"Processing {f.name}..."):
            data = f.read()
            df = pd.DataFrame()
            errors = []

            if method in ("Auto", "pdfplumber (text tables)"):
                try:
                    df = extract_pdfplumber(data)
                except Exception as e:
                    errors.append(f"pdfplumber error: {e}")

            if df.empty and method in ("Auto", "pymupdf (text fallback)"):
                try:
                    df = extract_pymupdf(data)
                except Exception as e:
                    errors.append(f"pymupdf error: {e}")

            if not df.empty:
                df.insert(0, "file", f.name)
                frames.append(df)
            elif errors:
                st.warning(f"{f.name}: " + " | ".join(errors))

    if frames:
        out = pd.concat(frames, ignore_index=True)
        st.subheader(f"Connections found: {len(out)}")
        st.dataframe(out, width="stretch", height=420)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            out.to_excel(xl, sheet_name="Connections", index=False)
        st.download_button(
            "Download Excel",
            buf.getvalue(),
            "connections.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        st.download_button(
            "Download CSV",
            out.to_csv(index=False).encode("utf-8"),
            "connections.csv",
            "text/csv",
        )
    else:
        st.error("No connections found. Try a different extraction method or check the PDF.")
