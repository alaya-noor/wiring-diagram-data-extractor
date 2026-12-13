import base64
import io
import json
import os
import re

import fitz
import pandas as pd
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Wiring Diagram Extractor", page_icon="⚡", layout="wide")

HEADERS = [
    "Source device",
    "Source terminal",
    "Destination device",
    "Destination terminal",
    "Signal",
]
REVIEW_COLUMNS = ["Needs review", "Source file", "Page", "Visible text"]

PROMPT = """
Read ONLY printed connection schedules/tables. Do not trace internal device wiring.
Return JSON only:
{"connections":[
 {"source_device":"","source_terminal":"","destination_device":"",
  "destination_terminal":"","needs_review":false,"visible_text":""}
]}
Rules:
- Preserve every connection, including repeated/duplicate occurrences.
- Source terminal identifiers in these schedules are shown like A01; output them as -A01.
- Keep a source ground suffix such as (GND) with the source terminal.
- Split destination device and terminal carefully. Examples:
  RB6 -> device RB, terminal 6
  CA-A03 -> device CA, terminal -A03
  FU7-2 -> device FU7, terminal -2
  DA22 -> device DA, terminal 22
  DA-TB4 -> device DA, terminal -TB4
  AA-26 -> device AA, terminal -26
- Do not add a hyphen to a destination terminal unless it is shown in the drawing.
- Do not guess missing/unclear data. Set needs_review=true.
- Signal must always be blank.
- Ignore empty schedule rows and unrelated notes.
"""


def get_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")


def parse_destination(token):
    """Split a destination string while preserving the terminal's shown hyphen."""
    token = re.sub(r"\s+", "", token.strip()).replace("Δ", "")
    if not token:
        return "", "", True

    # Explicit separator: device-terminal, e.g. CA-A03, FU7-2, DA-TB4.
    if "-" in token:
        device, terminal = token.split("-", 1)
        if device and terminal:
            return device, "-" + terminal, False
        return device, ("-" + terminal) if terminal else "", True

    # No hyphen in the drawing: two-letter device followed by numeric terminal.
    match = re.fullmatch(r"([A-Z]{2})(\d+)", token)
    if match:
        return match.group(1), match.group(2), False

    # Longer device codes with a one- or two-digit terminal, e.g. GBB4 -> GBB / 4.
    match = re.fullmatch(r"([A-Z]{3,})(\d{1,2})", token)
    if match:
        return match.group(1), match.group(2), False

    # Established combined identifier convention: RHT102 -> RHT1 / -02.
    match = re.fullmatch(r"([A-Z]{3,})(\d{3,})", token)
    if match:
        letters, digits = match.groups()
        return letters + digits[:-2], "-" + digits[-2:], False

    return token, "", True


def parse_schedule_block(text, source_device):
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = re.fullmatch(r"([A-Z]\d{2})(?:\s*\(GND\))?-(.*)", line)
        if not match:
            continue

        source_terminal_id, destinations = match.groups()
        if not destinations.strip():
            continue

        source_ground = "(GND)" if "(GND)" in line else ""
        source_terminal = f"-{source_terminal_id}{' (GND)' if source_ground else ''}"

        for item in destinations.split(";"):
            item = item.strip()
            if not item:
                continue
            destination_device, destination_terminal, needs_review = parse_destination(item)
            rows.append({
                "Source device": source_device,
                "Source terminal": source_terminal,
                "Destination device": destination_device,
                "Destination terminal": destination_terminal,
                "Signal": "",
                "Needs review": needs_review or not all(
                    [source_device, source_terminal, destination_device, destination_terminal]
                ),
                "Source file": "",
                "Page": 0,
                "Visible text": line,
            })
    return rows


def extract_digital_pdf_page(page):
    """
    Use PDF text blocks and their vertical positions to associate each schedule
    with the device heading above it. This avoids asking a vision model to
    re-read text that is already embedded in the PDF.
    """
    blocks = page.get_text("blocks")
    headings = []
    for block in blocks:
        y0, text = block[1], block[4].strip()
        if re.fullmatch(r"[A-Z][A-Z0-9]{1,5}", text):
            headings.append((y0, text))

    schedule_blocks = []
    for block in blocks:
        y0, text = block[1], block[4].strip()
        if re.search(r"(?m)^[A-Z]\d{2}(?:\s*\(GND\))?-", text):
            preceding = [(hy, name) for hy, name in headings if hy < y0]
            if not preceding:
                continue
            source_device = max(preceding, key=lambda item: item[0])[1]
            schedule_blocks.append((y0, text, source_device))

    rows = []
    for _, block_text, source_device in sorted(schedule_blocks):
        rows.extend(parse_schedule_block(block_text, source_device))
    return rows


def gemini_extract(png):
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "Add GEMINI_API_KEY in Streamlit app Settings → Secrets."
        )
    model = st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={key}"
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {
                    "mime_type": "image/png",
                    "data": base64.b64encode(png).decode("ascii"),
                }},
            ],
        }],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    response = requests.post(url, json=payload, timeout=180)
    if not response.ok:
        raise RuntimeError(
            f"Gemini API error {response.status_code}: {response.text[:800]}"
        )
    data = response.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no extraction result.")
    content = candidates[0].get("content", {}).get("parts", [])
    if not content:
        raise RuntimeError("Gemini returned an empty response.")
    return json.loads(content[0]["text"]).get("connections", [])


def process_upload(upload):
    raw = upload.getvalue()
    filename = upload.name.lower()

    if filename.endswith(".pdf") or raw[:4] == b"%PDF":
        document = fitz.open(stream=raw, filetype="pdf")
        if len(document) > 40:
            raise ValueError("Maximum 40 pages per PDF in this prototype.")

        extracted = []
        methods = []
        for page_number, page in enumerate(document, start=1):
            rows = extract_digital_pdf_page(page)
            if rows:
                for row in rows:
                    row["Source file"] = upload.name
                    row["Page"] = page_number
                extracted.extend(rows)
                methods.append(f"Page {page_number}: PDF text/table parser")
            else:
                png = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).tobytes("png")
                for item in gemini_extract(png):
                    row = normalize_ai_row(item, upload.name, page_number)
                    extracted.append(row)
                methods.append(f"Page {page_number}: Gemini image extraction")
        return extracted, methods

    image = Image.open(io.BytesIO(raw)).convert("RGB")
    image.thumbnail((3000, 3000))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    items = gemini_extract(buffer.getvalue())
    return [normalize_ai_row(x, upload.name, 1) for x in items], [
        "Image: Gemini image extraction"
    ]


def normalize_ai_row(item, filename, page_number):
    source_device = str(item.get("source_device", "")).strip()
    source_terminal = str(item.get("source_terminal", "")).strip()
    destination_device = str(item.get("destination_device", "")).strip()
    destination_terminal = str(item.get("destination_terminal", "")).strip()
    return {
        "Source device": source_device,
        "Source terminal": source_terminal,
        "Destination device": destination_device,
        "Destination terminal": destination_terminal,
        "Signal": "",
        "Needs review": bool(item.get("needs_review", False)) or not all([
            source_device, source_terminal, destination_device, destination_terminal
        ]),
        "Source file": filename,
        "Page": page_number,
        "Visible text": str(item.get("visible_text", "")),
    }


def make_excel(dataframe):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        dataframe[HEADERS].to_excel(writer, index=False, sheet_name="Connections")
        sheet = writer.sheets["Connections"]
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for column, width in {"A": 20, "B": 22, "C": 24, "D": 24, "E": 14}.items():
            sheet.column_dimensions[column].width = width
    return buffer.getvalue()


st.title("⚡ Wiring Diagram Connection Extractor")
st.write(
    "Upload wiring diagram PDFs or screenshots. Review extracted connections "
    "and export the final table to Excel."
)

with st.expander("Extraction rules"):
    st.markdown(
        "- Read printed connection schedules only; do not trace internal wiring.\n"
        "- Preserve every duplicate connection.\n"
        "- Source terminal is formatted with a leading hyphen, e.g. A01 → -A01.\n"
        "- Destination terminal keeps a leading hyphen only when shown in the drawing.\n"
        "- Signal remains blank.\n"
        "- Unclear or incomplete rows are marked Needs review."
    )

uploads = st.file_uploader(
    "Upload PDF or images",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

if "rows" not in st.session_state:
    st.session_state.rows = []

if st.button("Extract connections", type="primary", disabled=not uploads):
    all_rows = []
    method_log = []
    progress = st.progress(0)
    status = st.empty()
    try:
        for index, upload in enumerate(uploads, start=1):
            status.write(f"Processing {upload.name} ({index}/{len(uploads)})")
            rows, methods = process_upload(upload)
            all_rows.extend(rows)
            method_log.extend([f"{upload.name}: {method}" for method in methods])
            progress.progress(index / len(uploads))

        st.session_state.rows = all_rows
        st.session_state.method_log = method_log
        status.success(f"Completed: {len(all_rows)} connection rows extracted.")
    except Exception as error:
        st.error(str(error))

if st.session_state.rows:
    dataframe = pd.DataFrame(st.session_state.rows)
    st.subheader("Review extracted connections")
    st.write(
        f"{len(dataframe)} rows · "
        f"{int(dataframe['Needs review'].sum())} marked for review"
    )

    with st.expander("Extraction method"):
        for item in st.session_state.get("method_log", []):
            st.write(f"- {item}")

    edited = st.data_editor(
        dataframe,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "Signal": st.column_config.TextColumn(disabled=True),
            "Source file": st.column_config.TextColumn(disabled=True),
            "Page": st.column_config.NumberColumn(disabled=True),
            "Visible text": st.column_config.TextColumn(disabled=True),
        },
        key="connection_editor",
    )
    edited["Signal"] = ""
    st.session_state.rows = edited.to_dict("records")

    st.download_button(
        "Download Excel",
        make_excel(edited),
        "extracted_connections.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    if st.button("Clear results"):
        st.session_state.rows = []
        st.session_state.method_log = []
        st.rerun()

st.caption(
    "Prototype: verify every extracted connection against the original drawing "
    "before engineering use."
)
