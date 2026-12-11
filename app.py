import base64, io, json, os, requests
import streamlit as st
import pandas as pd
import fitz
from PIL import Image

st.set_page_config(page_title="Wiring Diagram Extractor", page_icon="⚡", layout="wide")
HEADERS=["Source device","Source terminal","Destination device","Destination terminal","Signal"]
PROMPT="""Extract every connection from printed connection schedules/lists only. Do not trace internal device wiring. Return JSON: {"connections":[{"source_device":"","source_terminal":"","destination_device":"","destination_terminal":"","needs_review":false,"visible_text":""}]}
Rules: DCA01 -> source device DC, source terminal -A01. RHT102 -> source device RHT1, source terminal -02. Use drawing naming pattern, do not blindly split. Preserve hyphens exactly. Destination terminal gets leading hyphen only if shown in drawing. Keep every duplicate occurrence. Do not guess unclear text; set needs_review=true. Signal is an extra Excel column and must always be blank. Read all schedule columns and blocks. Ignore terminal-block illustrations and unrelated notes."""
def api_key():
    try: return st.secrets["GEMINI_API_KEY"]
    except Exception: return os.getenv("GEMINI_API_KEY","")
def extract_page(png):
    key=api_key()
    if not key: raise RuntimeError("Add GEMINI_API_KEY in Streamlit app Settings > Secrets.")
    url=f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={key}"
    payload={"contents":[{"parts":[{"text":PROMPT},{"inline_data":{"mime_type":"image/png","data":base64.b64encode(png).decode()}}]}],"generationConfig":{"temperature":0,"responseMimeType":"application/json"}}
    r=requests.post(url,json=payload,timeout=180)
    if not r.ok: raise RuntimeError(f"Gemini API error {r.status_code}: {r.text[:600]}")
    return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"]).get("connections",[])
def pages(upload):
    raw=upload.getvalue()
    if upload.name.lower().endswith(".pdf") or raw[:4]==b"%PDF":
        doc=fitz.open(stream=raw,filetype="pdf")
        if len(doc)>40: raise ValueError("Maximum 40 pages per PDF in this prototype.")
        for n,p in enumerate(doc,1):
            yield n,p.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).tobytes("png")
    else:
        im=Image.open(io.BytesIO(raw)).convert("RGB"); im.thumbnail((2600,2600))
        b=io.BytesIO(); im.save(b,format="PNG"); yield 1,b.getvalue()
def excel(df):
    b=io.BytesIO()
    with pd.ExcelWriter(b,engine="openpyxl") as w:
        df[HEADERS].to_excel(w,index=False,sheet_name="Connections")
        s=w.sheets["Connections"]; s.freeze_panes="A2"; s.auto_filter.ref=s.dimensions
        for c,v in {"A":20,"B":22,"C":24,"D":24,"E":14}.items(): s.column_dimensions[c].width=v
    return b.getvalue()

st.title("⚡ Wiring Diagram Connection Extractor")
st.write("Upload wiring diagram PDFs or screenshots. Extracted rows can be reviewed and exported to Excel.")
with st.expander("Extraction rules"):
    st.markdown("- Read connection schedules/lists only; do not trace device wiring.\n- DCA01 → DC / -A01; RHT102 → RHT1 / -02.\n- Preserve hyphens exactly.\n- Keep duplicate connections.\n- Signal is an extra column and stays blank.\n- Unclear rows must be reviewed.")
uploads=st.file_uploader("Upload PDF or images",type=["pdf","png","jpg","jpeg","webp"],accept_multiple_files=True)
if "rows" not in st.session_state: st.session_state.rows=[]
if st.button("Extract connections",type="primary",disabled=not uploads):
    jobs=[]
    for u in uploads:
        for pn,img in pages(u): jobs.append((u.name,pn,img))
    result=[]; prog=st.progress(0); msg=st.empty()
    try:
        for i,(fn,pn,img) in enumerate(jobs,1):
            msg.write(f"Processing {fn}, page {pn} ({i}/{len(jobs)})")
            for x in extract_page(img):
                sd=str(x.get("source_device","")).strip(); stt=str(x.get("source_terminal","")).strip()
                dd=str(x.get("destination_device","")).strip(); dt=str(x.get("destination_terminal","")).strip()
                result.append({"Source device":sd,"Source terminal":stt,"Destination device":dd,"Destination terminal":dt,"Signal":"",
                "Needs review":bool(x.get("needs_review",False)) or not all([sd,stt,dd,dt]),
                "Source file":fn,"Page":pn,"Visible text":str(x.get("visible_text",""))})
            prog.progress(i/len(jobs))
        st.session_state.rows=result
        msg.success(f"Done: {len(result)} connection rows from {len(jobs)} pages.")
    except Exception as e: st.error(str(e))
if st.session_state.rows:
    df=pd.DataFrame(st.session_state.rows)
    st.subheader("Review extracted connections")
    st.write(f"{len(df)} rows · {int(df['Needs review'].sum())} need review")
    edited=st.data_editor(df,use_container_width=True,hide_index=True,num_rows="dynamic",
        column_config={"Signal":st.column_config.TextColumn(disabled=True),
        "Source file":st.column_config.TextColumn(disabled=True),"Page":st.column_config.NumberColumn(disabled=True),
        "Visible text":st.column_config.TextColumn(disabled=True)},key="editor")
    edited["Signal"]=""
    st.session_state.rows=edited.to_dict("records")
    st.download_button("Download Excel",excel(edited[HEADERS]),"extracted_connections.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if st.button("Clear results"): st.session_state.rows=[]; st.rerun()
st.caption("Prototype: verify every extracted connection against the original drawing before engineering use.")
