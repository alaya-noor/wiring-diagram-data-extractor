# Wiring Diagram Extractor — Streamlit prototype

Upload `app.py` and `requirements.txt` to the root of a GitHub repository. In Streamlit Community Cloud choose Create app, select the repository, branch `main`, and main file `app.py`.

Then open app Settings > Secrets and add:
`GEMINI_API_KEY = "your-key-here"`

Get a Gemini key at https://aistudio.google.com/apikey. Check current API pricing and limits. This is an early prototype, not a production multi-user system. Review every extracted row before engineering use.

Rules: connection lists only; DCA01 -> DC / -A01; RHT102 -> RHT1 / -02; preserve hyphens; destination dash only if shown; keep duplicates; Signal is extra and blank.
