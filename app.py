# app.py
import os
import re
from statistics import mean
from typing import List, Tuple, Dict, Any

# ✅ โหลด .env
from dotenv import load_dotenv
load_dotenv()  # โหลดค่าจากไฟล์ .env

import pandas as pd
import streamlit as st
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="ปลอบใจ (Chatbot)", page_icon="🙋‍♀️", layout="centered")
st.title("🙋‍♀️ ปลอบใจ · สวัสดีค่ะ")

# ---------- PROMPT ----------
try:
    from prompt import PROMPT_WORKAW
except Exception:
    PROMPT_WORKAW = (
        "You are 'ปลอบใจ', an empathetic Thai assistant. "
        "ตอบเป็นภาษาไทยที่สุภาพ อ่อนโยน ช่วยปลอบใจ ให้คำแนะนำเบื้องต้น "
        "และแนะนำแหล่งความช่วยเหลือเมื่อเหมาะสม. "
        "ห้ามวินิจฉัยทางการแพทย์ และให้เตือน/แนะนำช่องทางช่วยเหลือฉุกเฉินเมื่อพบสัญญาณอันตราย."
    )

# ---------- API KEY ----------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("❌ ไม่พบ GOOGLE_API_KEY ในไฟล์ .env หรือ Secrets.toml"); st.stop()
genai.configure(api_key=GOOGLE_API_KEY)

# ---------- GEMINI CONFIG ----------
generation_config = {
    "temperature": 0.1,
    "top_p": 0.2,
    "top_k": 64,
    "max_output_tokens": 1024,
    "response_mime_type": "text/plain",
}
SAFETY_SETTINGS = {
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
}
model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    safety_settings=SAFETY_SETTINGS,
    generation_config=generation_config,
    system_instruction=PROMPT_WORKAW,
)

# ---------- STATIC DATASOURCE ----------
DATA_PATH = "Data_Set_Depression_Categorized.xlsx"
SHEET_QUESTION = "Question"
SHEET_2Q9Q = "2Q9Q"

def _norm_text(s: Any) -> str:
    if pd.isna(s):
        return ""
    return str(s).strip()

# ---------- FUZZY + THAI NORMALIZATION ----------
from rapidfuzz import fuzz
from pythainlp import word_tokenize
from pythainlp.util import normalize as th_normalize

def _normalize_thai(s: str) -> str:
    s = (s or "").strip()
    s = th_normalize(s)
    return s.lower()

def _tokenize(q: str) -> List[str]:
    toks = word_tokenize(q or "", keep_whitespace=False)
    toks = [t.lower() for t in toks if len(t.strip()) >= 2]
    return toks

@st.cache_data(show_spinner=False)
def load_static_data(path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"ไม่พบไฟล์ '{path}' โปรดวางไฟล์ไว้ในโฟลเดอร์เดียวกับ app.py")
    sheets = pd.read_excel(path, sheet_name=[SHEET_QUESTION, SHEET_2Q9Q])
    df_q = sheets.get(SHEET_QUESTION)
    df_2q9q = sheets.get(SHEET_2Q9Q)
    if df_q is None or df_q.empty:
        raise ValueError(f"ชีต '{SHEET_QUESTION}' ว่างหรือไม่พบ")
    if df_2q9q is None or df_2q9q.empty:
        raise ValueError(f"ชีต '{SHEET_2Q9Q}' ว่างหรือไม่พบ")
    df_q = df_q.applymap(_norm_text)
    df_2q9q = df_2q9q.applymap(_norm_text)
    return df_q, df_2q9q

try:
    DF_QUESTION, DF_2Q9Q = load_static_data(DATA_PATH)
    st.info(f"📄 ใช้ข้อมูลจาก `{DATA_PATH}` (ชีต: {SHEET_QUESTION}, {SHEET_2Q9Q})")
except Exception as e:
    st.error(str(e)); st.stop()

# ---------- RETRIEVAL CONTROLS ----------
with st.sidebar:
    st.subheader("🔎 การค้นหาหลักฐาน (จาก Dataset)")
    base_top_k = st.slider("จำนวนแถวสูงสุด (top_k)", 1, 10, 3, 1)
    min_hits = st.slider("เกณฑ์คำที่ตรงขั้นต่ำ/แถว", 0, 3, 1, 1)
    auto_expand = st.checkbox("Auto-expand เมื่อคำถามคลุมเครือ", value=True)
    similarity_threshold = st.slider("เกณฑ์ความคล้าย (fuzzy) ขั้นต่ำ", 0, 100, 55, 1)
    show_accuracy = st.checkbox("แสดง Accuracy (%) ใต้คำตอบ", value=True)

# ---------- SEARCH CORPUS ----------
@st.cache_data(show_spinner=False)
def build_search_corpus(df_q: pd.DataFrame, df_2q9q: pd.DataFrame):
    def build(df, sheet_name):
        rows = []
        for i, row in df.iterrows():
            text_by_col = {c: _normalize_thai(str(row[c])) for c in df.columns}
            joined = " ".join(text_by_col.values())
            rows.append({
                "sheet": sheet_name,
                "row_idx": i,
                "text_joined": joined,
                "by_col": text_by_col,
                "cols": list(df.columns),
            })
        return rows
    return build(df_q, SHEET_QUESTION), build(df_2q9q, SHEET_2Q9Q)

CORPUS_Q, CORPUS_2Q9Q = build_search_corpus(DF_QUESTION, DF_2Q9Q)

def search_relevant_rows(
    query: str,
    base_top_k: int = 3,
    min_hits: int = 1,
    auto_expand: bool = True,
    sim_threshold: int = 55
) -> Tuple[List[Dict], str, Dict[str, Any]]:
    q_norm = _normalize_thai(query)
    tokens = _tokenize(q_norm)
    if not tokens:
        return [], "", {"confidence_pct": 0}

    eff_top_k = base_top_k
    if auto_expand and len(tokens) <= 2:
        eff_top_k = min(10, base_top_k * 2)

    def score_row(entry):
        text_all = entry["text_joined"]
        fuzzy_score = fuzz.token_set_ratio(q_norm, text_all)
        hits = sum(1 for t in tokens if t in text_all)
        if hits < min_hits and fuzzy_score < sim_threshold:
            return None
        cols_hit = [c for c, v in entry["by_col"].items() if any(t in v for t in tokens)]
        score = hits + 0.5 * (fuzzy_score / 100.0) + 0.2 * len(cols_hit)
        return {"score": score, "fuzzy": fuzzy_score, "sheet": entry["sheet"], "row_idx": entry["row_idx"], "by_col": entry["by_col"], "cols_hit": cols_hit}

    scored = [r for e in CORPUS_Q + CORPUS_2Q9Q if (r := score_row(e))]
    scored.sort(key=lambda x: (x["score"], x["fuzzy"]), reverse=True)
    scored = scored[:eff_top_k]

    if not scored:
        return [], "", {"confidence_pct": 25}

    fuzzies = [r["fuzzy"] for r in scored]
    support = len(scored)
    confidence_pct = round(0.6 * max(fuzzies) + 0.3 * mean(fuzzies) + 0.1 * min(100, support * 20), 2)
    evidence_blocks, sources = [], []

    for r in scored:
        by_col = r["by_col"]
        cols = r["cols_hit"][:3] if r["cols_hit"] else list(by_col.keys())[:3]
        sources.append({"sheet": r["sheet"], "row_1based": r["row_idx"] + 1, "columns": cols})
        lines = [f"{c}: {by_col[c]}" for c in cols]
        evidence_blocks.append(
            f"[sheet={r['sheet']} row={r['row_idx']+1} fuzzy={r['fuzzy']}] " + "\n".join(lines)
        )
    evidence_text = "ข้อมูลอ้างอิงจาก Dataset:\n" + "\n\n".join(evidence_blocks)
    return sources, evidence_text, {"confidence_pct": confidence_pct}

def format_sources_for_user(sources: List[Dict]) -> str:
    if not sources:
        return "ที่มา: ตอบโดยโมเดล (AI-generated)"
    return "\n".join([f"- Sheet **{s['sheet']}** · Row **{s['row_1based']}** · Cols **{', '.join(s['columns'])}**" for s in sources])

# ---------- EMERGENCY GUARD ----------
EMERGENCY_PATTERNS = [r"ฆ่าตัวตาย", r"อยากตาย", r"ไม่อยากมีชีวิต", r"ทำร้ายตัวเอง", r"ทำร้ายผู้อื่น", r"คิดสั้น"]
def is_emergency(text: str) -> bool:
    text = (text or "").strip().lower()
    return any(re.search(p, text) for p in EMERGENCY_PATTERNS)

EMERGENCY_REPLY = (
    "ขอบคุณที่เล่าความรู้สึกให้ฟังนะคะ ฉันห่วงความปลอดภัยของคุณมาก ๆ\n"
    "ถ้าตอนนี้เสี่ยงอันตราย โปรดโทร **1323 (สายด่วนสุขภาพจิต)** หรือ **1669 (ฉุกเฉิน)** ทันทีนะคะ 💛"
)

MAX_TURNS = 20
def prune_history(msgs: List[Dict[str, str]], max_turns: int = MAX_TURNS):
    return msgs[-max_turns:]

# ---------- SIDEBAR TOOLS ----------
def clear_history():
    st.session_state["messages"] = [{"role": "model", "content": "ปลอบใจ สวัสดีค่ะ วันนี้เป็นอย่างไรบ้าง 💛"}]
    st.rerun()

with st.sidebar:
    st.divider()
    if st.button("🧹 ล้างประวัติแชท"):
        clear_history()

# ---------- INIT CHAT ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "model", "content": "ปลอบใจ สวัสดีค่ะ วันนี้เป็นอย่างไรบ้างคะ 😊"}]

# ---------- SHOW HISTORY ----------
for m in st.session_state["messages"]:
    with st.chat_message("assistant" if m["role"] == "model" else "user"):
        st.write(m["content"])

# ---------- CHAT LOOP ----------
if prompt := st.chat_input("พิมพ์ข้อความถึงปลอบใจ..."):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    try:
        sources, evidence_text, metrics = search_relevant_rows(prompt, base_top_k, min_hits, auto_expand, similarity_threshold)
        pruned = prune_history(st.session_state["messages"])
        history = [{"role": m["role"], "parts": [{"text": m["content"]}]} for m in pruned]
        if evidence_text:
            history.insert(1, {"role": "user", "parts": [{"text": evidence_text}]})

        norm = (prompt or "").strip().lower()
        flag_emergency = is_emergency(norm)
        if flag_emergency:
            reply = EMERGENCY_REPLY
        else:
            chat_session = model.start_chat(history=history)
            reply = chat_session.send_message(prompt).text

        st.session_state["messages"].append({"role": "model", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)
            st.caption(format_sources_for_user(sources))
            if show_accuracy:
                accuracy_value = float(metrics.get("confidence_pct", 0.0))
                st.markdown(f"**Accuracy:** {accuracy_value:.2f}%")
                st.progress(int(accuracy_value))
            st.caption("หมายเหตุ: คำตอบนี้มีจุดประสงค์เพื่อให้ข้อมูล ไม่ใช่การวินิจฉัยทางการแพทย์ หากมีภาวะฉุกเฉินให้โทร 1323 หรือ 1669")

    except Exception as e:
        st.error(f"เกิดข้อผิดพลาด: {e}")
