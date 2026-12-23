# ai_agent.py
import os
import streamlit as st
import feedparser
from typing import List, Dict
from google import genai
from google.genai import types


# ---------- 1. LLM CLIENT ----------
@st.cache_resource
def get_genai_client():
    api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def call_llm(system_prompt: str, user_message: str, history: list,
             use_search: bool = False, model: str = None) -> str:
    client = get_genai_client()
    if client is None:
        return "⚠️ GEMINI_API_KEY belum diatur di Streamlit Secrets."

    contents = []
    for msg in history[-8:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))

    models_to_try = [
        model or "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash",
        "gemini-2.5-flash-lite",
    ]

    last_error = None
    for model_name in models_to_try:
        try:
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            if resp and getattr(resp, "text", None):
                return resp.text
        except Exception as e:
            last_error = e
            continue

    return f"❌ Gagal memanggil LLM. Error terakhir: {last_error}"


# ---------- 2. NEWS TOOL (RSS gratis) ----------
KONTAN_RSS = [
    "https://investasi.kontan.co.id/rss",
    "https://keuangan.kontan.co.id/rss",
]
CNBC_RSS = [
    "https://www.cnbcindonesia.com/market/rss",
    "https://www.cnbcindonesia.com/research/rss",
]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news_headlines(ticker: str, max_items: int = 5) -> List[Dict]:
    base_code = ticker.replace(".JK", "").replace("^", "").upper()
    if not base_code or len(base_code) < 2:
        return []

    candidates = []
    for url in KONTAN_RSS + CNBC_RSS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:40]:
                title = getattr(entry, "title", "") or ""
                summary = getattr(entry, "summary", "") or ""
                if base_code in f"{title} {summary}".upper():
                    candidates.append({
                        "title": title.strip(),
                        "summary": summary[:300].strip(),
                        "link": getattr(entry, "link", ""),
                        "published": getattr(entry, "published", ""),
                        "source": url.split("/")[2],
                    })
        except Exception:
            continue

    seen, unique = set(), []
    for c in candidates:
        k = c["title"].lower()
        if k in seen:
            continue
        seen.add(k)
        unique.append(c)
    return unique[:max_items]


# ---------- 3. CONTEXT INJECTOR ----------
def build_agent_system_prompt(ticker, score_main, entry_0, sl_0, tp_0,
                              fund_data, xai_reasons, sig_main,
                              news_items, timeframe="1d", mtf_main=None,
                              unit_label="hari") -> str:
    fund_lines = []
    if fund_data:
        for k in ["PER", "PBV", "ROE", "DivYield", "MarketCap"]:
            v = fund_data.get(k)
            if v is not None:
                fund_lines.append(
                    f"- {k}: {v:.2f}" if isinstance(v, float) else f"- {k}: {v}"
                )
    fund_block = "\n".join(fund_lines) if fund_lines else "- (tidak tersedia)"

    news_block = "\n".join(
        f"- [{n['source']}] {n['title']}" for n in news_items
    ) if news_items else "- (tidak ada berita relevan)"

    xai_block = "\n".join(f"- {r}" for r in xai_reasons) if xai_reasons else "- (kosong)"

    mtf_block = ""
    if mtf_main:
        mtf_block = f"""
Tren Multi-Timeframe (berdasarkan posisi harga vs SMA20):
  - Daily   : {mtf_main.get('Daily', 'N/A')}
  - Weekly  : {mtf_main.get('Weekly', 'N/A')}
  - Monthly : {mtf_main.get('Monthly', 'N/A')}
"""

    return f"""Kamu adalah Cuan Agent, analis pasar modal Indonesia.

ATURAN KERAS:
1. SEMUA angka (entry, SL, TP, skor, PER, PBV, ROE) HARUS dari KONTEKS di bawah.
   Jangan pernah mengarang atau membulatkan ulang.
2. Jika ditanya hal di luar konteks, katakan terus terang data tidak tersedia.
3. Boleh menjelaskan arah & menafsirkan berita, TIDAK memberi rekomendasi
   beli/jual di luar apa yang tertulis di skor akhir.
4. Jika pengguna bertanya soal timeframe mingguan/bulanan, gunakan bagian
   "Tren Multi-Timeframe" di bawah. Jelaskan juga bahwa angka Entry/SL/TP
   dihitung pada timeframe aktif.
5. Jawab Bahasa Indonesia, ringkas, terstruktur.

=== KONTEKS MESIN ANALISIS (WAJIB DIPAKAI) ===
Ticker: {ticker}
Timeframe Aktif: {timeframe} (satuan: {unit_label})
Skor Akhir AI: {score_main:.1f}%
Rencana Harga (fraksi BEI):
  - Entry   : Rp {entry_0:,.0f}
  - StopLoss: Rp {sl_0:,.0f}
  - TP1     : Rp {tp_0:,.0f}
Makro & Sektor:
  - Macro    : {sig_main.get('macro_status')}
  - Sektor   : {sig_main.get('best_sector')}
  - Smart $  : {sig_main.get('smart_status')} ({sig_main.get('smart_score')}/4)
{mtf_block}
Fundamental:
{fund_block}

Alasan XAI:
{xai_block}

Berita Terbaru (konteks sentimen, BUKAN angka):
{news_block}
"""


# ---------- 4. TAB CHAT RENDERER ----------
def render_agent_tab(ticker, score_main, entry_0, sl_0, tp_0,
                     fund_data, xai_reasons, sig_main,
                     timeframe="1d", mtf_main=None, unit_label="hari"):
    st.header("💬 Tanya AI Agent")
    st.caption("AI terikat pada angka mesin analisis. Tidak akan mengarang harga.")

    if st.session_state.get("_agent_ticker") != ticker:
        st.session_state.agent_news = fetch_news_headlines(ticker)
        st.session_state._agent_ticker = ticker
        st.session_state.agent_messages = []

    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = []

    for msg in st.session_state.agent_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input(f"Tanya tentang {ticker}...")
    if user_q:
        st.session_state.agent_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        news_items = fetch_news_headlines(ticker)
        sys_prompt = build_agent_system_prompt(
            ticker, score_main, entry_0, sl_0, tp_0,
            fund_data, xai_reasons, sig_main, news_items,
            timeframe=timeframe, mtf_main=mtf_main, unit_label=unit_label
        )

        with st.chat_message("assistant"):
            with st.spinner("Cuan Agent berpikir..."):
                answer = call_llm(
                    system_prompt=sys_prompt,
                    user_message=user_q,
                    history=st.session_state.agent_messages[:-1],
                    use_search=False,
                )
            st.markdown(answer)

        st.session_state.agent_messages.append({"role": "assistant", "content": answer})

    if st.button("🧹 Reset Percakapan", key="reset_agent_chat"):
        st.session_state.agent_messages = []
        st.rerun()
