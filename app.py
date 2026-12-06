# ========== COPY MULAI DARI SINI ==========
import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any
from plotly.subplots import make_subplots
import os
import gc
import joblib
import hmac
import uuid
import hashlib

# ========== PAGE CONFIG WAJIB PALING ATAS ==========
st.set_page_config(
    layout="wide",
    page_title="Cuan Scanner Pro",
    page_icon="🔐",
    menu_items={'Get Help': None, 'Report a bug': None, 'About': None}
)

# ========== PENYIMPAN SESI AKTIF DI MEMORI SERVER ==========
@st.cache_resource
def get_active_sessions() -> dict:
    return {}

# ========== FUNGSI TOKEN UNTUK URL ==========
def _generate_token(password: str) -> str:
    # Membuat hash unik (tidak bisa dibaca sebagai password asli)
    return hashlib.sha256(password.encode()).hexdigest()[:16]

# ========== PROTEKSI PASSWORD & SINGLE SESSION ==========
def check_member_password() -> bool:
    active_sessions = get_active_sessions()

    # 1. Cek apakah ada token login di URL (Untuk fitur "Ingat Saya" saat di-refresh)
    url_token = st.query_params.get("auth")
    
    # Ambil daftar password valid
    try:
        secret_raw = st.secrets["APP_PASSWORDS"]
    except Exception:
        secret_raw = "CUAN2026"

    if isinstance(secret_raw, (list, tuple)):
        valid_list = [str(p).strip() for p in secret_raw]
    else:
        valid_list = [p.strip() for p in str(secret_raw).split(",") if p.strip()]

    # Jika URL punya token dan cocok dengan hash password kita
    if url_token:
        for pwd in valid_list:
            if hmac.compare_digest(url_token, _generate_token(pwd)):
                st.session_state["is_member_authenticated"] = True
                st.session_state["logged_in_pwd"] = pwd
                
                # Set SID untuk single session
                if "sid" not in st.query_params:
                    st.query_params["sid"] = str(uuid.uuid4())
                current_sid = st.query_params["sid"]
                
                active_sessions[pwd] = current_sid
                return True

    # 2. Cek session state biasa
    if "sid" not in st.query_params:
        st.query_params["sid"] = str(uuid.uuid4())
    current_sid = st.query_params["sid"]
    logged_pwd = st.session_state.get("logged_in_pwd")

    if st.session_state.get("is_member_authenticated", False) and logged_pwd:
        if active_sessions.get(logged_pwd) == current_sid:
            return True
        else:
            st.session_state["is_member_authenticated"] = False
            st.session_state["logged_in_pwd"] = None
            if "auth" in st.query_params:
                del st.query_params["auth"]
            st.warning("⚠️ Sesi Anda telah berakhir karena akun ini baru saja dibuka di perangkat/browser lain.")

    # 3. Tampilkan Layar Login
    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.title("🔐 Akses Member")
        st.subheader("Cuan Scanner Pro")
        st.info("1 Kode Akses hanya berlaku untuk **1 perangkat aktif** dalam satu waktu.")
        pwd_input = st.text_input("Kode Akses / Password", type="password", placeholder="Ketik kode akses...")

        if st.button("🔓 Masuk ke Aplikasi", type="primary", use_container_width=True):
            clean_input = pwd_input.strip()

            if not valid_list:
                st.error("⚠️ Sistem akses belum dikonfigurasi oleh admin.")
            elif any(hmac.compare_digest(clean_input, valid) for valid in valid_list):
                active_sessions[clean_input] = current_sid
                st.session_state["is_member_authenticated"] = True
                st.session_state["logged_in_pwd"] = clean_input
                
                # Simpan token di URL
                st.query_params["auth"] = _generate_token(clean_input)
                st.rerun()
            else:
                st.error("❌ Kode akses salah atau sudah dicabut. Hubungi admin.")
        st.caption("⚠️ Alat bantu analisis & edukasi pasar modal. Bukan rekomendasi investasi.")
    return False

if not check_member_password():
    st.stop()

# ========== PORTFOLIO OPTIMIZER ==========
try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# ========== DETEKSI ENVIRONMENT ==========
IS_CLOUD = (
    os.environ.get('STREAMLIT_SHARING_MODE', '').lower() == 'sharing'
    or os.path.exists('/mount/src')
)

ENABLE_NEWS = not IS_CLOUD
ENABLE_SENTIMENT = not IS_CLOUD
ENABLE_MULTI_TICKER_ML = True

# ========== IMPORT OPSIONAL ==========
FEEDPARSER_AVAILABLE = False
TEXTBLOB_AVAILABLE = False
if ENABLE_NEWS:
    try:
        import feedparser
        FEEDPARSER_AVAILABLE = True
    except ImportError:
        pass
if ENABLE_SENTIMENT:
    try:
        from textblob import TextBlob
        TEXTBLOB_AVAILABLE = True
    except ImportError:
        pass

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ========== KONSTANTA ==========
if IS_CLOUD:
    DATA_PERIOD = "6mo"
    MAX_CHART_POINTS = 150
    CACHE_TTL = 300
    SCANNER_CACHE_TTL = 900
else:
    DATA_PERIOD = "2y"
    MAX_CHART_POINTS = 500
    CACHE_TTL = 600
    SCANNER_CACHE_TTL = 1800

TIMEFRAMES = {"1d": "1d", "1wk": "1wk", "1mo": "1mo"}
DEFAULT_TICKER = "^JKSE"
IHSG_BLUE_CHIPS = [
    "BBRI.JK", "BBCA.JK", "BMRI.JK", "TLKM.JK", "ASII.JK",
    "ADRO.JK", "ANTM.JK", "MDKA.JK", "UNTR.JK", "ICBP.JK",
    "INDF.JK", "UNVR.JK", "SMGR.JK", "CPIN.JK", "JPFA.JK"
]
VOLUME_SPIKE_THRESHOLD = 1.8
BREAKOUT_COOLDOWN_HOURS = 24
VOLUME_SPIKE_COOLDOWN_HOURS = 6
BREAKOUT_ATR_MULT = 0.5
BREAKOUT_MIN_PCT = 0.005
ATR_STOP_MULT = 2.0
MAX_RISK_PCT_WARNING = 2.0

SECTOR_MAP = {
    "Bank": ["BBRI", "BMRI", "BBCA"],
    "Mining": ["ADRO", "ITMG", "ANTM", "MDKA"],
    "Telco": ["TLKM", "EXCL", "ISAT"],
    "Consumer": ["ICBP", "INDF", "UNVR", "CPIN", "JPFA"],
    "Auto": ["ASII"],
    "Cement": ["SMGR"],
    "Energy": ["UNTR"],
}

# ========== SESSION STATE ==========
if 'last_resistance' not in st.session_state:
    st.session_state.last_resistance = None
if 'last_breakout_notify_time' not in st.session_state:
    st.session_state.last_breakout_notify_time = None
if 'last_volume_notify_time' not in st.session_state:
    st.session_state.last_volume_notify_time = None
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = []
if 'user_volume_spike_threshold' not in st.session_state:
    st.session_state.user_volume_spike_threshold = VOLUME_SPIKE_THRESHOLD
if 'user_breakout_cooldown_hours' not in st.session_state:
    st.session_state.user_breakout_cooldown_hours = BREAKOUT_COOLDOWN_HOURS
if 'global_ml_model' not in st.session_state:
    st.session_state.global_ml_model = None
if 'global_feature_names' not in st.session_state:
    st.session_state.global_feature_names = []
if '_last_ticker' not in st.session_state:
    st.session_state._last_ticker = None

# ========== FUNGSI BANTU ==========
def safe_last(series, default=0.0):
    if series is None:
        return default
    if isinstance(series, pd.DataFrame):
        if series.empty:
            return default
        try:
            series = series.squeeze()
        except Exception:
            return default
    if isinstance(series, pd.Series):
        if len(series) == 0:
            return default
        val = series.iloc[-1]
        if pd.isna(val):
            return default
        return val
    if isinstance(series, (int, float, np.integer, np.floating)):
        return default if pd.isna(series) else series
    return default

def safe_mean(series, default=0.0):
    if series is None:
        return default
    if isinstance(series, pd.DataFrame):
        if series.empty:
            return default
        series = series.squeeze()
    if isinstance(series, pd.Series):
        if len(series) == 0:
            return default
        val = series.mean()
        return default if pd.isna(val) else val
    if isinstance(series, (int, float, np.integer, np.floating)):
        return default if pd.isna(series) else series
    return default

def has_volume(volume: pd.Series) -> bool:
    return volume is not None and isinstance(volume, pd.Series) and volume.sum() > 0

def safe_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()

def fix_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if ticker.startswith('^') or ticker.endswith('.JK'):
        return ticker
    return ticker + '.JK'

def upsert_portfolio_position(ticker: str, entry_date: str, entry_price: float, shares: int, buy_fee: float = 0.0015):
    net_entry_price = float(entry_price) * (1.0 + buy_fee)
    for item in st.session_state.portfolio:
        if item['ticker'] == ticker:
            old_shares = int(item['shares'])
            old_cost = float(item['entry_price']) * old_shares
            new_cost = net_entry_price * int(shares)
            total_shares = old_shares + int(shares)
            item['entry_price'] = round((old_cost + new_cost) / total_shares, 2)
            item['shares'] = total_shares
            item['entry_date'] = entry_date
            return "averaged"
    st.session_state.portfolio.append({
        'ticker': ticker,
        'entry_date': entry_date,
        'entry_price': round(net_entry_price, 2),
        'shares': int(shares)
    })
    return "added"

# ========== FRAKSI HARGA BEI ==========
def round_idx_tick(price: float, ticker: str = "", mode: str = "nearest") -> float:
    if price is None or pd.isna(price) or price <= 0:
        return 0.0
    if ticker and not ticker.upper().endswith(".JK"):
        return round(float(price), 2)
    if price < 200:
        tick = 1
    elif price < 500:
        tick = 2
    elif price < 2000:
        tick = 5
    elif price < 5000:
        tick = 10
    else:
        tick = 25
    if mode == "floor":
        return float(np.floor(price / tick) * tick)
    elif mode == "ceil":
        return float(np.ceil(price / tick) * tick)
    return float(round(price / tick) * tick)

# ========== FUNDAMENTAL SUMMARY ==========
@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_summary(ticker: str) -> Dict[str, Any]:
    if not ticker or ticker.startswith("^"):
        return {}
    try:
        info = yf.Ticker(ticker).info
        if not isinstance(info, dict) or len(info) == 0:
            return {}
        per = info.get("trailingPE")
        pbv = info.get("priceToBook")
        mcap = info.get("marketCap")
        div_yield = info.get("dividendYield")
        roe = info.get("returnOnEquity")

        if div_yield is not None:
            try:
                dy = float(div_yield)
                div_yield_pct = dy * 100 if abs(dy) <= 1.0 else dy
            except (TypeError, ValueError):
                div_yield_pct = None
        else:
            div_yield_pct = None

        if roe is not None:
            try:
                r = float(roe)
                roe_pct = r * 100 if abs(r) <= 1.0 else r
            except (TypeError, ValueError):
                roe_pct = None
        else:
            roe_pct = None

        return {
            "PER": float(per) if per is not None else None,
            "PBV": float(pbv) if pbv is not None else None,
            "MarketCap": float(mcap) if mcap is not None else None,
            "DivYield": div_yield_pct,
            "ROE": roe_pct,
        }
    except Exception:
        return {}

# ========== FUNDAMENTAL ADJUSTMENT ==========
def evaluate_fundamental_adjustment(fund: Dict[str, Any]) -> Tuple[float, str]:
    if not fund:
        return 0.0, "ℹ️ Data fundamental tidak tersedia (menggunakan 100% teknikal & ML)."

    per = fund.get("PER")
    pbv = fund.get("PBV")
    roe = fund.get("ROE")

    if per is not None and per <= 0:
        return -10.0, "⚠️ Fundamental Lemah: Perusahaan tercatat rugi (PER negatif), skor dikurangi 10%."

    if pbv is not None and pbv > 8.0:
        if roe is None:
            return 0.0, f"ℹ️ PBV tinggi ({pbv:.2f}x) tetapi data ROE tidak tersedia — tidak ada penalti."
        if roe < 5.0:
            return -5.0, f"⚠️ Valuasi Mahal: PBV {pbv:.2f}x tinggi dengan ROE {roe:.2f}% rendah, skor dikurangi 5%."
        return 0.0, f"✅ Valuasi tinggi (PBV {pbv:.2f}x) tapi ROE {roe:.2f}% sehat — dianggap wajar (growth)."

    if per is not None and 0 < per <= 15.0 and pbv is not None and 0 < pbv <= 2.0:
        return 5.0, "✅ Fundamental Sehat & Murah (PER ≤ 15, PBV ≤ 2), skor ditambah 5%."

    return 0.0, "✅ Fundamental Netral / Wajar."

# ========== BREAKOUT CONFIRMATION ==========
def is_confirmed_breakout(df: pd.DataFrame,
                          atr_mult: float = BREAKOUT_ATR_MULT,
                          min_pct: float = BREAKOUT_MIN_PCT) -> Tuple[bool, float]:
    if df is None or df.empty or len(df) < 2:
        return False, 0.0
    last_close = safe_last(df['Close'])
    prev_resistance = df['resistance'].iloc[-2]
    if prev_resistance is None or prev_resistance <= 0 or pd.isna(prev_resistance):
        return False, 0.0
    atr = safe_last(df['ATR'], 0.0) if 'ATR' in df.columns else 0.0
    threshold = max(prev_resistance * min_pct, atr_mult * atr if atr > 0 else 0.0)
    if last_close > prev_resistance + threshold:
        excess_pct = (last_close - prev_resistance) / prev_resistance * 100
        return True, float(excess_pct)
    return False, 0.0

def breakout_status(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or len(df) < 2:
        return {"state": "no_data", "excess": 0.0, "threshold": 0.0}
    last_close = safe_last(df['Close'])
    prev_resistance = df['resistance'].iloc[-2]
    if prev_resistance is None or pd.isna(prev_resistance) or prev_resistance <= 0:
        return {"state": "no_data", "excess": 0.0, "threshold": 0.0}
    atr = safe_last(df['ATR'], 0.0) if 'ATR' in df.columns else 0.0
    threshold = max(prev_resistance * BREAKOUT_MIN_PCT, BREAKOUT_ATR_MULT * atr if atr > 0 else 0.0)
    excess = last_close - prev_resistance
    if excess > threshold:
        return {"state": "confirmed", "excess": excess, "threshold": threshold,
                "excess_pct": excess / prev_resistance * 100,
                "resistance": prev_resistance, "atr": atr}
    elif excess > 0:
        return {"state": "pending", "excess": excess, "threshold": threshold,
                "excess_pct": excess / prev_resistance * 100,
                "resistance": prev_resistance, "atr": atr}
    else:
        return {"state": "none", "excess": excess, "threshold": threshold,
                "resistance": prev_resistance, "atr": atr}

def should_notify_breakout(current_price: float, resistance: float,
                            atr: float = 0.0, min_pct: float = BREAKOUT_MIN_PCT) -> bool:
    if resistance is None or pd.isna(resistance) or resistance <= 0:
        return False
    if current_price is None or pd.isna(current_price):
        return False
    threshold = max(resistance * min_pct, BREAKOUT_ATR_MULT * atr if atr > 0 else 0.0)
    if current_price <= resistance + threshold:
        return False
    if st.session_state.last_resistance is None:
        return True
    if resistance > st.session_state.last_resistance:
        return True
    if st.session_state.last_breakout_notify_time is None:
        return True
    cooldown = timedelta(hours=st.session_state.user_breakout_cooldown_hours)
    if datetime.now() - st.session_state.last_breakout_notify_time > cooldown:
        return True
    return False

def should_notify_volume_spike(volume_ratio: float) -> bool:
    if volume_ratio is None or pd.isna(volume_ratio):
        return False
    if volume_ratio <= st.session_state.user_volume_spike_threshold:
        return False
    if st.session_state.last_volume_notify_time is None:
        return True
    cooldown = timedelta(hours=VOLUME_SPIKE_COOLDOWN_HOURS)
    if datetime.now() - st.session_state.last_volume_notify_time > cooldown:
        return True
    return False

def show_notification(message: str, type: str = "toast", icon: str = "ℹ️"):
    if type == "toast" and hasattr(st, 'toast'):
        st.toast(message, icon=icon)
    else:
        if type == "success":
            st.success(message)
        elif type == "warning":
            st.warning(message)
        elif type == "info":
            st.info(message)
        else:
            st.info(message)

@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_details(ticker: str) -> Dict[str, Any]:
    if not ticker or ticker.startswith("^"):
        return {}
    try:
        obj = yf.Ticker(ticker)
        info = obj.info
        return {
            'pe': info.get('trailingPE'),
            'pb': info.get('priceToBook'),
            'div_yield': info.get('dividendYield'),
            'market_cap': info.get('marketCap'),
            'sector': info.get('sector'),
            'roa': info.get('returnOnAssets'),
            'roe': info.get('returnOnEquity'),
            'debt_to_equity': info.get('debtToEquity'),
            'profit_margin': info.get('profitMargins'),
            'revenue_growth': info.get('revenueGrowth'),
            'earnings_growth': info.get('earningsGrowth'),
        }
    except Exception:
        return {}

@st.cache_data(ttl=21600, show_spinner=False)
def check_upcoming_corporate_event(ticker: str) -> Optional[str]:
    if not ticker or not ticker.upper().endswith(".JK"):
        return None
    try:
        cal = yf.Ticker(ticker).calendar
        if not isinstance(cal, dict) or len(cal) == 0:
            return None
        today = date.today()
        alerts = []
        for key_label, label_id in [("Ex-Dividend Date", "Ex-Date Dividen"), ("Earnings Date", "Rilis Laporan Keuangan")]:
            val = cal.get(key_label)
            if val is None:
                continue
            target_dt = val[0] if isinstance(val, (list, tuple)) and len(val) > 0 else val
            if hasattr(target_dt, "date"):
                target_dt = target_dt.date()
            if isinstance(target_dt, date):
                diff_days = (target_dt - today).days
                if 0 <= diff_days <= 7:
                    alerts.append(f"{label_id} ({target_dt.strftime('%d %b %Y')}, {diff_days} hari lagi)")
        if alerts:
            return "⚠️ **Waspada Corporate Action:** Mendekati " + " & ".join(alerts) + " — perhatikan potensi volatilitas / dividend trap."
        return None
    except Exception:
        return None

def get_ticker_sector(ticker: str) -> Optional[str]:
    t_clean = ticker.replace(".JK", "").replace("^", "").upper()
    for sector, stocks in SECTOR_MAP.items():
        if t_clean in stocks:
            return sector
    return None

# ========== AI MODERN: ADX REGIME + XAI + DYNAMIC SIZING ==========
@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_fundamental(ticker: str) -> Dict[str, Any]:
    return get_fundamental_summary(ticker)

def detect_market_regime(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or len(df) < 20:
        return {"regime": "Unknown", "adx": 0.0, "adj": 0.0,
                "desc": "ℹ️ Data belum cukup untuk hitung ADX."}
    try:
        adx_series = ta.trend.ADXIndicator(
            high=df['High'], low=df['Low'], close=df['Close'], window=14
        ).adx()
        adx_val = float(safe_last(adx_series, 0.0))
    except Exception:
        adx_val = 0.0

    if adx_val >= 25.0:
        return {
            "regime": "Trending Kuat", "adx": adx_val, "adj": 3.0,
            "desc": f"🔥 **Rezim Trending Kuat (ADX {adx_val:.1f}):** Tren terarah jelas, sinyal breakout/trend lebih valid (+3%)."
        }
    elif adx_val < 20.0:
        return {
            "regime": "Sideways / Konsolidasi", "adx": adx_val, "adj": -4.0,
            "desc": f"⚠️ **Rezim Sideways (ADX {adx_val:.1f}):** Pasar mendatar, waspadai false breakout (-4%)."
        }
    else:
        return {
            "regime": "Transisi Tren", "adx": adx_val, "adj": 0.0,
            "desc": f"⚖️ **Rezim Transisi (ADX {adx_val:.1f}):** Momentum tren mulai terbentuk."
        }

def generate_xai_explanation(breakdown: Dict[str, float], macro_status: str,
                              fund_adj: float = 0.0, regime_adj: float = 0.0) -> List[str]:
    comp_map = {
        "Rule Engine": breakdown.get("rule", 50.0),
        "ML Model": breakdown.get("ml", 50.0),
        "Smart Money": breakdown.get("smart", 50.0),
        "Momentum Reward": breakdown.get("reward", 50.0),
    }
    sorted_comp = sorted(comp_map.items(), key=lambda x: x[1], reverse=True)
    best_name, best_val = sorted_comp[0]
    worst_name, worst_val = sorted_comp[-1]

    reasons = []
    if best_val >= 60:
        reasons.append(f"🟢 **Pendorong Utama:** `{best_name}` kuat di angka **{best_val:.1f}%**.")
    else:
        reasons.append(f"🟡 **Sinyal Terkuat:** `{best_name}` masih moderat di **{best_val:.1f}%**.")

    if worst_val < 50:
        reasons.append(f"🔴 **Penahan Skor:** `{worst_name}` lemah di angka **{worst_val:.1f}%**.")

    if "OFF" in str(macro_status).upper():
        reasons.append("🔴 **Faktor Makro:** Pasar global/IHSG **Risk OFF** — sebaiknya selektif.")
    elif "ON" in str(macro_status).upper():
        reasons.append("🟢 **Faktor Makro:** Pasar global/IHSG mendukung (**Risk ON**).")

    if fund_adj > 0:
        reasons.append(f"🟢 **Fundamental:** Memberi bonus **{fund_adj:+.1f}%** (valuasi menarik).")
    elif fund_adj < 0:
        reasons.append(f"🔴 **Fundamental:** Memberi penalti **{fund_adj:+.1f}%** (valuasi/rugi).")

    if regime_adj > 0:
        reasons.append(f"🟢 **Rezim ADX:** Trending kuat menambah **{regime_adj:+.1f}%**.")
    elif regime_adj < 0:
        reasons.append(f"🔴 **Rezim ADX:** Sideways mengurangi **{regime_adj:+.1f}%**.")

    return reasons

def get_dynamic_risk_pct(final_score: float, macro_status: str,
                          max_risk: float = 2.0) -> Tuple[float, str]:
    is_risk_on = "ON" in str(macro_status).upper()
    if final_score >= 80 and is_risk_on:
        return max_risk, f"Porsi Penuh ({max_risk:.1f}% risiko modal — keyakinan tinggi & Risk ON)"
    elif final_score >= 70:
        risk = round(max_risk * 0.75, 2)
        return risk, f"Porsi Menengah ({risk:.1f}% risiko modal — sinyal cukup kuat)"
    elif final_score >= 60:
        risk = round(max_risk * 0.5, 2)
        return risk, f"Porsi Hati-hati / Cicil ({risk:.1f}% risiko modal — keyakinan moderat)"
    else:
        risk = round(max_risk * 0.25, 2)
        return risk, f"Mode Defensif ({risk:.1f}% risiko modal — disarankan Wait & See)"

# ========== LOAD DATA ==========
def _period_for_timeframe(timeframe: str) -> str:
    if timeframe == "1mo":
        return "2y"
    if timeframe == "1wk":
        return "2y"
    return DATA_PERIOD

@st.cache_data(ttl=CACHE_TTL, max_entries=20)
def load_data(ticker: str, timeframe: str) -> pd.DataFrame:
    fetch_period = _period_for_timeframe(timeframe)
    try:
        df = yf.download(ticker, period=fetch_period, interval=timeframe,
                         progress=False, auto_adjust=False)
        if df.empty:
            fallback = "1y" if timeframe == "1mo" else ("6mo" if timeframe == "1wk" else "3mo")
            df = yf.download(ticker, period=fallback, interval=timeframe,
                             progress=False, auto_adjust=False)
        if df.empty or len(df) < 2:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > MAX_CHART_POINTS * 2:
            df = df.tail(MAX_CHART_POINTS * 2)
        df = df.dropna(how='all')
        if 'Volume' in df.columns:
            df['Volume'] = df['Volume'].fillna(0)
        return df
    except Exception as e:
        st.error(f"Error loading data for {ticker}: {e}")
        return pd.DataFrame()

# ========== SCANNER ==========
@st.cache_data(ttl=SCANNER_CACHE_TTL, max_entries=5)
def scan_market_fast(tickers: List[str]) -> pd.DataFrame:
    try:
        all_data = yf.download(tickers, period="3mo", interval="1d", group_by="ticker",
                               progress=False, threads=True)
        if all_data is None or all_data.empty:
            return pd.DataFrame()
        is_multi = isinstance(all_data.columns, pd.MultiIndex)
        rows = []
        for ticker in tickers:
            try:
                if is_multi:
                    if ticker not in all_data.columns.get_level_values(0):
                        continue
                    df = all_data[ticker].copy()
                else:
                    df = all_data.copy()
                df = df.dropna()
                if len(df) < 20:
                    continue
                close = df['Close'].squeeze()
                rsi = ta.momentum.rsi(close, window=14).iloc[-1] if len(close) >= 14 else 50
                sma20 = close.rolling(20).mean().iloc[-1]
                score_val = (1 if rsi < 35 else 0) + (1 if close.iloc[-1] > sma20 else 0)
                rows.append([ticker, round(rsi, 2), score_val])
            except Exception:
                continue
        return pd.DataFrame(rows, columns=["Ticker", "RSI", "Score"])
    except Exception as e:
        st.error(f"Scanner error: {e}")
        return pd.DataFrame()

# ========== INDIKATOR ==========
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    close = df['Close']
    if 'Volume' in df.columns and has_volume(df['Volume']):
        volume = df['Volume']
    else:
        volume = pd.Series(0, index=df.index)
        df['Volume'] = 0
    df['SMA20'] = safe_sma(close, 20)
    df['SMA50'] = safe_sma(close, 50)
    if len(df) >= 14:
        df['RSI'] = ta.momentum.rsi(close, window=14)
    else:
        df['RSI'] = 50.0
    if len(df) >= 26:
        macd = ta.trend.MACD(close)
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
    else:
        df['MACD'] = np.nan
        df['MACD_signal'] = np.nan
    if has_volume(volume):
        df['Volume_MA'] = volume.rolling(20, min_periods=1).mean()
    else:
        df['Volume_MA'] = 0.0
    df['support'] = df['Low'].rolling(20, min_periods=1).min()
    df['resistance'] = df['High'].rolling(20, min_periods=1).max()
    try:
        if has_volume(volume):
            df['AD'] = ta.volume.acc_dist_index(df['High'], df['Low'], df['Close'], df['Volume'], fillna=True)
        else:
            df['AD'] = 0.0
    except Exception:
        df['AD'] = 0.0
    try:
        if has_volume(volume):
            df['CMF'] = ta.volume.chaikin_money_flow(df['High'], df['Low'], df['Close'], df['Volume'], window=20, fillna=True)
        else:
            df['CMF'] = 0.0
    except Exception:
        df['CMF'] = 0.0
    if len(df) >= 20:
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        df['BB_upper'] = bb.bollinger_hband()
        df['BB_middle'] = bb.bollinger_mavg()
        df['BB_lower'] = bb.bollinger_lband()
    else:
        df['BB_upper'] = np.nan
        df['BB_middle'] = np.nan
        df['BB_lower'] = np.nan

    try:
        if len(df) >= 14 and 'High' in df.columns and 'Low' in df.columns:
            high_clean = df['High'].ffill().bfill()
            low_clean = df['Low'].ffill().bfill()
            close_clean = df['Close'].ffill().bfill()
            df['ATR'] = ta.volatility.average_true_range(
                high_clean, low_clean, close_clean, window=14
            )
        else:
            df['ATR'] = np.nan
    except Exception:
        df['ATR'] = np.nan

    indicator_cols = ['SMA20', 'SMA50', 'RSI', 'MACD', 'MACD_signal',
                      'Volume_MA', 'AD', 'CMF', 'BB_upper', 'BB_middle', 'BB_lower',
                      'support', 'resistance', 'ATR']
    for col in indicator_cols:
        if col in df.columns:
            df[col] = df[col].ffill()

    if 'RSI' in df.columns:
        df['RSI'] = df['RSI'].fillna(50)
    for col in ['MACD', 'MACD_signal', 'AD', 'CMF', 'Volume_MA',
                'BB_upper', 'BB_middle', 'BB_lower']:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df

# ========== RULE-BASED RAW SCORE ==========
def calculate_rule_score_raw(df: pd.DataFrame, volume: pd.Series) -> float:
    if df.empty:
        return 0.0
    rsi = safe_last(df['RSI'], 50)
    close = safe_last(df['Close'])
    sma20 = safe_last(df['SMA20'], close)
    sma50 = safe_last(df['SMA50'], close)
    macd = safe_last(df['MACD'], 0)
    macd_signal = safe_last(df['MACD_signal'], 0)
    vol = safe_last(volume, 0)
    vol_ma = safe_last(df['Volume_MA'], 0)

    if rsi < 30 and close < sma20:
        return 0.0

    trend_conditions = [
        close > sma20,
        sma20 > sma50,
        (macd > macd_signal) if not (np.isnan(macd) or np.isnan(macd_signal)) else False,
    ]
    trend_score = sum(trend_conditions) / len(trend_conditions)
    meanrev_bonus = 1.0 if rsi < 40 else 0.0
    vol_bonus = 1.0 if (has_volume(volume) and vol_ma > 0 and vol > vol_ma) else 0.0

    return 0.65 * trend_score + 0.20 * meanrev_bonus + 0.15 * vol_bonus

def calculate_ai_score(df: pd.DataFrame, volume: pd.Series) -> int:
    raw = calculate_rule_score_raw(df, volume)
    return int(round(raw * 5))

# ========== MOMENTUM REWARD ==========
def momentum_reward_score(df: pd.DataFrame, lookback: int = 20) -> float:
    if df.empty or len(df) < lookback:
        return 0.5
    returns = df['Close'].pct_change().dropna()
    if len(returns) < lookback:
        return 0.5
    recent_returns = returns.iloc[-lookback:]
    freq = (recent_returns > 0).sum() / len(recent_returns)
    std = recent_returns.std()
    magnitude = (recent_returns.mean() / std) if std > 0 else 0.0
    magnitude_norm = float(1.0 / (1.0 + np.exp(-magnitude)))
    return float(0.5 * freq + 0.5 * magnitude_norm)

# ========== ML: FEATURE ENGINEERING TERSTANDAR ==========
def extract_standardized_features(df: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    features = pd.DataFrame(index=df.index)
    close = df['Close'].replace(0, np.nan)
    sma20 = df['SMA20'].replace(0, np.nan) if 'SMA20' in df.columns else pd.Series(np.nan, index=df.index)
    sma50 = df['SMA50'].replace(0, np.nan) if 'SMA50' in df.columns else pd.Series(np.nan, index=df.index)
    vol_ma = df['Volume_MA'].replace(0, np.nan) if 'Volume_MA' in df.columns else pd.Series(np.nan, index=df.index)

    features['RSI'] = df['RSI'] if 'RSI' in df.columns else 50.0
    macd = df['MACD'] if 'MACD' in df.columns else 0.0
    macd_sig = df['MACD_signal'] if 'MACD_signal' in df.columns else 0.0
    features['MACD_diff'] = (macd - macd_sig) / close
    features['dist_SMA20'] = (close / sma20) - 1.0
    features['dist_SMA50'] = (close / sma50) - 1.0
    features['sma_cross'] = (sma20 / sma50) - 1.0
    features['vol_ratio'] = (volume / vol_ma).fillna(1.0)
    features['return_5d'] = close.pct_change(5)
    features['volatility'] = close.pct_change().rolling(10).std()
    return features.replace([np.inf, -np.inf], 0).fillna(0)

def build_ml_features(df: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
    return extract_standardized_features(df, volume)

def create_labels(df: pd.DataFrame, forward_days: int = 5) -> pd.Series:
    future_return = df['Close'].shift(-forward_days) / df['Close'] - 1
    label = (future_return > 0).astype(int)
    label[future_return.isna()] = -1
    return label

def train_ml_model(features: pd.DataFrame, labels: pd.Series):
    if not SKLEARN_AVAILABLE or len(features) < 50:
        return None
    try:
        if labels.nunique() < 2:
            return None
        if len(features) >= 100:
            X_tr, X_val, y_tr, y_val = train_test_split(
                features, labels, test_size=0.2, random_state=42
            )
            probe = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
            probe.fit(X_tr, y_tr)
            try:
                _ = accuracy_score(y_val, probe.predict(X_val))
            except Exception:
                pass
        model = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42)
        model.fit(features, labels)
        return model
    except Exception:
        return None

def ml_prediction_score(df: pd.DataFrame, volume: pd.Series, ticker: str, forward_days: int = 5) -> float:
    if not SKLEARN_AVAILABLE or df.empty or len(df) < 60:
        return 0.5
    sig = f"{ticker}:{len(df)}:{safe_last(df['Close'], 0):.4f}"
    cache_key = f"_ml_pred_{ticker}"
    cached = st.session_state.get(cache_key)
    if cached and cached.get('sig') == sig:
        return cached['prob']
    features = build_ml_features(df, volume)
    labels = create_labels(df, forward_days)
    if len(features) < 50:
        return 0.5
    valid = labels >= 0
    X = features[valid]
    y = labels[valid]
    if len(X) < 30:
        return 0.5
    model = train_ml_model(X, y)
    if model is None:
        return 0.5
    latest = features.iloc[-1:].fillna(0)
    try:
        prob = float(model.predict_proba(latest)[0][1])
    except Exception:
        return 0.5
    st.session_state[cache_key] = {'sig': sig, 'prob': prob}
    return prob

# ========== MULTI-TICKER GLOBAL ML (LEGACY) ==========
@st.cache_data(ttl=3600, max_entries=2)
def build_multi_ticker_dataset(tickers: List[str], period: str = "2y"):
    all_dfs = []
    for t in tickers:
        try:
            df = yf.download(t, period=period, interval="1d", progress=False, auto_adjust=False)
            if df.empty or len(df) < 50:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[['Open','High','Low','Close','Volume']].copy().dropna()
            df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
            macd = ta.trend.MACD(df['Close'])
            df['MACD'] = macd.macd()
            df['MACD_signal'] = macd.macd_signal()
            df['SMA20'] = df['Close'].rolling(20).mean()
            df['SMA50'] = df['Close'].rolling(50).mean()
            df['Volume_MA'] = df['Volume'].rolling(20).mean()
            df['return_5d'] = df['Close'].pct_change(5)
            df['volatility'] = df['Close'].pct_change().rolling(10).std()
            df['target'] = (df['Close'].shift(-5) > df['Close']).astype(int)
            all_dfs.append(df.dropna())
        except Exception:
            continue
    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)

def train_global_model(tickers: List[str]):
    if not SKLEARN_AVAILABLE:
        return None, []
    all_X, all_y = [], []
    for t in tickers:
        try:
            df = yf.download(t, period="2y", interval="1d", progress=False, auto_adjust=False)
            if df.empty or len(df) < 60:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            df = add_indicators(df)
            feats = extract_standardized_features(df, df['Volume'])
            target = (df['Close'].shift(-5) > df['Close']).astype(int)
            valid = df['Close'].shift(-5).notna()
            if valid.sum() > 0:
                all_X.append(feats[valid])
                all_y.append(target[valid])
        except Exception:
            continue
    if not all_X:
        return None, []
    X = pd.concat(all_X, ignore_index=True)
    y = pd.concat(all_y, ignore_index=True)
    if len(X) < 100 or y.nunique() < 2:
        return None, []
    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model, list(X.columns)

def get_global_ml_probability(ticker_df: pd.DataFrame, volume: pd.Series, global_model, feature_names) -> float:
    if global_model is None or not feature_names:
        return 0.5
    features = extract_standardized_features(ticker_df, volume)
    if features.empty or not all(c in features.columns for c in feature_names):
        return 0.5
    latest = features[feature_names].iloc[-1:].fillna(0)
    try:
        return float(global_model.predict_proba(latest)[0][1])
    except Exception:
        return 0.5

# ========== SMART MONEY ==========
def calculate_smart_money_score_normalized(df):
    if df is None or df.empty or len(df) < 20:
        return 0.5
    score = 0
    if safe_last(df['CMF']) > 0:
        score += 1
    if len(df) >= 5 and safe_last(df['AD']) > df['AD'].iloc[-5]:
        score += 1
    if has_volume(df['Volume']) and safe_last(df['Volume']) > safe_last(df['Volume_MA']) * 1.5:
        score += 1
    if safe_last(df['Close']) > safe_last(df['SMA20']):
        score += 1
    return score / 4.0

def calculate_smart_money(df):
    if df is None or df.empty or len(df) < 20:
        return 0, "Data Tidak Cukup"
    score = 0
    if safe_last(df['CMF']) > 0:
        score += 1
    if len(df) >= 5 and safe_last(df['AD']) > df['AD'].iloc[-5]:
        score += 1
    if has_volume(df['Volume']) and safe_last(df['Volume']) > safe_last(df['Volume_MA']) * 1.5:
        score += 1
    if safe_last(df['Close']) > safe_last(df['SMA20']):
        score += 1
    if score >= 3:
        status = "Accumulation"
    elif score == 2:
        status = "Neutral"
    else:
        status = "Distribution"
    return score, status

# ========== MACRO SCORE ==========
def get_macro_score_normalized():
    macro_status, _ = get_macro_signal()
    if macro_status == "Risk ON":
        return 1.0
    elif macro_status == "Neutral":
        return 0.5
    else:
        return 0.0

@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_macro_data_async():
    empty = pd.Series(dtype=float)
    tickers = ["^JKSE", "USDIDR=X", "^IXIC"]
    try:
        raw = yf.download(tickers, period="5d", progress=False,
                          auto_adjust=False, group_by="ticker", threads=False)
    except Exception:
        return empty, empty, empty
    if raw is None or raw.empty:
        return empty, empty, empty

    def _extract(ticker):
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if ticker not in raw.columns.get_level_values(0):
                    return empty
                sub = raw[ticker]
            else:
                sub = raw
            if 'Close' not in sub.columns:
                return empty
            s = sub['Close']
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            return s.dropna()
        except Exception:
            return empty

    return _extract("^JKSE"), _extract("USDIDR=X"), _extract("^IXIC")

@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_macro_signal():
    try:
        ihsg, usd, nasdaq = get_macro_data_async()
        score = 0
        if len(ihsg) > 0 and safe_last(ihsg) > safe_mean(ihsg):
            score += 1
        if len(usd) > 0 and safe_last(usd) < safe_mean(usd):
            score += 1
        if len(nasdaq) > 0 and safe_last(nasdaq) > safe_mean(nasdaq):
            score += 1
        if score >= 2:
            return "Risk ON", score
        elif score == 1:
            return "Neutral", score
        else:
            return "Risk OFF", score
    except Exception:
        return "Neutral", 1

@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_sector_rotation():
    sectors = {
        "Bank": ["BBRI.JK","BMRI.JK","BBCA.JK"],
        "Mining": ["ADRO.JK","ITMG.JK","ANTM.JK"],
        "Telco": ["TLKM.JK","EXCL.JK","ISAT.JK"],
        "Consumer": ["ICBP.JK","INDF.JK","UNVR.JK"]
    }
    sector_perf = {}
    for sector, tickers in sectors.items():
        returns = []
        for t in tickers:
            try:
                df = yf.download(t, period="5d", progress=False, auto_adjust=False)
                if df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                close = df['Close'].squeeze()
                if isinstance(close, pd.DataFrame) or len(close) < 2:
                    continue
                first = close.iloc[0]
                if first == 0 or pd.isna(first):
                    continue
                ret = (safe_last(close) - first) / first
                returns.append(float(ret))
            except Exception:
                continue
        if returns:
            sector_perf[sector] = sum(returns) / len(returns)
    if not sector_perf:
        return "Neutral", sector_perf
    best = max(sector_perf, key=sector_perf.get)
    return best, sector_perf

@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_portfolio_current_prices(tickers: List[str]) -> Dict[str, Optional[float]]:
    if not tickers:
        return {}
    try:
        tickers_obj = yf.Tickers(' '.join(tickers))
        prices = {}
        for t in tickers:
            try:
                hist = tickers_obj.tickers[t].history(period="1d")
                if hist is None or hist.empty or 'Close' not in hist.columns:
                    prices[t] = None
                    continue
                close = hist['Close']
                if isinstance(close, pd.DataFrame):
                    close = close.squeeze()
                val = safe_last(close, None)
                if val is None or pd.isna(val):
                    prices[t] = None
                else:
                    prices[t] = float(val)
            except Exception:
                prices[t] = None
        return prices
    except Exception as e:
        st.error(f"Error fetching portfolio prices: {e}")
        return {t: None for t in tickers}

# ========== BACKTEST ==========
def backtest_strategy(df, initial_capital=1000000, rsi_buy=35, rsi_sell=70,
                      sma_period=20, buy_comm=0.0015, sell_comm=0.0025):
    if df.empty or len(df) < 50:
        return None
    df = df.copy()
    df['sma'] = df['Close'].rolling(sma_period).mean()
    df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
    df['sma'] = df['sma'].fillna(df['Close'])
    df['rsi'] = df['rsi'].fillna(50)
    df['buy_signal'] = (df['rsi'] < rsi_buy) & (df['Close'] > df['sma'])
    df['sell_signal'] = (df['rsi'] > rsi_sell) | (df['Close'] < df['sma'])
    position = 0
    cash = initial_capital
    trades = []
    equity_curve = [initial_capital]
    equity_dates = [df.index[0]]
    realized_pnls = []
    pending_entry = None

    for i in range(1, len(df)):
        price = df['Close'].iloc[i]
        if df['buy_signal'].iloc[i] and position == 0:
            shares_bought = cash / (price * (1 + buy_comm))
            pending_entry = (price, shares_bought, cash)
            position = shares_bought
            cash = 0
            trades.append(('BUY', df.index[i], price))
        elif df['sell_signal'].iloc[i] and position > 0:
            proceeds = position * price * (1 - sell_comm)
            if pending_entry is not None:
                realized_pnls.append(proceeds - pending_entry[2])
                pending_entry = None
            cash = proceeds
            position = 0
            trades.append(('SELL', df.index[i], price))
        pos_value = position * price * (1 - sell_comm) if position > 0 else 0
        total_value = cash + pos_value
        equity_curve.append(total_value)
        equity_dates.append(df.index[i])

    if position > 0:
        final_price = df['Close'].iloc[-1]
        proceeds = position * final_price * (1 - sell_comm)
        if pending_entry is not None:
            realized_pnls.append(proceeds - pending_entry[2])
            pending_entry = None
        cash = proceeds
        position = 0
        trades.append(('SELL', df.index[-1], final_price))
        if len(equity_curve) > 0:
            equity_curve[-1] = cash
        else:
            equity_curve.append(cash)
            equity_dates.append(df.index[-1])

    final_capital = cash
    total_return = (final_capital - initial_capital) / initial_capital * 100
    first_close = df['Close'].iloc[0]
    if pd.notna(first_close) and first_close > 0:
        bh_return = (safe_last(df['Close']) / first_close - 1) * 100
    else:
        bh_return = 0

    if equity_curve:
        eq = np.array(equity_curve, dtype=float)
        running_max = np.maximum.accumulate(eq)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdowns = np.where(running_max > 0, (eq - running_max) / running_max, 0.0)
        mdd = float(drawdowns.min() * 100)
    else:
        mdd = 0.0

    if realized_pnls:
        winning = sum(p for p in realized_pnls if p > 0)
        losing = abs(sum(p for p in realized_pnls if p < 0))
        if losing > 0:
            profit_factor = winning / losing
        elif winning > 0:
            profit_factor = float('inf')
        else:
            profit_factor = 0.0
        win_rate = sum(1 for p in realized_pnls if p > 0) / len(realized_pnls) * 100
    else:
        profit_factor = 0.0
        win_rate = 0.0

    return {
        'final_capital': final_capital,
        'total_return': total_return,
        'num_trades': len(trades),
        'trades': trades,
        'equity_curve': equity_curve,
        'equity_dates': equity_dates,
        'bh_return': bh_return,
        'mdd': mdd,
        'profit_factor': profit_factor,
        'win_rate': win_rate,
        'realized_pnls': realized_pnls,
    }

def get_news_sentiment():
    if not (ENABLE_NEWS and FEEDPARSER_AVAILABLE and ENABLE_SENTIMENT and TEXTBLOB_AVAILABLE):
        return None
    try:
        feed = feedparser.parse('https://www.cnbcindonesia.com/news/rss')
        sentiments = []
        for entry in feed.entries[:10]:
            blob = TextBlob(entry.title)
            sentiments.append(blob.sentiment.polarity)
        if sentiments:
            return sum(sentiments) / len(sentiments)
        return 0.0
    except Exception:
        return None

@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_multi_timeframe_trend(ticker):
    daily = load_data(ticker, "1d")
    weekly = load_data(ticker, "1wk")
    monthly = load_data(ticker, "1mo")
    def trend(df):
        if df.empty or len(df) < 20:
            return "Neutral"
        close = df["Close"]
        sma20 = close.rolling(20).mean()
        if safe_last(close) > safe_last(sma20):
            return "Bullish"
        elif safe_last(close) < safe_last(sma20):
            return "Bearish"
        return "Neutral"
    return {
        "Daily": trend(daily),
        "Weekly": trend(weekly),
        "Monthly": trend(monthly)
    }

def get_all_signals(df, volume, ticker):
    ai_score = calculate_ai_score(df, volume)
    smart_score, smart_status = calculate_smart_money(df)
    macro_status, macro_score = get_macro_signal()
    best_sector, _ = get_sector_rotation()
    confidence = ai_score * 10
    if smart_status == "Accumulation":
        confidence += 15
    elif smart_status == "Distribution":
        confidence -= 15
    elif smart_status == "Data Tidak Cukup":
        confidence = max(0, confidence - 10)
    if macro_status == "Risk ON":
        confidence += 10
    elif macro_status == "Risk OFF":
        confidence -= 10
    ticker_sector = get_ticker_sector(ticker)
    if ticker_sector is not None and ticker_sector == best_sector:
        confidence += 5
    confidence = max(0, min(80, confidence))
    confidence = int(round(confidence * 100 / 80))
    return {
        'ai_score': ai_score,
        'smart_score': smart_score,
        'smart_status': smart_status,
        'macro_status': macro_status,
        'macro_score': macro_score,
        'best_sector': best_sector,
        'confidence': confidence
    }

def weighted_decision_engine(df, volume, ticker, timeframe="1d"):
    signals = get_all_signals(df, volume, ticker)
    tech_score = signals['ai_score'] / 5
    smart_map = {"Accumulation": 1, "Neutral": 0.5, "Distribution": 0, "Data Tidak Cukup": 0.5}
    smart_score = smart_map.get(signals['smart_status'], 0.5)
    macro_map = {"Risk ON": 1, "Neutral": 0.5, "Risk OFF": 0}
    macro_score = macro_map.get(signals['macro_status'], 0.5)
    ticker_sector = get_ticker_sector(ticker)
    if ticker_sector is None:
        sector_score = 0.5
    elif ticker_sector == signals['best_sector']:
        sector_score = 1.0
    else:
        sector_score = 0.0
    returns = df['Close'].pct_change().dropna()
    pp = {"1d": 252, "1wk": 52, "1mo": 12}.get(timeframe, 252)
    vol = returns.std() * np.sqrt(pp) if len(returns) > 1 else 0
    if vol < 0.15:
        risk_score = 1
    elif vol < 0.30:
        risk_score = 0.6
    else:
        risk_score = 0.2
    momentum = df['Close'].pct_change(5).iloc[-1] if len(df) >= 5 else 0
    if pd.isna(momentum):
        momentum = 0
    if momentum > 0.05:
        momentum_score = 1
    elif momentum > 0:
        momentum_score = 0.6
    else:
        momentum_score = 0.2
    final_score = (
        0.30 * tech_score +
        0.20 * smart_score +
        0.15 * macro_score +
        0.10 * sector_score +
        0.10 * risk_score +
        0.15 * momentum_score
    )
    return round(final_score * 100, 2)

# ========== ENSEMBLE AI SCORE ==========
def ensemble_ai_score(df: pd.DataFrame, volume: pd.Series, ticker: str) -> Tuple[float, Dict]:
    rule_score = calculate_rule_score_raw(df, volume)
    if st.session_state.global_ml_model is not None:
        ml_prob = get_global_ml_probability(df, volume, st.session_state.global_ml_model, st.session_state.global_feature_names)
    else:
        ml_prob = ml_prediction_score(df, volume, ticker, forward_days=5)
    smart_score = calculate_smart_money_score_normalized(df)
    macro_score = get_macro_score_normalized()
    reward_score = momentum_reward_score(df, lookback=20)
    w_rule, w_ml, w_smart, w_macro, w_reward = 0.25, 0.25, 0.20, 0.20, 0.10
    final = (w_rule * rule_score + w_ml * ml_prob + w_smart * smart_score +
             w_macro * macro_score + w_reward * reward_score) * 100
    final = float(np.clip(final, 0, 100))
    breakdown = {
        "rule": rule_score * 100,
        "ml": ml_prob * 100,
        "smart": smart_score * 100,
        "macro": macro_score * 100,
        "reward": reward_score * 100
    }
    return final, breakdown

# ========== PORTFOLIO OPTIMIZER ==========
@st.cache_data(ttl=1800, max_entries=5)
def get_portfolio_returns(tickers_tuple: Tuple[str, ...], period: str = "1y"):
    tickers = list(tickers_tuple)
    try:
        data = yf.download(tickers, period=period, interval="1d", progress=False, auto_adjust=False)
    except Exception:
        return pd.DataFrame()
    if data is None or data.empty:
        return pd.DataFrame()
    if 'Close' not in data.columns and not isinstance(data.columns, pd.MultiIndex):
        return pd.DataFrame()
    try:
        close_data = data['Close']
    except KeyError:
        return pd.DataFrame()
    if isinstance(close_data, pd.Series):
        close_data = close_data.to_frame()
    if close_data.empty:
        return pd.DataFrame()
    return close_data.pct_change().dropna()

def portfolio_statistics(weights, returns, cov_matrix):
    port_return = np.sum(returns.mean() * weights) * 252
    port_var = np.dot(weights.T, np.dot(cov_matrix * 252, weights))
    port_vol = float(np.sqrt(max(0.0, port_var)))
    sharpe = port_return / port_vol if port_vol > 0 else 0
    return port_return, port_vol, sharpe

def negative_sharpe(weights, mean_returns, cov_matrix):
    port_return = np.sum(mean_returns * weights) * 252
    port_var = np.dot(weights.T, np.dot(cov_matrix * 252, weights))
    port_vol = float(np.sqrt(max(0.0, port_var)))
    sharpe = port_return / port_vol if port_vol > 0 else 0
    return -sharpe

def optimize_portfolio(returns):
    n_assets = len(returns.columns)
    init_weights = np.array([1/n_assets] * n_assets)
    bounds = tuple((0, 1) for _ in range(n_assets))
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values
    result = minimize(negative_sharpe, init_weights, args=(mean_returns, cov_matrix),
                      method='SLSQP', bounds=bounds, constraints=constraints,
                      options={'maxiter': 1000, 'ftol': 1e-9})
    return result.x if result.success else init_weights

# ========== SIDEBAR ==========
with st.sidebar:
    st.markdown("# 📊 Cuan Scanner Pro")
    if IS_CLOUD:
        st.info("☁️ **Mode Cloud** - Performa optimal. Model ML menggunakan data per ticker.")

    # FEATURE 2: URL QUERY PARAMS FOR TICKER
    url_ticker = st.query_params.get("ticker", DEFAULT_TICKER)
    ticker_input = st.text_input("Ticker", value=url_ticker, help="Contoh: BBCA, BBRI, ASII, atau ^JKSE untuk IHSG.")
    ticker = fix_ticker(ticker_input)
    
    if st.query_params.get("ticker") != ticker:
        st.query_params["ticker"] = ticker
        
    if ticker != ticker_input:
        st.info(f"Format: {ticker}")

    if st.session_state._last_ticker != ticker:
        st.session_state._last_ticker = ticker
        st.session_state.last_resistance = None
        st.session_state.last_breakout_notify_time = None
        st.session_state.last_volume_notify_time = None
        # PATCH 1: Reset cache rekomendasi AI agar ikut ticker baru
        st.session_state.pop('risk_pct_input_widget', None)
        st.session_state.pop('_ai_risk_pct', None)
        st.session_state.pop('_ai_risk_note', None)
        st.session_state.pop('_ai_final_score', None)

    timeframe = st.selectbox("Timeframe", list(TIMEFRAMES.keys()))
    st.markdown("### ⚙️ Pengaturan Alert")

    st.slider(
        "Volume spike multiplier", 1.0, 5.0, step=0.1,
        key="user_volume_spike_threshold",
    )
    st.number_input(
        "Breakout cooldown (jam)", 1, 72,
        key="user_breakout_cooldown_hours",
    )

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.session_state.global_ml_model = None
        for k in list(st.session_state.keys()):
            if k.startswith("_ml_pred_"):
                del st.session_state[k]
        st.rerun()

    st.markdown("---")
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    model_path = os.path.join(current_dir, "global_model.joblib")
    if st.session_state.global_ml_model is None:
        if os.path.exists(model_path):
            try:
                saved = joblib.load(model_path)
                st.session_state.global_ml_model = saved['model']
                st.session_state.global_feature_names = saved['feature_names']
                st.success("✅ Global ML model ready")
            except Exception as e:
                st.error(f"❌ Gagal memuat model: {e}")
        else:
            st.caption("ℹ️ Model global tidak ditemukan — pakai ML per ticker.")
    else:
        st.caption("✅ Global ML model loaded")

    st.markdown("---")
    if st.button("🚪 Logout (Keluar Akses)", use_container_width=True):
        logged_pwd = st.session_state.get("logged_in_pwd")
        if logged_pwd and logged_pwd in get_active_sessions():
            del get_active_sessions()[logged_pwd]
        
        st.session_state["is_member_authenticated"] = False
        st.session_state["logged_in_pwd"] = None
        
        # Hapus token dari URL agar benar-benar logout
        if "auth" in st.query_params:
            del st.query_params["auth"]
        if "sid" in st.query_params:
            del st.query_params["sid"]
        st.rerun()

    st.caption("Data dari Yahoo Finance | Update 5 menit")

# ========== LOAD DATA ==========
with st.spinner("Memuat data..."):
    data = load_data(ticker, TIMEFRAMES[timeframe])

if data.empty or len(data) < 5:
    st.warning(f"Data tidak cukup untuk {ticker} (minimal 5 periode).")
    st.stop()

data = add_indicators(data)

if len(data) < 50:
    st.warning(
        f"⚠️ **Data historis terbatas ({len(data)} baris < 50).** "
        f"Saham baru (IPO) atau illikuid mungkin menghasilkan sinyal kurang akurat. "
        f"SMA50, RSI, dan ML belum sepenuhnya andal."
    )

# ========== ALERT CHECK ==========
if not data.empty and len(data) > 1:
    current_price = safe_last(data['Close'])
    prev_resistance = data['resistance'].iloc[-2]
    atr_val_alert = safe_last(data['ATR'], 0.0) if 'ATR' in data.columns and pd.notna(data['ATR'].iloc[-1]) else 0.0
    if should_notify_breakout(current_price, prev_resistance, atr_val_alert):
        excess_pct = (current_price - prev_resistance) / prev_resistance * 100
        show_notification(
            f"🚀 CONFIRMED BREAKOUT! +{excess_pct:.2f}% di atas resistance "
            f"{prev_resistance:.2f} (filter ATR aktif)",
            "toast", "🚀"
        )
        st.session_state.last_resistance = prev_resistance
        st.session_state.last_breakout_notify_time = datetime.now()
    volume = data['Volume'] if 'Volume' in data.columns else pd.Series(0, index=data.index)
    if has_volume(volume):
        vol_last = safe_last(volume)
        vol_ma = safe_last(data['Volume_MA'])
        if vol_ma > 0:
            volume_ratio = vol_last / vol_ma
            if should_notify_volume_spike(volume_ratio):
                show_notification(f"🔥 Volume Spike! {volume_ratio:.1f}x", "toast", "⚠️")
                st.session_state.last_volume_notify_time = datetime.now()
else:
    volume = data['Volume'] if 'Volume' in data.columns else pd.Series(0, index=data.index)

# ========== HEADER HARGA ==========
st.title(f"📈 {ticker}")
last_close = safe_last(data['Close'])
last_high = safe_last(data['High'])
last_low = safe_last(data['Low'])
prev_close = data['Close'].iloc[-2] if len(data) > 1 else last_close
change = last_close - prev_close
change_pct = (change / prev_close) * 100 if prev_close != 0 else 0

if 'ATR' in data.columns and len(data) > 0 and pd.notna(data['ATR'].iloc[-1]) and data['ATR'].iloc[-1] > 0:
    atr_display = float(data['ATR'].iloc[-1])
    atr_display_str = f"{atr_display:.2f}"
else:
    atr_display = 0.0
    atr_display_str = "N/A"

atr_help_text = "Average True Range — ukuran volatilitas. Dipakai untuk filter breakout & stop loss."
if atr_display_str == "N/A":
    atr_help_text += f" ⚠️ Belum tersedia ({len(data)} bar < 14 minimum untuk ATR)."

col1, col2, col3, col4 = st.columns(4)
col1.metric("Harga Terakhir", f"{last_close:.2f}", f"{change_pct:.2f}%", delta_color="normal")
col2.metric("Hari Ini - Tertinggi", f"{last_high:.2f}")
col3.metric("Hari Ini - Terendah", f"{last_low:.2f}")
col4.metric("ATR (14)", atr_display_str, help=atr_help_text)

# ===== FUNDAMENTAL SUMMARY DI HEADER =====
fund_summary = get_fundamental_summary(ticker)
if fund_summary:
    def _fmt_metric(val, suffix="x", is_pct=False):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "N/A"
        return f"{val:.2f}{suffix}" if not is_pct else f"{val:.2f}%"

    per_txt = _fmt_metric(fund_summary.get("PER"), "x")
    pbv_txt = _fmt_metric(fund_summary.get("PBV"), "x")
    mcap_val = fund_summary.get("MarketCap")
    mcap_t = f"Rp {mcap_val/1e12:.2f} T" if (mcap_val is not None and not pd.isna(mcap_val)) else "N/A"
    div_txt = _fmt_metric(fund_summary.get("DivYield"), "%", is_pct=True)
    st.caption(f"🏢 **Fundamental:** PER: `{per_txt}` | PBV: `{pbv_txt}` | Market Cap: `{mcap_t}` | Div. Yield: `{div_txt}`")
else:
    st.caption("🏢 **Fundamental:** `N/A` (indeks atau data Yahoo tidak tersedia)")

ad_val = safe_last(data['AD'])
cmf_val = safe_last(data['CMF'])
ad_status = "Akumulasi" if ad_val > 0 else "Distribusi" if ad_val < 0 else "Netral"
cmf_status = "Akumulasi" if cmf_val > 0 else "Distribusi" if cmf_val < 0 else "Netral"
st.markdown(f"""
<div style="background-color: #f0f2f6; padding: 10px; border-radius: 10px; margin-bottom: 10px;">
    <b>📊 Akumulasi/Distribusi (AD):</b> {ad_status} ({ad_val:.2f}) &nbsp;&nbsp;|&nbsp;&nbsp;
    <b>💰 Chaikin Money Flow (CMF20):</b> {cmf_status} ({cmf_val:.3f}) &nbsp;&nbsp;|&nbsp;&nbsp;
    <b>📏 ATR(14):</b> {atr_display_str}
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ========== HITUNG SEKALI UNTUK TAB 0 & TAB 2 ==========
raw_ens_main, brk_main = ensemble_ai_score(data, volume, ticker)
sig_main = get_all_signals(data, volume, ticker)
fund_adj_main, fund_msg_main = evaluate_fundamental_adjustment(get_fundamental_summary(ticker))
reg_main = detect_market_regime(data)
regime_adj_main = reg_main["adj"]
total_adj_main = fund_adj_main + regime_adj_main
score_main = float(np.clip(raw_ens_main + total_adj_main, 0, 100))
dyn_risk_main, sizing_note_main = get_dynamic_risk_pct(score_main, sig_main['macro_status'], MAX_RISK_PCT_WARNING)
corp_event_msg = check_upcoming_corporate_event(ticker)
xai_reasons_main = generate_xai_explanation(
    brk_main, sig_main['macro_status'], fund_adj=fund_adj_main, regime_adj=regime_adj_main
)
mtf_main = get_multi_timeframe_trend(ticker)

# Sinkronkan ke session_state untuk Tab 4 (Portfolio)
st.session_state['_ai_risk_pct'] = float(dyn_risk_main)
st.session_state['_ai_risk_note'] = sizing_note_main
st.session_state['_ai_final_score'] = float(score_main)

# ========== TABS ==========
tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "🎯 Keputusan", "📈 Grafik", "🤖 AI Signal", "🔍 Scanner", "📁 Portfolio",
    "🧪 Backtest", "📖 Info", "🏦 Smart Money", "🌍 Macro Market", "🔄 Sector Flow"
])

# ========== TAB 0: KEPUTUSAN FINAL (ALL-IN-ONE) ==========
with tab0:
    st.header(f"🎯 Ringkasan Keputusan Final — {ticker}")

    # FEATURE 3: LIQUIDITY WARNING
    avg_daily_val = safe_last(data['Close']) * safe_last(data['Volume_MA'])
    if avg_daily_val > 0 and avg_daily_val < 1_000_000_000:
        st.warning("⚠️ **Saham kurang likuid** (rata-rata nilai transaksi harian < Rp 1 Miliar). Waspadai risiko susah jual dan harga mudah dimanipulasi.")

    if corp_event_msg:
        st.warning(corp_event_msg)

    c_v1, c_v2, c_v3 = st.columns([1.2, 1.2, 1.6])
    with c_v1:
        st.metric("Skor Akhir AI", f"{score_main:.1f}%", delta=f"{total_adj_main:+.1f}% Fund/ADX")
    with c_v2:
        st.metric("Kondisi Pasar & Sektor", f"{sig_main['macro_status']}", delta=f"Lead: {sig_main['best_sector']}")
    with c_v3:
        if score_main >= 75:
            st.success("🚀 **KEPUTUSAN: STRONG BUY** — Sinyal kuat, layak eksekusi sesuai rencana.")
        elif score_main >= 60:
            st.info("🟡 **KEPUTUSAN: BUY / CICIL** — Cukup positif, masuk bertahap.")
        elif score_main >= 45:
            st.warning("⚠️ **KEPUTUSAN: WAIT & SEE** — Arah belum jelas, tahan pembelian.")
        else:
            st.error("🔻 **KEPUTUSAN: AVOID / SELL** — Tren lemah atau berisiko tinggi.")

    st.caption(f"{fund_msg_main} | {reg_main['desc']}")

    st.subheader("📋 Rencana Harga Order (Fraksi BEI)")
    p_now = safe_last(data['Close'])
    sup_0 = safe_last(data['support'], p_now * 0.95)
    res_0 = safe_last(data['resistance'], p_now * 1.05)
    entry_0 = round_idx_tick((sup_0 + p_now) / 2, ticker, mode="nearest")

    if atr_display > 0 and (entry_0 - ATR_STOP_MULT * atr_display) > 0:
        sl_0 = round_idx_tick(entry_0 - ATR_STOP_MULT * atr_display, ticker, mode="floor")
    else:
        sl_0 = round_idx_tick(sup_0 * 0.97, ticker, mode="floor")

    tp_0 = round_idx_tick(res_0, ticker, mode="floor")
    risk_per_share_0 = entry_0 - sl_0
    rr_0 = (tp_0 - entry_0) / risk_per_share_0 if risk_per_share_0 > 0 else 0.0

    cp1, cp2, cp3, cp4 = st.columns(4)
    cp1.metric("🎯 Area Beli (Entry)", f"Rp {entry_0:,.0f}")
    cp2.metric("🛑 Batas Rugi (Stop Loss)", f"Rp {sl_0:,.0f}", delta=f"-{risk_per_share_0:,.0f}/lbr", delta_color="inverse")
    cp3.metric("💰 Target Jual (TP 1)", f"Rp {tp_0:,.0f}", delta=f"+{max(0.0, tp_0 - entry_0):,.0f}/lbr")
    cp4.metric("⚖️ Risk : Reward", f"1 : {rr_0:.2f}", delta="Ideal (>1:2)" if rr_0 >= 2 else "Ketat (<1:2)")

    st.subheader("🧮 Hitung Jumlah Lot Aman (Otomatis)")
    ck1, ck2 = st.columns([1, 2])
    with ck1:
        modal_quick = st.number_input("Masukkan Modal Anda (Rp)", min_value=100_000.0, value=10_000_000.0, step=1_000_000.0, key="quick_modal_tab0")
    with ck2:
        st.info(f"🤖 **Alokasi Risiko AI:** {sizing_note_main}")
        if risk_per_share_0 > 0 and entry_0 > 0:
            max_loss_rp = modal_quick * (dyn_risk_main / 100.0)
            rec_shares = int(max_loss_rp / risk_per_share_0)
            rec_lots = rec_shares // 100
            total_buy_rp = rec_lots * 100 * entry_0
            if total_buy_rp > modal_quick:
                rec_lots = int(modal_quick // (entry_0 * 100))
                total_buy_rp = rec_lots * 100 * entry_0
            st.success(
                f"✅ **Maksimal Beli Aman:** **{rec_lots:,} Lot** ({rec_lots * 100:,} lembar) | "
                f"**Total Modal Terpakai:** Rp {total_buy_rp:,.0f} | "
                f"**Maksimal Risiko Jika Kena SL:** Rp {rec_lots * 100 * risk_per_share_0:,.0f}"
            )
            
            # FEATURE 1: SAVE TO PORTFOLIO BUTTON (DIUPDATE DENGAN UPSERT)
            if rec_lots > 0:
                if st.button("📥 Catat ke Portfolio (1 Klik)", use_container_width=True, type="primary", key="btn_save_port_tab0"):
                    status_upsert = upsert_portfolio_position(
                        ticker=ticker,
                        entry_date=date.today().strftime('%Y-%m-%d'),
                        entry_price=float(entry_0),
                        shares=int(rec_lots * 100)
                    )
                    if status_upsert == "averaged":
                        st.toast(f"🔄 {ticker} +{rec_lots} Lot digabung (Average Price + Fee 0.15%)!", icon="💼")
                    else:
                        st.toast(f"✅ {ticker} {rec_lots} Lot dicatat ke Portfolio (+Fee 0.15%)!", icon="💼")
        else:
            st.warning("Jarak Entry dan Stop Loss terlalu rapat untuk menghitung lot.")

    with st.expander("🧠 Alasan Lengkap & Konfirmasi Multi-Timeframe", expanded=True):
        for r in xai_reasons_main:
            st.markdown(r)
        st.markdown(
            f"🧭 **Tren Multi-Timeframe:** Daily `{mtf_main['Daily']}` | Weekly `{mtf_main['Weekly']}` | Monthly `{mtf_main['Monthly']}` &nbsp;|&nbsp; "
            f"🏦 **Smart Money:** `{sig_main['smart_status']} ({sig_main['smart_score']}/4)`"
        )

# ========== TAB 1: GRAFIK ==========
with tab1:
    st.subheader("Candlestick Chart dengan Volume")
    chart_data = data.tail(MAX_CHART_POINTS) if len(data) > MAX_CHART_POINTS else data
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
    fig.add_trace(go.Candlestick(x=chart_data.index, open=chart_data['Open'], high=chart_data['High'],
                                 low=chart_data['Low'], close=chart_data['Close'], name="Price",
                                 showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['SMA20'], name="SMA20", line=dict(width=1), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['SMA50'], name="SMA50", line=dict(width=1), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['support'], name="Support", line=dict(dash='dash', width=1), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['resistance'], name="Resistance", line=dict(dash='dash', width=1), showlegend=True), row=1, col=1)
    vol_data = chart_data['Volume'] if 'Volume' in chart_data.columns else pd.Series(0, index=chart_data.index)
    fig.add_trace(go.Bar(x=chart_data.index, y=vol_data, name="Volume", marker_color='lightblue', showlegend=True), row=2, col=1)
    fig.update_layout(height=600, title_text=f"{ticker} - Candlestick & Volume", showlegend=True, hovermode='x unified')
    fig.update_xaxes(title_text="Tanggal", row=2, col=1)
    fig.update_yaxes(title_text="Harga", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    st.subheader("RSI (14) & MACD")
    col_r, col_m = st.columns(2)
    with col_r:
        st.line_chart(data['RSI'].tail(100))
        st.caption("RSI < 35: Oversold | >70: Overbought")
    with col_m:
        st.line_chart(data[['MACD', 'MACD_signal']].tail(100))
        st.caption("MACD > Signal: Bullish")
    st.subheader("AD, CMF & ATR")
    col_ad, col_cmf, col_atr = st.columns(3)
    with col_ad:
        st.line_chart(data['AD'].tail(100))
        st.caption("Akumulasi/Distribusi")
    with col_cmf:
        st.line_chart(data['CMF'].tail(100))
        st.caption("Chaikin Money Flow")
    with col_atr:
        st.line_chart(data['ATR'].tail(100))
        st.caption("ATR (14) — Volatilitas")

# ========== TAB 2: AI SIGNAL ==========
with tab2:
    if len(data) < 50:
        st.warning(
            f"⚠️ **Data historis terbatas ({len(data)} baris < 50).** "
            f"Sinyal ML dan Smart Money mungkin kurang akurat."
        )

    st.header("🎯 PRIMARY DECISION (Ensemble + Fundamental + Regime)")
    st.metric("Final AI Score", f"{score_main:.1f}%",
              delta=f"{total_adj_main:+.1f}% adj (Fund & ADX)")
    if score_main >= 75:
        st.success("🚀 STRONG BUY SIGNAL")
    elif score_main >= 60:
        st.info("🟡 BUY / HOLD")
    elif score_main >= 45:
        st.warning("⚠️ NEUTRAL / WAIT")
    else:
        st.error("🔻 SELL / AVOID")
    st.caption("Ensemble Dasar: Rule (25%) + ML (25%) + Smart Money (20%) + Macro (20%) + Momentum (10%) + Penyesuaian Fundamental & ADX.")

    if total_adj_main != 0:
        st.caption(
            f"📊 **Ensemble Score:** {raw_ens_main:.1f}% → "
            f"**Setelah Penyesuaian:** {score_main:.1f}% "
            f"(Fundamental {fund_adj_main:+.1f}%, Regime {regime_adj_main:+.1f}%)"
        )

    st.caption(fund_msg_main)
    st.info(reg_main["desc"])

    with st.expander("🧠 Kenapa AI Memberi Skor Ini? (Penjelasan XAI)", expanded=False):
        for r in xai_reasons_main:
            st.markdown(r)

    st.success(f"⚖️ **Rekomendasi Ukuran Posisi AI:** {sizing_note_main}")

    st.subheader("🧩 Ensemble Breakdown")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Rule Engine", f"{brk_main['rule']:.1f}%")
    col2.metric("ML Model", f"{brk_main['ml']:.1f}%")
    col3.metric("Smart Money", f"{brk_main['smart']:.1f}%")
    col4.metric("Macro", sig_main['macro_status'], delta=f"{brk_main['macro']:.1f}%")
    col5.metric("Momentum Reward", f"{brk_main['reward']:.1f}%")
    st.caption(f"Penyesuaian: **Fundamental {fund_adj_main:+.1f}%** | **Regime ADX {regime_adj_main:+.1f}%** (tidak termasuk breakdown di atas)")

    with st.expander("Lihat Detail Komponen"):
        st.write("**Rule Engine:** Trend (Close>SMA20, SMA20>SMA50, MACD>Signal) + bonus RSI oversold + konfirmasi volume. RSI<30 & harga<SMA20 → di-blacklist (falling knife).")
        st.write("**ML Model:** RandomForest (probabilitas naik 5 hari ke depan, dengan validasi train/test). Fitur terstandar (rasio): dist_SMA20, dist_SMA50, MACD_diff, vol_ratio, return_5d, volatility.")
        st.write("**Smart Money:** CMF, AD trend, volume spike, harga vs SMA20.")
        st.write("**Macro:** IHSG trend, USD/IDR, Nasdaq.")
        st.write("**Momentum Reward:** Frekuensi hari naik + magnitude (Sharpe-like, sigmoid) dalam 20 hari terakhir.")
        st.write("**Fundamental Adjustment:** PER ≤ 0 → -10% (rugi). PBV > 8 & ROE tersedia & ROE < 5% → -5%. PBV > 8 & ROE sehat/tidak ada → netral. PER ≤ 15 & PBV ≤ 2 → +5%. Cache 1 jam.")
        st.write("**Market Regime (ADX):** ADX ≥ 25 = Trending Kuat (+3%). 20 ≤ ADX < 25 = Transisi (0%). ADX < 20 = Sideways (-4%). Waspadai false breakout saat sideways.")
        st.write("**Dynamic Position Sizing:** Skor ≥80 & Risk ON → 2% risiko. Skor ≥70 → 1.5%. Skor ≥60 → 1%. Skor <60 → 0.5%. Selalu sesuaikan dengan toleransi pribadi.")

    st.divider()
    st.subheader("🎯 Risk Meter")
    returns = data['Close'].pct_change().dropna()
    if len(returns) > 0:
        pp = {"1d": 252, "1wk": 52, "1mo": 12}.get(timeframe, 252)
        annual_vol = returns.std() * np.sqrt(pp) * 100
    else:
        annual_vol = 0.0
    if annual_vol < 15:
        st.success(f"Risk Level: LOW ({annual_vol:.1f}% annual)")
    elif annual_vol < 30:
        st.warning(f"Risk Level: MEDIUM ({annual_vol:.1f}% annual)")
    else:
        st.error(f"Risk Level: HIGH ({annual_vol:.1f}% annual)")

    st.divider()
    st.subheader("🔎 Konfirmasi Sekunder (bukan rekomendasi utama)")
    st.caption("Panel di bawah ini adalah konfirmasi tambahan. Gunakan **PRIMARY DECISION** di atas sebagai rekomendasi utama. Klik untuk membuka.")

    with st.expander("🔎 Lihat Analisis & Skor Sekunder", expanded=False):
        st.subheader("📊 Probability Engine (Rule-based)")
        bull = bear = 0
        rsi = safe_last(data['RSI'], 50)
        close = safe_last(data['Close'])
        sma20 = safe_last(data['SMA20'], close)
        macd = safe_last(data['MACD'], 0)
        macd_signal = safe_last(data['MACD_signal'], 0)
        if rsi < 35: bull += 1
        else: bear += 1
        if close > sma20: bull += 1
        else: bear += 1
        if macd > macd_signal: bull += 1
        else: bear += 1
        total = bull + bear
        if total > 0:
            bull_prob = (bull/total)*100
            bear_prob = (bear/total)*100
        else:
            bull_prob = bear_prob = 50
        st.write(f"📈 Bullish: {bull_prob:.1f}% | 📉 Bearish: {bear_prob:.1f}%")

        st.subheader("🔥 Momentum Detector")
        if len(data) >= 6:
            momentum = data['Close'].pct_change(5).iloc[-1] * 100
            if pd.isna(momentum):
                momentum = 0
        else:
            momentum = 0
        if momentum > 5:
            st.success("Strong Up Momentum")
        elif momentum > 2:
            st.info("Moderate Up Momentum")
        elif momentum < -5:
            st.error("Strong Down Momentum")
        else:
            st.warning("Sideways")

        col_brk, col_vol = st.columns(2)
        with col_brk:
            st.subheader("🚀 Breakout Detector")
            st.caption("Konfirmasi: closing di atas resistance + filter ATR (0.5×ATR atau 0.5% dari resistance).")
            bs = breakout_status(data)
            if bs['state'] == "confirmed":
                st.success(
                    f"✅ CONFIRMED BREAKOUT (+{bs['excess_pct']:.2f}% di atas resistance "
                    f"{bs['resistance']:.2f}, threshold {bs['threshold']:.2f})"
                )
            elif bs['state'] == "pending":
                st.warning(
                    f"⚠️ Breakout BELUM terkonfirmasi: excess {bs['excess']:.2f} "
                    f"< threshold {bs['threshold']:.2f} (butuh ≥ {bs['excess_pct']:.2f}% atau 0.5×ATR)"
                )
            elif bs['state'] == "no_data":
                st.info("Data tidak cukup untuk deteksi breakout.")
            else:
                st.info("Tidak ada breakout (harga masih di bawah resistance).")
        with col_vol:
            st.subheader("🚨 Volume Alert")
            if has_volume(volume):
                vol_last = safe_last(volume)
                vol_ma = safe_last(data['Volume_MA'])
                if vol_ma > 0 and vol_last > vol_ma * st.session_state.user_volume_spike_threshold:
                    st.success("Volume Spike Detected")
                else:
                    st.write("Normal Volume")
            else:
                st.info("Volume tidak tersedia")

        st.header("🚀 GOD MODE TRADING ENGINE (Secondary)")
        price = safe_last(data['Close'])
        support = safe_last(data['support'], price * 0.95)
        resistance = safe_last(data['resistance'], price * 1.05)
        entry = round_idx_tick((support + price) / 2, ticker, mode="nearest")

        atr_val = atr_display
        if atr_val > 0:
            sl_atr = entry - ATR_STOP_MULT * atr_val
            if 0 < sl_atr < entry:
                stoploss = round_idx_tick(sl_atr, ticker, mode="floor")
                sl_method = f"ATR-based (Entry − {ATR_STOP_MULT:.0f}×ATR)"
            else:
                stoploss = round_idx_tick(support * 0.97, ticker, mode="floor")
                sl_method = "Fallback support-based (SL ATR tidak valid)"
        else:
            stoploss = round_idx_tick(support * 0.97, ticker, mode="floor")
            sl_method = "Fallback support-based (ATR tidak tersedia)"

        target1 = round_idx_tick(resistance, ticker, mode="floor")
        risk_amount = entry - stoploss
        reward = target1 - entry
        rr = reward / risk_amount if risk_amount > 0 else 0
        col_e, col_s, col_t = st.columns(3)
        col_e.metric("🎯 Smart Entry", f"{entry:.2f}")
        col_s.metric("🛑 Stoploss", f"{stoploss:.2f}", help=sl_method)
        col_t.metric("💰 Target 1", f"{target1:.2f}")
        st.caption(f"**Stop Loss method:** {sl_method} | ATR(14) = {atr_display_str}")
        st.write(f"**Risk Reward Ratio:** 1 : {rr:.2f}")
        if rr > 2:
            st.success("Good Trade Setup")
        elif rr > 1:
            st.warning("Moderate Setup")
        else:
            st.error("Bad Setup")

        col_ts, col_bs2 = st.columns(2)
        with col_ts:
            st.subheader("📈 Trend Score")
            trend_score = 0
            if price > safe_last(data['SMA20']): trend_score += 1
            if safe_last(data['SMA20']) > safe_last(data['SMA50']): trend_score += 1
            if safe_last(data['RSI'], 50) > 50: trend_score += 1
            st.write(f"Trend Score: {trend_score}/3")
        with col_bs2:
            st.subheader("🔥 Breakout Strength")
            bs2 = breakout_status(data)
            if bs2['state'] == "confirmed":
                st.success(f"✅ CONFIRMED (+{bs2['excess_pct']:.2f}%, threshold {bs2['threshold']:.2f})")
            elif bs2['state'] == "pending":
                st.warning(f"⚠️ Belum terkonfirmasi (+{bs2['excess_pct']:.2f}%, butuh ≥ {bs2['threshold']:.2f})")
            else:
                st.write("No Breakout")

        st.subheader("🧠 FINAL GOD SIGNAL")
        god_score = 0
        if rr > 2: god_score += 1
        if trend_score >= 2: god_score += 1
        if safe_last(data['RSI'], 50) < 70: god_score += 1
        if price > safe_last(data['SMA20']): god_score += 1
        if god_score >= 3:
            st.success("🚀 GOD MODE BUY")
        elif god_score == 2:
            st.warning("⚡ SPEC BUY")
        else:
            st.error("❌ NO TRADE")

        st.subheader("🧭 Multi Timeframe Confirmation")
        col1, col2, col3 = st.columns(3)
        col1.metric("Daily", mtf_main["Daily"])
        col2.metric("Weekly", mtf_main["Weekly"])
        col3.metric("Monthly", mtf_main["Monthly"])
        bull_count = list(mtf_main.values()).count("Bullish")
        if bull_count == 3:
            st.success("🚀 Strong Multi-Timeframe Bullish")
        elif bull_count == 2:
            st.info("🟡 Moderate Bullish")
        else:
            st.warning("⚠️ Weak Trend")

        st.subheader("🏦 Smart Money Flow")
        smart_score = sig_main['smart_score']
        smart_status = sig_main['smart_status']
        col1, col2 = st.columns(2)
        col1.metric("Smart Money Score", f"{smart_score}/4")
        col2.metric("Status", smart_status)
        if smart_status == "Accumulation":
            st.success("💰 Smart Money Accumulating")
        elif smart_status == "Distribution":
            st.error("⚠️ Smart Money Distributing")
        elif smart_status == "Data Tidak Cukup":
            st.warning("⚠️ Data historis kurang (<20 baris). Smart Money tidak dapat dihitung andal — saham baru/illikuid.")
        else:
            st.info("Sideways / Neutral")

        st.subheader("🌍 Macro Market Filter")
        macro_status = sig_main['macro_status']
        macro_score = sig_main['macro_score']
        col1, col2 = st.columns(2)
        col1.metric("Macro Condition", macro_status)
        col2.metric("Score", f"{macro_score}/3")
        if macro_status == "Risk ON":
            st.success("📈 Market Supportive")
        elif macro_status == "Risk OFF":
            st.error("⚠️ Market Risk-Off")
        else:
            st.info("Market Neutral")

        st.subheader("🔄 Sector Rotation")
        best_sector = sig_main['best_sector']
        st.metric("Leading Sector", best_sector)
        _, sector_data = get_sector_rotation()
        for sector, val in sector_data.items():
            st.write(f"{sector}: {val:.2%}")

        st.subheader("🎯 Legacy Confidence (Secondary)")
        confidence = sig_main['confidence']
        st.metric("Confidence Score", f"{confidence}%")
        if confidence >= 75:
            st.success("🚀 High Probability Trade")
        elif confidence >= 60:
            st.info("👍 Moderate Probability")
        else:
            st.warning("⚠️ Low Confidence")

        st.subheader("🧠 Weighted Decision Engine (PRO, Secondary)")
        weighted_score = weighted_decision_engine(data, volume, ticker, timeframe)
        st.metric("Weighted Score", f"{weighted_score}%")
        if weighted_score >= 75:
            st.success("🚀 STRONG BUY (High Confidence)")
        elif weighted_score >= 60:
            st.info("👍 BUY (Moderate)")
        elif weighted_score >= 45:
            st.warning("🟡 HOLD / WAIT")
        else:
            st.error("🔻 AVOID")

# ========== TAB 3: SCANNER ==========
with tab3:
    st.subheader("🔥 SUPER FAST MARKET SCANNER")

    WATCHLIST_PRESETS = {
        "MSCI & Big Caps (Top Likuid)": [
            "BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "TLKM.JK",
            "ASII.JK", "AMMN.JK", "BREN.JK", "TPIA.JK", "ADRO.JK",
            "UNTR.JK", "ICBP.JK", "INDF.JK", "KLBF.JK", "PGAS.JK"
        ],
        "Perbankan & Keuangan": [
            "BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "BRIS.JK",
            "BBTN.JK", "BDMN.JK", "NISP.JK", "BNGA.JK", "ARTO.JK"
        ],
        "Tambang, Energi & Komoditas": [
            "ADRO.JK", "PTBA.JK", "ITMG.JK", "ANTM.JK", "MDKA.JK",
            "INCO.JK", "AMMN.JK", "MEDC.JK", "PGAS.JK", "UNTR.JK"
        ],
        "Consumer & Telco": [
            "ICBP.JK", "INDF.JK", "UNVR.JK", "KLBF.JK", "MYOR.JK",
            "TLKM.JK", "EXCL.JK", "ISAT.JK", "CPIN.JK", "JPFA.JK"
        ],
        "IHSG Blue Chips (Legacy)": IHSG_BLUE_CHIPS,
        "Custom (Ketik Sendiri)": []
    }

    col_w1, col_w2 = st.columns([1, 2])
    with col_w1:
        selected_preset = st.selectbox("Pilih Daftar Saham", list(WATCHLIST_PRESETS.keys()))
    with col_w2:
        if selected_preset == "Custom (Ketik Sendiri)":
            custom_input = st.text_input(
                "Masukkan kode saham (pisahkan dengan koma)",
                value="BBCA, BBRI, BMRI, BBNI, AMMN, BREN, ADRO, ANTM",
                help="Ketik kode tanpa .JK (otomatis ditambah). Contoh: BBCA, BBRI, TLKM"
            )
            
            # PEMBATAS 15 SAHAM
            raw_custom = [fix_ticker(t) for t in custom_input.split(",") if t.strip()]
            if len(raw_custom) > 15:
                st.warning("⚠️ Maksimal 15 saham per scan agar hemat RAM & tidak diblokir Yahoo Finance.")
            scan_tickers = raw_custom[:15]
        else:
            scan_tickers = WATCHLIST_PRESETS[selected_preset]
            st.text_input(
                "Daftar emiten yang akan dipindai",
                value=", ".join([t.replace(".JK", "") for t in scan_tickers]),
                disabled=True,
                key=f"preset_preview_{selected_preset}"
            )

    if st.button("🚀 Scan Sekarang", type="primary", use_container_width=True):
        if not scan_tickers:
            st.warning("Daftar saham kosong. Masukkan minimal 1 kode saham.")
        else:
            with st.spinner(f"Memindai {len(scan_tickers)} saham..."):
                scan_df = scan_market_fast(scan_tickers)
            if not scan_df.empty:
                st.dataframe(scan_df.sort_values(by=["Score", "RSI"], ascending=[False, True]),
                             use_container_width=True, hide_index=True)
                st.subheader("🎯 TOP 5 BUY")
                top5 = scan_df.sort_values(by=["Score", "RSI"], ascending=[False, True]).head(5)
                st.dataframe(top5, use_container_width=True, hide_index=True)
            else:
                st.warning("Tidak ada data yang berhasil ditarik. Coba ulangi beberapa saat lagi.")

# ========== TAB 4: PORTFOLIO ==========
with tab4:
    st.subheader("📁 Portfolio Tracker")
    with st.expander("➕ Tambah Posisi Baru"):
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        with col_t1:
            ticker_entry = st.text_input("Ticker", key="entry_ticker", help="Contoh: BBCA.JK")
        with col_t2:
            entry_date = st.date_input("Tanggal Entry", value=date.today())
        with col_t3:
            entry_price = st.number_input("Harga Entry", min_value=0.0, step=10.0)
        with col_t4:
            lots_entry = st.number_input("Jumlah Lot (1 Lot = 100 lbr)", min_value=1, step=1)
        if st.button("Simpan Posisi"):
            if ticker_entry and entry_price > 0 and lots_entry > 0:
                clean_t = fix_ticker(ticker_entry)
                status_up = upsert_portfolio_position(
                    ticker=clean_t,
                    entry_date=entry_date.strftime('%Y-%m-%d'),
                    entry_price=float(entry_price),
                    shares=int(lots_entry * 100)
                )
                if status_up == "averaged":
                    st.success(f"Posisi {clean_t} digabung (Average Price termasuk fee beli 0.15%)!")
                else:
                    st.success(f"Posisi {clean_t} {lots_entry} Lot ditambahkan (termasuk fee beli 0.15%)!")
                st.rerun()
            else:
                st.error("Isi semua field dengan benar.")

    if st.session_state.portfolio:
        portfolio_df = pd.DataFrame(st.session_state.portfolio)
        unique_tickers = portfolio_df['ticker'].unique().tolist()
        current_prices = get_portfolio_current_prices(unique_tickers)
        portfolio_df['Lot'] = (portfolio_df['shares'] // 100).astype(int)
        portfolio_df['current_price'] = portfolio_df['ticker'].map(current_prices)
        # P&L bersih setelah dikurangi estimasi fee jual 0.25%
        net_sell_price = portfolio_df['current_price'] * (1.0 - 0.0025)
        portfolio_df['unrealized_pnl'] = (net_sell_price - portfolio_df['entry_price']) * portfolio_df['shares']
        portfolio_df['pnl_pct'] = np.where(
            portfolio_df['entry_price'] > 0,
            ((net_sell_price - portfolio_df['entry_price']) / portfolio_df['entry_price']) * 100,
            0
        )
        st.dataframe(portfolio_df[['ticker', 'entry_date', 'Lot', 'shares', 'entry_price', 'current_price', 'unrealized_pnl', 'pnl_pct']], use_container_width=True)
        total_pnl = portfolio_df['unrealized_pnl'].sum()
        st.metric("Total Unrealized P&L (Net Fee BEI)", f"Rp {total_pnl:,.2f}", delta=f"{total_pnl:+,.2f}")

        col_hapus, col_exp, _ = st.columns([1, 1, 1])
        with col_hapus:
            if st.button("Hapus Semua Posisi", use_container_width=True):
                st.session_state.portfolio = []
                st.rerun()
        with col_exp:
            csv_data = pd.DataFrame(st.session_state.portfolio).to_csv(index=False).encode('utf-8')
            st.download_button(
                label="💾 Simpan Portfolio (CSV)",
                data=csv_data,
                file_name=f"portfolio_{date.today()}.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("Belum ada posisi. Gunakan form di atas untuk menambahkan.")

    uploaded_port = st.file_uploader("📂 Muat Portfolio dari CSV", type=["csv"], key="portfolio_upload")
    if uploaded_port is not None:
        try:
            loaded_df = pd.read_csv(uploaded_port)
            required_cols = {'ticker', 'entry_date', 'entry_price', 'shares'}
            if required_cols.issubset(loaded_df.columns):
                st.session_state.portfolio = loaded_df[list(required_cols)].to_dict('records')
                st.success("Portfolio berhasil dimuat!")
                st.rerun()
            else:
                st.error("Format CSV tidak sesuai. Kolom wajib: ticker, entry_date, entry_price, shares.")
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")

    st.divider()
    st.subheader("📐 Position Sizing Calculator")
    atr_for_sl = atr_display
    if atr_for_sl > 0 and last_close > ATR_STOP_MULT * atr_for_sl:
        atr_sl_default = round_idx_tick(last_close - ATR_STOP_MULT * atr_for_sl, ticker, mode="floor")
    else:
        atr_sl_default = round_idx_tick(last_close * 0.97, ticker, mode="floor") if last_close else 0.0

    col_cap, col_risk, col_sl = st.columns(3)
    with col_cap:
        capital = st.number_input("Modal (Rp)", min_value=0.0, value=100_000_000.0, step=10_000_000.0)
    with col_risk:
        # PATCH 3 (FIXED): Integrasi rekomendasi AI menggunakan on_click callback
        ai_risk = st.session_state.get('_ai_risk_pct')
        ai_note = st.session_state.get('_ai_risk_note', '')

        if 'risk_pct_input_widget' not in st.session_state:
            st.session_state['risk_pct_input_widget'] = float(ai_risk) if ai_risk else 2.0

        def _apply_ai_risk():
            st.session_state['risk_pct_input_widget'] = float(st.session_state['_ai_risk_pct'])

        risk_percent = st.number_input(
            "Risiko per Trade (%)",
            min_value=0.0, max_value=100.0, step=0.5,
            key="risk_pct_input_widget",
            help="Default mengikuti rekomendasi AI jika Tab AI Signal sudah dibuka. Bisa diubah manual."
        )

        if ai_risk:
            st.caption(f"🤖 AI: **{ai_risk:.2f}%** — {ai_note}")
            st.button(
                "📥 Pakai Rekomendasi AI",
                key="use_ai_risk_btn",
                use_container_width=True,
                on_click=_apply_ai_risk
            )
        else:
            st.caption("🤖 Buka Tab **AI Signal** dulu untuk rekomendasi ukuran posisi otomatis.")
    with col_sl:
        use_atr_sl = st.checkbox(f"Gunakan ATR-based SL (Entry − {ATR_STOP_MULT:.0f}×ATR)",
                                 value=(atr_for_sl > 0),
                                 help="Disarankan: menyesuaikan stop loss dengan volatilitas historis saham.")
        if use_atr_sl and atr_for_sl > 0:
            stoploss_price = st.number_input("Stop Loss (Rp)", min_value=0.0,
                                             value=float(atr_sl_default), key="sl_atr_input")
            st.caption(f"ATR(14) = {atr_for_sl:.2f} → SL = {last_close:.2f} − {ATR_STOP_MULT:.0f}×{atr_for_sl:.2f} = {atr_sl_default:.2f} (fraksi BEI)")
        else:
            stoploss_price = st.number_input("Stop Loss (Rp)", min_value=0.0,
                                             value=float(last_close * 0.97) if last_close else 0.0,
                                             key="sl_manual_input")

    if risk_percent > MAX_RISK_PCT_WARNING:
        st.warning(
            f"⚠️ **Risiko per trade ({risk_percent}%) melebihi batas toleransi umum "
            f"({MAX_RISK_PCT_WARNING:.0f}% dari modal).** Pertimbangkan menurunkan risiko "
            f"atau memperbesar stop loss untuk menghindari kerugian besar pada satu transaksi."
        )

    if capital > 0 and risk_percent > 0 and stoploss_price > 0 and last_close > 0:
        risk_amount_calc = capital * (risk_percent / 100)
        price_risk = last_close - stoploss_price
        if price_risk > 0:
            suggested_shares = int(risk_amount_calc / price_risk)
            position_value = suggested_shares * last_close
            st.write(f"**Jumlah saham yang direkomendasikan:** {suggested_shares:,} lembar")
            st.write(f"**Risiko per transaksi:** Rp {risk_amount_calc:,.2f} ({risk_percent}% dari modal)")
            st.write(f"Nilai posisi: Rp {position_value:,.2f} ({position_value/capital*100:.1f}% dari modal)")
            if position_value > capital:
                st.error("❌ Nilai posisi melebihi modal! Turunkan jumlah saham atau perbesar stop loss.")
            elif position_value > capital * 0.5:
                st.warning("⚠️ Nilai posisi > 50% modal. Pertimbangkan diversifikasi.")
        else:
            st.warning("Stop loss harus di bawah harga saat ini.")
    else:
        st.info("Masukkan modal, risiko, dan stop loss untuk menghitung.")

    st.divider()
    st.subheader("📊 Portfolio Optimizer (Markowitz)")
    st.markdown("Optimasi alokasi portofolio berdasarkan **mean-variance optimization** (Sharpe ratio maksimum).")
    if not SCIPY_AVAILABLE:
        st.warning("Library 'scipy' tidak tersedia. Optimizer tidak bisa berjalan. Silakan install scipy.")
    else:
        optimizer_mode = st.radio("Pilih aset untuk optimasi:",
                                   ("Gunakan saham dari portfolio", "Pilih saham sendiri"),
                                   horizontal=True)
        if optimizer_mode == "Gunakan saham dari portfolio":
            if st.session_state.portfolio:
                tickers_opt = list(set([p['ticker'] for p in st.session_state.portfolio]))
                st.info(f"Optimasi untuk {len(tickers_opt)} saham: {', '.join(tickers_opt)}")
            else:
                st.warning("Portfolio kosong. Silakan tambah posisi atau pilih 'Pilih saham sendiri'.")
                tickers_opt = []
        else:
            default_tickers = IHSG_BLUE_CHIPS[:5]
            tickers_input = st.text_input("Masukkan ticker (pisahkan koma)",
                                          value=",".join(default_tickers),
                                          help="Contoh: BBCA.JK,BBRI.JK,TLKM.JK")
            tickers_opt = [fix_ticker(t.strip()) for t in tickers_input.split(",") if t.strip()]
        if tickers_opt and len(tickers_opt) >= 2:
            period_opt = st.selectbox("Periode data untuk optimasi", ["1y", "2y", "6mo"], index=0)
            with st.spinner("Menghitung optimasi portofolio..."):
                returns_opt = get_portfolio_returns(tuple(tickers_opt), period=period_opt)
                if returns_opt.empty or len(returns_opt.columns) < 2:
                    st.error("Data tidak cukup untuk optimasi. Coba periode lain atau periksa ticker.")
                else:
                    opt_weights = optimize_portfolio(returns_opt)
                    opt_return, opt_vol, opt_sharpe = portfolio_statistics(opt_weights, returns_opt, returns_opt.cov())
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Expected Annual Return", f"{opt_return*100:.2f}%")
                    col2.metric("Expected Volatility", f"{opt_vol*100:.2f}%")
                    col3.metric("Sharpe Ratio", f"{opt_sharpe:.3f}")
                    weights_df = pd.DataFrame({
                        "Saham": tickers_opt,
                        "Bobot Optimal": opt_weights,
                        "Bobot (%)": [f"{w*100:.1f}%" for w in opt_weights]
                    }).sort_values("Bobot Optimal", ascending=False)
                    st.dataframe(weights_df, use_container_width=True)
                    fig_pie = go.Figure(data=[go.Pie(labels=tickers_opt, values=opt_weights, hole=0.4)])
                    fig_pie.update_layout(title="Alokasi Optimal", height=400)
                    st.plotly_chart(fig_pie, use_container_width=True)
                    st.caption("Optimasi menggunakan metode Mean-Variance (Markowitz) dengan maksimasi Sharpe ratio. Asumsi risk-free rate = 0. Hasil hanya untuk edukasi.")
        else:
            st.info("Pilih minimal 2 saham untuk optimasi.")

# ========== TAB 5: BACKTEST ==========
with tab5:
    st.header("🧪 Backtesting Strategi")
    if not has_volume(volume):
        st.info("Catatan: Data volume tidak tersedia untuk indeks")
    st.subheader("📈 Backtest Strategi (RSI + SMA)")
    col1, col2, col3 = st.columns(3)
    with col1:
        rsi_buy = st.slider("RSI Buy Threshold", min_value=20, max_value=45, value=35, step=1)
    with col2:
        rsi_sell = st.slider("RSI Sell Threshold", min_value=60, max_value=85, value=70, step=1)
    with col3:
        sma_period = st.slider("SMA Period", min_value=10, max_value=50, value=20, step=5)
    
    commission = st.checkbox("Include Fee Broker BEI (0.15% Beli / 0.25% Jual)", value=True,
                             help="Sesuai standar rata-rata fee transaksi sekuritas Indonesia termasuk pajak jual.")
    b_comm = 0.0015 if commission else 0.0
    s_comm = 0.0025 if commission else 0.0

    with st.spinner("Menjalankan backtest..."):
        bt_result = backtest_strategy(data, rsi_buy=rsi_buy, rsi_sell=rsi_sell,
                                      sma_period=sma_period, buy_comm=b_comm, sell_comm=s_comm)
    if bt_result:
        col_ret, col_trades, col_bh = st.columns(3)
        col_ret.metric("Total Return", f"{bt_result['total_return']:.2f}%")
        col_trades.metric("Jumlah Transaksi", bt_result['num_trades'])
        col_bh.metric("Buy & Hold Return", f"{bt_result['bh_return']:.2f}%")

        col_mdd, col_pf, col_wr = st.columns(3)
        col_mdd.metric(
            "Max Drawdown (MDD)", f"{bt_result['mdd']:.2f}%",
            help="Penurunan terbesar dari puncak ekuitas. Semakin kecil (mendekati 0), semakin baik."
        )
        pf_val = bt_result['profit_factor']
        pf_display = "∞" if pf_val == float('inf') else f"{pf_val:.2f}"
        col_pf.metric(
            "Profit Factor", pf_display,
            help="Total profit / total loss. >1 berarti profit lebih besar dari loss (profitable)."
        )
        col_wr.metric(
            "Win Rate", f"{bt_result['win_rate']:.1f}%",
            help="Persentase transaksi yang menghasilkan profit."
        )

        st.write(f"**Modal Akhir:** Rp {bt_result['final_capital']:,.2f}")

        if bt_result['mdd'] < -20:
            st.warning(f"⚠️ MDD {bt_result['mdd']:.2f}% cukup dalam. Strategi berisiko besar pada periode drawdown.")
        if pf_val != float('inf') and pf_val < 1.0 and bt_result['num_trades'] > 0:
            st.error(f"❌ Profit Factor {pf_val:.2f} < 1.0 — strategi merugi secara keseluruhan.")
        elif pf_val > 1.5:
            st.success(f"✅ Profit Factor {pf_val:.2f} > 1.5 — strategi profitable secara historis.")

        if not IS_CLOUD and len(bt_result['equity_curve']) > 0:
            st.subheader("📈 Equity Curve")
            equity_df = pd.DataFrame({
                'Date': bt_result['equity_dates'],
                'Equity': bt_result['equity_curve']
            })
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(x=equity_df['Date'], y=equity_df['Equity'], mode='lines', name='Equity'))
            fig_eq.update_layout(title="Pertumbuhan Modal", xaxis_title="Tanggal", yaxis_title="Nilai (Rp)", height=400)
            st.plotly_chart(fig_eq, use_container_width=True, config={'displayModeBar': False})
        with st.expander("Lihat Detail Transaksi"):
            if bt_result['trades']:
                st.dataframe(pd.DataFrame(bt_result['trades'], columns=['Tipe', 'Tanggal', 'Harga']))
            else:
                st.info("Tidak ada transaksi.")
        with st.expander("Lihat P&L per Transaksi"):
            if bt_result['realized_pnls']:
                pnl_df = pd.DataFrame({
                    'Trade #': range(1, len(bt_result['realized_pnls']) + 1),
                    'P&L (Rp)': [f"{p:,.0f}" for p in bt_result['realized_pnls']],
                    'Status': ['Profit' if p > 0 else 'Loss' if p < 0 else 'Flat'
                               for p in bt_result['realized_pnls']]
                })
                st.dataframe(pnl_df, use_container_width=True)
            else:
                st.info("Belum ada trade tertutup.")
    else:
        st.warning(f"Data tidak cukup untuk backtest. Minimal 50 baris, saat ini {len(data)} baris.")
    if IS_CLOUD:
        st.info("💡 **Mode Cloud:** ML global nonaktif, ensemble tetap jalan dengan model per ticker.")

# ========== TAB 6: INFO ==========
with tab6:
    if not ticker.startswith('^'):
        st.subheader("📊 Fundamental Details")
        fund = get_fundamental_details(ticker)
        if fund:
            div_yield_val = fund.get('div_yield')
            if div_yield_val is not None and pd.notna(div_yield_val):
                if div_yield_val > 1:
                    div_str = f"{div_yield_val:.2f}%"
                else:
                    div_str = f"{div_yield_val*100:.2f}%"
            else:
                div_str = "N/A"
            col1, col2 = st.columns(2)
            with col1:
                st.metric("PER (TTM)", f"{fund['pe']:.2f}" if pd.notna(fund['pe']) else "N/A")
                st.metric("PBV", f"{fund['pb']:.2f}" if pd.notna(fund['pb']) else "N/A")
                st.metric("Dividend Yield", div_str)
                st.metric("Market Cap", f"{fund['market_cap']/1e12:.2f}T" if pd.notna(fund['market_cap']) else "N/A")
                st.metric("Sektor", fund['sector'] if fund['sector'] else "N/A")
            with col2:
                st.metric("ROA", f"{fund['roa']*100:.2f}%" if pd.notna(fund['roa']) else "N/A")
                st.metric("ROE", f"{fund['roe']*100:.2f}%" if pd.notna(fund['roe']) else "N/A")
                st.metric("Debt to Equity", f"{fund['debt_to_equity']:.2f}" if pd.notna(fund['debt_to_equity']) else "N/A")
                st.metric("Profit Margin", f"{fund['profit_margin']*100:.2f}%" if pd.notna(fund['profit_margin']) else "N/A")
                st.metric("Revenue Growth (YoY)", f"{fund['revenue_growth']*100:.2f}%" if pd.notna(fund['revenue_growth']) else "N/A")
        else:
            st.info("Data fundamental tidak tersedia untuk ticker ini.")
    else:
        st.info("Data fundamental tidak tersedia untuk indeks.")
    with st.expander("📖 Glossary (Klik untuk lihat)"):
        st.markdown("""
        **RSI** < 35: Oversold | >70: Overbought  
        **SMA20/50**: Harga > SMA = uptrend  
        **MACD > Signal**: Bullish  
        **ATR (14)**: Average True Range — ukuran volatilitas harga. Dipakai untuk filter breakout & stop loss dinamis.  
        **ADX (14)**: Average Directional Index — ukuran kekuatan tren. ≥25 trending, <20 sideways.  
        **Volume > Volume MA**: Volume di atas rata-rata  
        **AD > 0**: Akumulasi (tekanan beli)  
        **CMF > 0**: Tekanan beli  
        **Risk Reward Ratio**: Target/risk > 2 = good setup  
        **ATR-based Stop Loss**: SL = Entry − 2×ATR (menyesuaikan volatilitas saham).  
        **Confirmed Breakout**: Harga close > resistance + max(0.5% × resistance, 0.5×ATR). Menghindari fake breakout.  
        **Fraksi Harga BEI**: Rp 1 (<200), Rp 2 (200-500), Rp 5 (500-2000), Rp 10 (2000-5000), Rp 25 (≥5000). Entry → terdekat, SL & Target → floor.  
        **Fundamental Adjustment**: PER ≤ 0 → -10% (rugi). PBV > 8 & ROE tersedia & ROE < 5% → -5%. PBV > 8 & ROE sehat/tidak ada → netral. PER ≤ 15 & PBV ≤ 2 → +5%. Cache 1 jam.  
        **Market Regime (ADX)**: Trending ≥25 → +3%. Transisi 20-25 → 0%. Sideways <20 → -4%.  
        **Dynamic Sizing**: Skor ≥80 & Risk ON → 2% risiko. ≥70 → 1.5%. ≥60 → 1%. <60 → 0.5%.  
        **XAI (Explainable AI)**: Penjelasan naratif komponen apa yang mendorong/menahan skor.  
        **Max Drawdown (MDD)**: Penurunan terbesar dari puncak ekuitas. Semakin kecil, semakin baik.  
        **Profit Factor**: Total profit / total loss. >1 = profitable.  
        **Win Rate**: Persentase transaksi profit.  
        **Ensemble AI Score**: Rule (25%) + ML (25%) + Smart Money (20%) + Macro (20%) + Momentum (10%) + Fund & ADX  
        **Rule Engine**: Trend-following (Close>SMA20, SMA20>SMA50, MACD>Signal) + bonus RSI<40 + konfirmasi volume. RSI<30 & harga<SMA20 → blacklist falling knife  
        **ML Model**: RandomForest dengan fitur TERSTANDAR (rasio: dist_SMA20, dist_SMA50, MACD_diff, vol_ratio, return_5d, volatility)  
        **Smart Money**: Deteksi akumulasi/distribusi institusi  
        **Macro Filter**: Risk ON/OFF berdasarkan IHSG, USD/IDR, Nasdaq  
        **Momentum Reward**: Frekuensi hari naik + magnitude (Sharpe-like, sigmoid) dalam 20 hari terakhir  
        **Multi Timeframe**: Bullish jika harga > SMA20 di daily, weekly, monthly  
        **Portfolio Optimizer**: Mean-variance optimization untuk alokasi aset optimal  
        **PRIMARY vs SECONDARY**: Hanya Ensemble yang menjadi rekomendasi utama. Panel lain konfirmasi sekunder.
        """)

# ========== TAB 7: SMART MONEY ==========
with tab7:
    st.header("🏦 Smart Money / Bandarmology Proxy")
    st.markdown("Deteksi akumulasi/distribusi berdasarkan volume dan harga.")
    if not data.empty:
        smart_score, smart_status = calculate_smart_money(data)
        st.metric("Smart Money Score", f"{smart_score}/4")
        st.metric("Status", smart_status)
        if smart_status == "Accumulation":
            st.success("💰 Smart Money sedang mengakumulasi (tekanan beli).")
        elif smart_status == "Distribution":
            st.error("⚠️ Smart Money mendistribusikan (tekanan jual).")
        elif smart_status == "Data Tidak Cukup":
            st.warning(
                "⚠️ **Data Tidak Cukup** — Saham ini memiliki <20 baris historis "
                "(kemungkinan IPO baru atau sangat illikuid). Smart Money tidak dapat dihitung andal."
            )
        else:
            st.info("Netral, belum ada sinyal kuat.")

        if smart_status != "Data Tidak Cukup":
            st.subheader("Komponen Score")
            cmf_ok = safe_last(data['CMF']) > 0
            ad_ok = safe_last(data['AD']) > data['AD'].iloc[-5] if len(data) >= 5 else False
            vol_ok = has_volume(data['Volume']) and safe_last(data['Volume']) > safe_last(data['Volume_MA']) * 1.5
            price_ok = safe_last(data['Close']) > safe_last(data['SMA20'])
            st.write(f"✅ CMF > 0: {cmf_ok}")
            st.write(f"✅ AD Naik (5 hari): {ad_ok}")
            st.write(f"✅ Volume Spike (>1.5x MA): {vol_ok}")
            st.write(f"✅ Harga > SMA20: {price_ok}")
    else:
        st.warning("Data tidak cukup.")

# ========== TAB 8: MACRO MARKET ==========
with tab8:
    st.header("🌍 Macro Market Dashboard")
    st.markdown("Kondisi makro global untuk filter keputusan.")
    macro_status, macro_score = get_macro_signal()
    st.metric("Macro Condition", macro_status)
    st.metric("Macro Score", f"{macro_score}/3")
    if macro_status == "Risk ON":
        st.success("📈 Kondisi mendukung risk-on. Peluang lebih tinggi.")
    elif macro_status == "Risk OFF":
        st.error("⚠️ Kondisi risk-off. Hindari agresif.")
    else:
        st.info("Netral.")
    try:
        ihsg, usd, nasdaq = get_macro_data_async()
        st.subheader("Data Terkini")
        col1, col2, col3 = st.columns(3)
        if len(ihsg) > 0:
            col1.metric("IHSG", f"{safe_last(ihsg):.2f}", f"{((safe_last(ihsg)/ihsg.iloc[0])-1)*100:.2f}%")
        else:
            col1.metric("IHSG", "N/A")
        if len(usd) > 0 and usd.iloc[0] != 0:
            col2.metric("USD/IDR", f"{safe_last(usd):.2f}", f"{((safe_last(usd)/usd.iloc[0])-1)*100:.2f}%")
        else:
            col2.metric("USD/IDR", "N/A")
        if len(nasdaq) > 0 and nasdaq.iloc[0] != 0:
            col3.metric("Nasdaq", f"{safe_last(nasdaq):.2f}", f"{((safe_last(nasdaq)/nasdaq.iloc[0])-1)*100:.2f}%")
        else:
            col3.metric("Nasdaq", "N/A")
    except Exception:
        st.info("Tidak dapat mengambil data makro saat ini.")

    st.divider()
    st.subheader("📌 Keterbatasan & Rekomendasi Makro Lanjutan")
    st.info(
        "💡 **Data Net Foreign Buy/Sell & BI Rate belum terintegrasi.** "
        "Filter makro saat ini hanya memakai IHSG, USD/IDR, dan Nasdaq. "
        "Untuk akurasi lebih tinggi pada saham lapis kedua/ketiga, pertimbangkan menambahkan:\n\n"
        "- **Net Foreign Flow harian** (dari IDX atau penyedia data pasar seperti RTI/Bloomberg) "
        "— sering menjadi market mover utama di BEI.\n"
        "- **BI Rate** (suku bunga acuan) — memengaruhi biaya modal & sektor perbankan/properti.\n"
        "- **Yield SUN 10Y** — indikator risk appetite investor asing.\n"
        "- **Commodity prices** (coal, CPO, nikel) — penting untuk sektor Mining/Energy."
    )

# ========== TAB 9: SECTOR FLOW ==========
with tab9:
    st.header("🔄 Sector Rotation")
    st.markdown("Sektor dengan performa terbaik 5 hari terakhir.")
    best, sector_data = get_sector_rotation()
    st.metric("Leading Sector", best)
    if sector_data:
        df_sector = pd.DataFrame(list(sector_data.items()), columns=["Sektor", "Return 5 Hari"])
        df_sector = df_sector.sort_values("Return 5 Hari", ascending=False)
        st.bar_chart(df_sector.set_index("Sektor"))
    else:
        st.info("Tidak dapat mengambil data sektor.")

# ========== FOOTER ==========
st.markdown("---")
st.caption("⚠️ **DISCLAIMER:** Dashboard ini hanya untuk edukasi dan analisis otomatis. Bukan rekomendasi beli/jual. Keputusan investasi sepenuhnya risiko Anda.")

gc.collect()
# ========== COPY SAMPAI SINI ==========
