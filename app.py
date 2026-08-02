"""
Ez Heatmap - Simplified Options Heatmap App
============================================
يحتوي على:
1. Premium Heatmap  (Volume × Mid Price)
2. Exposure Heatmap (GEX / DEX / Vanna / Charm / Speed / Vomma / Color) based on Open Interest
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from math import log, sqrt, exp
from scipy.stats import norm
import pytz

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Ez Heatmap",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Black-Scholes Helpers
# ─────────────────────────────────────────────
def black_scholes_greeks(S, K, T, r, sigma, option_type="call", q=0.0):
    """
    Black-Scholes Greeks (أكثر دقة)
    q = dividend yield (مهم للمؤشرات مثل SPX / QQQ)
    
    Vanna الأدق:
      Vanna = e^{-qT} * N'(d1) * (d2 / sigma)   أو الصيغة المكافئة
      الشائع في الـ Exposure:  -N'(d1)*d2/sigma   (بدون 1/S)
      النسخة الكاملة:         -N'(d1)*d2/(sigma*S)
    نحن نستخدم النسخة المتوافقة مع معظم أدوات الـ Exposure (بدون 1/S)
    مع تصحيح dividend yield.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return {k: 0.0 for k in ["delta", "gamma", "vanna", "charm", "speed", "vomma", "color"]}

    sqrt_T = sqrt(T)
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    pdf_d1 = norm.pdf(d1)
    disc_q = exp(-q * T)
    disc_r = exp(-r * T)

    # Delta
    if option_type == "call":
        delta = disc_q * norm.cdf(d1)
    else:
        delta = -disc_q * norm.cdf(-d1)

    # Gamma (same for call & put)
    gamma = disc_q * pdf_d1 / (S * sigma * sqrt_T)

    # ── Vanna الأدق ──
    # ∂Δ/∂σ  (للـ Call والـ Put تقريباً نفسها بالقيمة المطلقة مع اختلاف الإشارة أحياناً)
    # الصيغة المستخدمة في معظم أدوات الـ Dealer Exposure:
    vanna = -disc_q * pdf_d1 * d2 / sigma
    # ملاحظة: بعض المراجع تقسم على S → vanna/S
    # نحن نبقيها بدون /S لتتوافق مع حسابات GEX/VEX الشائعة

    # Charm (∂Δ/∂T) — مرور الزمن
    # صيغة أدق مع q
    if option_type == "call":
        charm = -disc_q * pdf_d1 * (
            (r - q) / (sigma * sqrt_T) - d2 / (2 * T)
        ) - q * disc_q * norm.cdf(d1) + r * disc_r * norm.cdf(d2) * 0  # تبسيط
        # صيغة عملية شائعة:
        charm = -disc_q * (
            pdf_d1 * (2 * (r - q) * T - d2 * sigma * sqrt_T) / (2 * T * sigma * sqrt_T)
            + q * norm.cdf(d1)
        )
    else:
        charm = -disc_q * (
            pdf_d1 * (2 * (r - q) * T - d2 * sigma * sqrt_T) / (2 * T * sigma * sqrt_T)
            - q * norm.cdf(-d1)
        )

    # Speed = ∂Gamma/∂S
    speed = -gamma / S * (d1 / (sigma * sqrt_T) + 1)

    # Vega ثم Vomma (Volga)
    vega = S * disc_q * pdf_d1 * sqrt_T
    vomma = vega * d1 * d2 / sigma

    # Color = ∂Gamma/∂T
    color = -gamma * (
        (2 * (r - q) * T - d2 * sigma * sqrt_T + sigma * sqrt_T) / (2 * T)
    )  # تقريبي

    return {
        "delta": delta,
        "gamma": gamma,
        "vanna": vanna,
        "charm": charm,
        "speed": speed,
        "vomma": vomma,
        "color": color,
    }


def years_to_expiry(expiry_str):
    """Convert expiry date string to years (T)"""
    try:
        exp = datetime.strptime(expiry_str, "%Y-%m-%d").date()
        now = datetime.now(pytz.timezone("US/Eastern")).date()
        days = max((exp - now).days, 0)
        return days / 365.0
    except Exception:
        return 0.0


# ─────────────────────────────────────────────
# Data Fetching
# ─────────────────────────────────────────────
@st.cache_data(ttl=60, show_spinner=False)
def get_spot(ticker: str):
    t = yf.Ticker(ticker)
    hist = t.history(period="1d")
    if hist.empty:
        return None
    return float(hist["Close"].iloc[-1])


@st.cache_data(ttl=60, show_spinner=False)
def get_option_chain(ticker: str, expiry: str):
    t = yf.Ticker(ticker)
    try:
        chain = t.option_chain(expiry)
        calls = chain.calls.copy()
        puts = chain.puts.copy()
        return calls, puts
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


def compute_greeks_df(df, S, expiry, option_type, r=0.05, q=0.0):
    """Add greeks columns to option dataframe (with dividend yield q)"""
    if df.empty:
        return df

    T = years_to_expiry(expiry)
    results = []

    for _, row in df.iterrows():
        K = row["strike"]
        sigma = row.get("impliedVolatility", 0.2)
        if pd.isna(sigma) or sigma <= 0:
            sigma = 0.2

        g = black_scholes_greeks(S, K, T, r, sigma, option_type, q=q)
        results.append(g)

    greeks_df = pd.DataFrame(results)
    for col in greeks_df.columns:
        df[col] = greeks_df[col].values
    return df


def add_premium(df):
    """Premium = volume × mid price × 100"""
    if df.empty:
        return df
    mid = (df["bid"].fillna(0) + df["ask"].fillna(0)) / 2
    # fallback to lastPrice if mid is zero
    mid = mid.where(mid > 0, df.get("lastPrice", 0).fillna(0))
    df["premium"] = df["volume"].fillna(0) * mid * 100
    return df


def add_exposure(df, metric_col="openInterest"):
    """
    GEX  = gamma  × OI × 100 × S² × 0.01
    DEX  = delta  × OI × 100 × S
    VEX  = vanna  × OI × 100 × S × 0.01
    Charm= charm  × OI × 100
    Speed= speed  × OI × 100 × S² × 0.01
    Vomma= vomma  × OI × 100 × 0.01
    Color= color  × OI × 100 × S² × 0.01 / 365
    """
    if df.empty:
        return df

    S = st.session_state.get("current_spot", 100)
    oi = df[metric_col].fillna(0)

    df["GEX"]   = df["gamma"]  * oi * 100 * S * S * 0.01
    df["DEX"]   = df["delta"]  * oi * 100 * S
    df["VEX"]   = df["vanna"]  * oi * 100 * S * 0.01
    df["Charm"] = df["charm"]  * oi * 100
    df["Speed"] = df["speed"]  * oi * 100 * S * S * 0.01
    df["Vomma"] = df["vomma"]  * oi * 100 * 0.01
    df["Color"] = df["color"]  * oi * 100 * S * S * 0.01 / 365.0
    return df


# ─────────────────────────────────────────────
# Heatmap Builders
# ─────────────────────────────────────────────
def build_matrix(dfs, value_col, strikes, expiries):
    """Build 2D matrix (strikes × expiries) from list of dataframes"""
    matrix = np.zeros((len(strikes), len(expiries)))
    strike_idx = {s: i for i, s in enumerate(strikes)}
    expiry_idx = {e: i for i, e in enumerate(expiries)}

    for exp, df in zip(expiries, dfs):
        if df.empty or value_col not in df.columns:
            continue
        for _, row in df.iterrows():
            s = row["strike"]
            if s in strike_idx:
                matrix[strike_idx[s], expiry_idx[exp]] += row[value_col]
    return matrix


def make_heatmap(z, x_labels, y_labels, title, colorscale, zmid=None, text=None,
                 highlight_max=True, highlight_color="#FFD700", spot=None):
    # استخدم فهارس رقمية للمحاور لتجنب مشاكل التواريخ مع الأشكال
    x_idx = list(range(len(x_labels)))
    y_idx = list(range(len(y_labels)))

    # تنسيق التسميات
    x_display = []
    for lab in x_labels:
        s = str(lab)
        # اختصار التاريخ: 2026-08-15 → 08/15
        if len(s) >= 10 and s[4] == "-":
            x_display.append(s[5:7] + "/" + s[8:10])
        else:
            x_display.append(s)

    y_display = [f"{v:.0f}" if isinstance(v, (int, float)) else str(v) for v in y_labels]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x_idx,
        y=y_idx,
        colorscale=colorscale,
        zmid=zmid,
        hoverongaps=False,
        text=text,
        texttemplate="%{text}" if text is not None else None,
        textfont=dict(size=10, color="white"),
        showscale=True,
        colorbar=dict(
            title=dict(text="Value", font=dict(size=12, color="#ccc")),
            tickformat=".2s",
            tickfont=dict(color="#ccc"),
            thickness=14,
            len=0.75,
        ),
        xgap=2,
        ygap=2,
        hovertemplate=(
            "Expiry: %{customdata[0]}<br>"
            "Strike: %{customdata[1]}<br>"
            "Value: %{z:.3s}<extra></extra>"
        ),
        customdata=np.array([
            [[x_labels[c], y_labels[r]] for c in range(len(x_labels))]
            for r in range(len(y_labels))
        ], dtype=object),
    ))

    # تمييز أعلى قيمة
    if highlight_max and z is not None and z.size > 0:
        abs_z = np.abs(np.nan_to_num(z))
        if np.nanmax(abs_z) > 0:
            # أعلى قيمة كلية
            row_idx, col_idx = np.unravel_index(np.nanargmax(abs_z), abs_z.shape)
            fig.add_shape(
                type="rect",
                x0=col_idx - 0.48, x1=col_idx + 0.48,
                y0=row_idx - 0.48, y1=row_idx + 0.48,
                line=dict(color=highlight_color, width=3),
                fillcolor="rgba(255,215,0,0.08)",
            )
            # نجمة صغيرة فوق الخلية
            fig.add_annotation(
                x=col_idx, y=row_idx,
                text="★",
                showarrow=False,
                font=dict(size=14, color=highlight_color),
                yshift=0,
            )

            # أعلى قيمة في كل عمود (منقطة)
            for col in range(abs_z.shape[1]):
                col_data = abs_z[:, col]
                if np.nanmax(col_data) > 0:
                    r = int(np.nanargmax(col_data))
                    if not (r == row_idx and col == col_idx):
                        fig.add_shape(
                            type="rect",
                            x0=col - 0.48, x1=col + 0.48,
                            y0=r - 0.48, y1=r + 0.48,
                            line=dict(color=highlight_color, width=1.5, dash="dot"),
                            fillcolor="rgba(0,0,0,0)",
                        )

    # خط السعر الحالي
    if spot is not None and len(y_labels) > 0:
        # أقرب إضراب
        try:
            spot_y = float(np.interp(spot, y_labels, y_idx))
            fig.add_hline(
                y=spot_y,
                line_dash="dash",
                line_color="#FFEB3B",
                line_width=1.5,
                annotation_text=f"Spot ${spot:.1f}",
                annotation_position="top left",
                annotation_font=dict(size=11, color="#FFEB3B"),
            )
        except Exception:
            pass

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            x=0.01,
            font=dict(size=17, color="#eee"),
        ),
        xaxis=dict(
            title=dict(text="Expiration", font=dict(size=12, color="#aaa")),
            tickmode="array",
            tickvals=x_idx,
            ticktext=x_display,
            tickfont=dict(size=11, color="#ccc"),
            side="bottom",
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="Strike", font=dict(size=12, color="#aaa")),
            tickmode="array",
            tickvals=y_idx,
            ticktext=y_display,
            tickfont=dict(size=10, color="#ccc"),
            showgrid=False,
            zeroline=False,
            autorange="reversed" if False else True,
        ),
        height=max(500, min(900, len(y_labels) * 16 + 120)),
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        margin=dict(l=70, r=30, t=55, b=55),
        font=dict(family="Segoe UI, Tahoma, sans-serif"),
    )
    return fig


def format_val(v):
    if abs(v) >= 1e6:
        return f"{v/1e6:.1f}M"
    if abs(v) >= 1e3:
        return f"{v/1e3:.1f}K"
    return f"{v:.0f}"


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🔥 Ez Heatmap")
    st.caption("Premium + Greeks Exposure")

    ticker = st.text_input("Ticker", value="SPY").upper().strip()
    mode = st.radio(
        "نوع العرض",
        [
            "Premium Heatmap",
            "Exposure Heatmap (Greeks)",
            "Volland-Style Vanna (Notional)",
            "تحليل شامل (كل اليونانيات)",
        ],
        index=3
    )

    if mode == "Exposure Heatmap (Greeks)":
        exposure_type = st.selectbox(
            "نوع التعرض",
            ["GEX", "DEX", "VEX", "Charm", "Speed", "Vomma", "Color"],
            index=0
        )
        metric = st.selectbox(
            "Metric",
            ["openInterest", "volume"],
            format_func=lambda x: "Open Interest" if x == "openInterest" else "Volume"
        )
        iv_move = 1.0
    elif mode in ("Volland-Style Vanna (Notional)", "تحليل شامل (كل اليونانيات)"):
        exposure_type = "VEX"
        metric = st.selectbox(
            "Metric",
            ["openInterest", "volume"],
            format_func=lambda x: "Open Interest" if x == "openInterest" else "Volume"
        )
        iv_move = st.slider("تغيّر IV المتوقع (نقاط)", 0.5, 10.0, 1.0, 0.5,
                            help="كم نقطة IV سنوية نفترض أنها ستتغير (مثل Volland: 1 نقطة)")
        price_move_pct = st.slider("تغيّر السعر المتوقع (%)", 0.25, 5.0, 1.0, 0.25,
                                   help="لحساب تأثير الـ GEX على التحوط")
    else:
        exposure_type = None
        metric = "volume"
        iv_move = 1.0
        price_move_pct = 1.0

    strike_pct = st.slider("نطاق الإضرابات (±%)", 1.0, 30.0, 8.0, 0.5)
    show_calls = st.checkbox("Calls", value=True)
    show_puts  = st.checkbox("Puts", value=True)
    show_net   = st.checkbox("Net", value=True)
    highlight_max = st.checkbox("تمييز أعلى قيمة ⭐", value=True)

    st.markdown("---")
    st.caption("إعدادات الحساب الأدق")
    r_rate = st.number_input("معدل الفائدة r (%)", 0.0, 10.0, 5.0, 0.25) / 100.0
    # قيم افتراضية معقولة لـ dividend yield
    default_q = 1.3 if ticker in ("SPY", "SPX", "^GSPC", "QQQ", "IWM") else 0.0
    q_yield = st.number_input("توزيعات الأرباح q (%)", 0.0, 10.0, float(default_q), 0.1) / 100.0

    st.markdown("---")
    st.caption("البيانات من Yahoo Finance (yfinance)")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if mode == "Premium Heatmap":
    st.header(f"Premium Heatmap — {ticker}")
elif mode == "Volland-Style Vanna (Notional)":
    st.header(f"Volland-Style Vanna (Notional) — {ticker}")
elif mode == "تحليل شامل (كل اليونانيات)":
    st.header(f"تحليل شامل لليونانيات — {ticker}")
else:
    st.header(f"{exposure_type} Heatmap — {ticker}")

if not ticker:
    st.warning("أدخل رمزاً أولاً")
    st.stop()

with st.spinner("جاري جلب السعر..."):
    S = get_spot(ticker)

if S is None:
    st.error(f"تعذر جلب سعر {ticker}")
    st.stop()

st.session_state["current_spot"] = S
st.metric("السعر الحالي", f"${S:.2f}")

# Expiries
t = yf.Ticker(ticker)
try:
    available_expiries = t.options
except Exception:
    available_expiries = []

if not available_expiries:
    st.warning("لا توجد بيانات خيارات لهذا الرمز")
    st.stop()

# Default: first 6 expiries
default_exp = available_expiries[:6]
selected_expiries = st.multiselect(
    "تواريخ الانتهاء",
    options=available_expiries,
    default=default_exp
)

if not selected_expiries:
    st.info("اختر تاريخ انتهاء واحد على الأقل")
    st.stop()

# Fetch & process
calls_list, puts_list = [], []
all_strikes = set()

progress = st.progress(0)
for i, expiry_date in enumerate(selected_expiries):
    calls, puts = get_option_chain(ticker, expiry_date)
    if not calls.empty:
        calls = compute_greeks_df(calls, S, expiry_date, "call", r=r_rate, q=q_yield)
        calls = add_premium(calls)
        calls = add_exposure(calls, metric)
        calls_list.append(calls)
        all_strikes.update(calls["strike"].tolist())
    else:
        calls_list.append(pd.DataFrame())

    if not puts.empty:
        puts = compute_greeks_df(puts, S, expiry_date, "put", r=r_rate, q=q_yield)
        puts = add_premium(puts)
        puts = add_exposure(puts, metric)
        puts_list.append(puts)
        all_strikes.update(puts["strike"].tolist())
    else:
        puts_list.append(pd.DataFrame())

    progress.progress((i + 1) / len(selected_expiries))
progress.empty()

# Filter strikes
range_abs = S * (strike_pct / 100)
min_k, max_k = S - range_abs, S + range_abs
strikes = sorted([s for s in all_strikes if min_k <= s <= max_k])

if not strikes:
    st.warning("لا توجد إضرابات ضمن النطاق المحدد")
    st.stop()

# Choose value column
if mode == "Premium Heatmap":
    value_col = "premium"
elif mode in ("Volland-Style Vanna (Notional)", "تحليل شامل (كل اليونانيات)"):
    value_col = "VEX"
else:
    value_col = exposure_type

# Build matrices
call_mat = build_matrix(calls_list, value_col, strikes, selected_expiries)
put_mat  = build_matrix(puts_list,  value_col, strikes, selected_expiries)

# Net logic
if value_col == "GEX":
    net_mat = call_mat - put_mat          # classic net GEX
else:
    net_mat = call_mat + put_mat          # additive for others / premium

# Display heatmaps (إلا في وضع التحليل الشامل)
if mode != "تحليل شامل (كل اليونانيات)":
  cols = st.columns(3 if (show_calls and show_puts and show_net) else 2)
  idx = 0
else:
  cols = []
  idx = 0
  show_calls = show_puts = show_net = False
# ألوان محسّنة
call_colorscale = [
    [0.0, "#0d1b2a"],
    [0.15, "#1b4332"],
    [0.4, "#2d6a4f"],
    [0.7, "#40916c"],
    [1.0, "#52b788"],
]
put_colorscale = [
    [0.0, "#1a0000"],
    [0.15, "#4a0000"],
    [0.4, "#9b2226"],
    [0.7, "#ae2012"],
    [1.0, "#e63946"],
]
net_colorscale = [
    [0.0, "#e63946"],
    [0.35, "#6a040f"],
    [0.5, "#1a1a2e"],
    [0.65, "#1b4332"],
    [1.0, "#52b788"],
]

if show_calls:
    with cols[idx % len(cols)]:
        text = [[format_val(v) for v in row] for row in call_mat]
        fig = make_heatmap(
            call_mat, selected_expiries, strikes,
            f"Call {value_col}", call_colorscale, text=text,
            highlight_max=highlight_max, spot=S
        )
        st.plotly_chart(fig, use_container_width=True)
    idx += 1

if show_puts:
    with cols[idx % len(cols)]:
        text = [[format_val(v) for v in row] for row in put_mat]
        fig = make_heatmap(
            put_mat, selected_expiries, strikes,
            f"Put {value_col}", put_colorscale, text=text,
            highlight_max=highlight_max, spot=S
        )
        st.plotly_chart(fig, use_container_width=True)
    idx += 1

if show_net:
    with cols[idx % len(cols)]:
        text = [[format_val(v) for v in row] for row in net_mat]
        fig = make_heatmap(
            net_mat, selected_expiries, strikes,
            f"Net {value_col}", net_colorscale, zmid=0, text=text,
            highlight_max=highlight_max, spot=S
        )
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# Volland-Style Notional Vanna Section
# ─────────────────────────────────────────────
if mode == "Volland-Style Vanna (Notional)":
    st.markdown("---")
    st.subheader("Volland-Style Vanna — Notional Hedging Requirement")

    with st.expander("📖 ماذا يفعل هذا القسم؟ (شرح)", expanded=True):
        st.markdown("""
**الهدف:** محاكاة أسلوب **Volland** في عرض تأثير الـ Vanna على تحوط الـ Dealers بالدولار.

### الخطوات التي نقوم بها:
1. نحسب **Vanna** لكل عقد (∂Delta / ∂σ) باستخدام Black-Scholes.
2. نضربها في **Open Interest** (أو Volume) × 100 × سعر الأصل → نحصل على **Notional**.
3. نضرب النتيجة في **تغيّر IV المتوقع** (الافتراضي = 1 نقطة سنوية) كما يفعل Volland.
4. نرسم منحنى **تراكمي (Cumulative)** حسب الـ Strike:
   - الأخضر = تأثير الـ Puts
   - الأحمر = تأثير الـ Calls
   - الخط الأبيض = السعر الحالي

### ماذا يعني الرسم؟
- إذا كان المنحنى **فوق الصفر** عند Strike معين → الـ Dealers يحتاجون **شراء** الأصل عند انخفاض الـ IV (أو العكس حسب الإشارة).
- القمم والانخفاضات الحادة = مناطق تأثير قوي (مغناطيس أو طارد حسب اتجاه الـ IV).
- هذا **تقريبي** لأننا نعتمد على OI من Yahoo وليس على تدفق الصفقات الحقيقي مثل Volland.
        """)

    # --- بناء بيانات الـ Notional لكل Strike ---
    # نجمع كل الـ calls والـ puts عبر التواريخ
    all_calls_df = pd.concat([c for c in calls_list if not c.empty], ignore_index=True) if any(not c.empty for c in calls_list) else pd.DataFrame()
    all_puts_df  = pd.concat([p for p in puts_list if not p.empty], ignore_index=True) if any(not p.empty for p in puts_list) else pd.DataFrame()

    def strike_notional(df, side="call"):
        if df.empty or "VEX" not in df.columns:
            return pd.Series(dtype=float)
        # VEX لدينا = vanna × OI × 100 × S × 0.01
        # نعيد ضبطه ليكون أقرب لـ Volland: vanna × OI × 100 × S × iv_move
        # (Volland يستخدم تغيّر 1 نقطة IV)
        grp = df.groupby("strike")["VEX"].sum()
        # VEX الحالي يحتوي بالفعل على ×0.01، فنعدل حسب iv_move
        return grp * (iv_move / 0.01)   # تحويل من 0.01 إلى iv_move نقاط

    call_notional = strike_notional(all_calls_df, "call")
    put_notional  = strike_notional(all_puts_df, "put")

    # محاذاة على نفس الـ strikes
    all_k = sorted(set(call_notional.index.tolist() + put_notional.index.tolist()))
    all_k = [k for k in all_k if min_k <= k <= max_k]

    call_vals = [float(call_notional.get(k, 0)) for k in all_k]
    put_vals  = [float(put_notional.get(k, 0)) for k in all_k]
    net_vals  = [c + p for c, p in zip(call_vals, put_vals)]

    # Cumulative (من اليسار لليمين)
    cum_call = np.cumsum(call_vals)
    cum_put  = np.cumsum(put_vals)
    cum_net  = np.cumsum(net_vals)

    # ── نقاط التحول (مثل Volland) ──
    turning_points = []  # list of (strike, value, label, color)

    # 1) تقاطعات الصفر (Zero Crossings)
    for i in range(1, len(cum_net)):
        if cum_net[i-1] * cum_net[i] < 0:  # تغيّر الإشارة
            # تقريب موقع التقاطع
            w = abs(cum_net[i-1]) / (abs(cum_net[i-1]) + abs(cum_net[i]) + 1e-12)
            cross_k = all_k[i-1] + w * (all_k[i] - all_k[i-1])
            turning_points.append((cross_k, 0.0, f"Zero @ {cross_k:.0f}", "#FFEB3B"))

    # 2) قيعان وقمم محلية على Net Cumulative
    for i in range(2, len(cum_net) - 2):
        # قاع محلي
        if cum_net[i] < cum_net[i-1] and cum_net[i] < cum_net[i+1] and cum_net[i] < cum_net[i-2] and cum_net[i] < cum_net[i+2]:
            turning_points.append((all_k[i], cum_net[i], f"Low @ {all_k[i]:.0f}", "#00BCD4"))
        # قمة محلية
        if cum_net[i] > cum_net[i-1] and cum_net[i] > cum_net[i+1] and cum_net[i] > cum_net[i-2] and cum_net[i] > cum_net[i+2]:
            turning_points.append((all_k[i], cum_net[i], f"High @ {all_k[i]:.0f}", "#E040FB"))

    # 3) أقرب نقطة تحول للسعر الحالي
    nearest_tp = None
    if turning_points:
        nearest_tp = min(turning_points, key=lambda t: abs(t[0] - S))

    # رسم تراكمي شبيه بـ Volland
    fig_v = go.Figure()

    fig_v.add_trace(go.Scatter(
        x=all_k, y=cum_put,
        mode="lines",
        name="Puts (Cumulative)",
        line=dict(color="#00c853", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(0,200,83,0.15)",
    ))
    fig_v.add_trace(go.Scatter(
        x=all_k, y=cum_call,
        mode="lines",
        name="Calls (Cumulative)",
        line=dict(color="#ff1744", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(255,23,68,0.12)",
    ))
    fig_v.add_trace(go.Scatter(
        x=all_k, y=cum_net,
        mode="lines",
        name="Net Cumulative",
        line=dict(color="#ffffff", width=2.5),
    ))

    # نقاط التحول
    if turning_points:
        tp_x = [t[0] for t in turning_points]
        tp_y = [t[1] for t in turning_points]
        tp_text = [t[2] for t in turning_points]
        tp_colors = [t[3] for t in turning_points]

        fig_v.add_trace(go.Scatter(
            x=tp_x, y=tp_y,
            mode="markers+text",
            name="Turning Points",
            marker=dict(size=11, color=tp_colors, symbol="diamond",
                        line=dict(width=1.5, color="white")),
            text=tp_text,
            textposition="top center",
            textfont=dict(size=10, color="#eee"),
        ))

        # خطوط عمودية عند نقاط التحول
        for k, v, lab, col in turning_points:
            fig_v.add_vline(
                x=k, line_dash="dot", line_color=col, line_width=1,
                opacity=0.7,
            )

    # خط السعر الحالي
    fig_v.add_vline(
        x=S, line_dash="dash", line_color="#FFEB3B", line_width=2,
        annotation_text=f"Spot ${S:.1f}", annotation_position="top"
    )

    fig_v.update_layout(
        title=dict(
            text=f"<b>Vanna Notional Hedging Requirement</b> — {ticker} (IV move = {iv_move} pt)",
            x=0.01, font=dict(size=16, color="#eee")
        ),
        xaxis_title="Strike",
        yaxis_title="Notional Hedging Requirement ($)",
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        height=560,
        legend=dict(orientation="h", y=1.10),
        margin=dict(l=60, r=30, t=80, b=50),
        hovermode="x unified",
    )
    fig_v.update_yaxes(tickformat=".2s")

    st.plotly_chart(fig_v, use_container_width=True)

    # ملخص أرقام + نقاط التحول
    total_call_n = sum(call_vals)
    total_put_n  = sum(put_vals)
    total_net_n  = total_call_n + total_put_n

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Call Vanna Notional", format_val(total_call_n))
    m2.metric("Put Vanna Notional", format_val(total_put_n))
    m3.metric("Net Vanna Notional", format_val(total_net_n))
    if nearest_tp:
        m4.metric("أقرب نقطة تحول", f"{nearest_tp[0]:.0f}",
                  delta=f"{nearest_tp[0]-S:+.1f} من السعر")
    else:
        m4.metric("أقرب نقطة تحول", "—")

    # جدول نقاط التحول
    if turning_points:
        st.markdown("### نقاط التحول (Turning Points)")
        tp_rows = []
        for k, v, lab, col in sorted(turning_points, key=lambda t: t[0]):
            kind = "تقاطع صفر" if "Zero" in lab else ("قمة" if "High" in lab else "قاع")
            dist = k - S
            tp_rows.append({
                "Strike": f"{k:.0f}",
                "النوع": kind,
                "القيمة": format_val(v),
                "البعد عن السعر": f"{dist:+.1f}",
            })
        st.dataframe(pd.DataFrame(tp_rows), use_container_width=True, hide_index=True)

    st.info("""
**تفسير نقاط التحول (مثل Volland):**  
- **تقاطع صفر (Zero)**: المكان الذي ينقلب فيه تأثير الـ Vanna من إيجابي إلى سلبي أو العكس → غالباً مستوى مهم.  
- **قمة / قاع**: أقصى تأثير تحوطي في المنطقة.  
- **أقرب نقطة تحول للسعر**: أقرب مستوى قد يتفاعل معه السعر بسبب تغيّر الـ IV.
    """)

elif mode == "تحليل شامل (كل اليونانيات)":
    st.markdown("---")
    st.subheader("تحليل شامل — ربط جميع اليونانيات")

    with st.expander("📖 ماذا يفعل هذا القسم؟", expanded=True):
        st.markdown("""
يجمع **GEX + VEX (Vanna) + Charm + DEX** في نظرة واحدة، ويقدّر **إجمالي التحوط** الذي يحتاجه الـ Dealers،
ثم يعطي تحليلاً سريعاً للانحياز (صعودي / هبوطي / محايد).

**معادلة Volland التقريبية:**
```
إجمالي التحوط ≈ (GEX × تغيّر السعر) + (Vanna × تغيّر IV) + (Charm × الزمن)
```
        """)

    all_calls_df = pd.concat([c for c in calls_list if not c.empty], ignore_index=True) if any(not c.empty for c in calls_list) else pd.DataFrame()
    all_puts_df  = pd.concat([p for p in puts_list if not p.empty], ignore_index=True) if any(not p.empty for p in puts_list) else pd.DataFrame()

    def total_greek(df, col):
        if df.empty or col not in df.columns:
            return 0.0
        return float(df[col].fillna(0).sum())

    # إجماليات خام
    gex_c = total_greek(all_calls_df, "GEX")
    gex_p = total_greek(all_puts_df, "GEX")
    vex_c = total_greek(all_calls_df, "VEX")
    vex_p = total_greek(all_puts_df, "VEX")
    chm_c = total_greek(all_calls_df, "Charm")
    chm_p = total_greek(all_puts_df, "Charm")
    dex_c = total_greek(all_calls_df, "DEX")
    dex_p = total_greek(all_puts_df, "DEX")

    # Net (GEX: calls - puts ، الباقي جمع)
    net_gex = gex_c - gex_p
    net_vex = vex_c + vex_p
    net_charm = chm_c + chm_p
    net_dex = dex_c + dex_p

    # تأثير مفترض (مثل Volland)
    # GEX: تأثير حركة سعر بنسبة price_move_pct
    gex_impact = net_gex * (price_move_pct / 100.0)   # تقريبي
    # Vanna: تأثير iv_move نقاط
    vex_impact = net_vex * (iv_move / 0.01) if abs(net_vex) > 0 else 0.0
    # Charm: تأثير مرور يوم واحد تقريباً
    charm_impact = net_charm * 1.0

    total_hedge = gex_impact + vex_impact + charm_impact

    # ── بطاقات الملخص ──
    st.markdown("### إجمالي التعرضات")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net GEX", format_val(net_gex))
    c2.metric("Net Vanna (VEX)", format_val(net_vex))
    c3.metric("Net Charm", format_val(net_charm))
    c4.metric("Net DEX", format_val(net_dex))

    st.markdown("### تأثير التحوط المتوقع (بالدولار)")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric(f"GEX impact ({price_move_pct}%)", format_val(gex_impact))
    h2.metric(f"Vanna impact ({iv_move} pt)", format_val(vex_impact))
    h3.metric("Charm impact (1 day)", format_val(charm_impact))
    h4.metric("إجمالي التحوط ≈", format_val(total_hedge))

    # ── رسم مقارنة ──
    fig_cmp = go.Figure()
    labels = ["GEX Impact", "Vanna Impact", "Charm Impact"]
    values = [gex_impact, vex_impact, charm_impact]
    colors = ["#42a5f5", "#ab47bc", "#26a69a"]
    fig_cmp.add_trace(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[format_val(v) for v in values],
        textposition="auto",
    ))
    fig_cmp.add_hline(y=0, line_color="#888", line_width=1)
    fig_cmp.update_layout(
        title="مقارنة تأثير كل يوناني على التحوط",
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        height=360,
        yaxis_title="Notional ($)",
        yaxis_tickformat=".2s",
        margin=dict(l=50, r=20, t=50, b=40),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    # ── رسم تراكمي مصغّر لكل يوناني حسب Strike ──
    st.markdown("### التوزيع حسب الـ Strike")

    def strike_series(df, col):
        if df.empty or col not in df.columns:
            return pd.Series(dtype=float)
        return df.groupby("strike")[col].sum()

    gex_by_k = strike_series(all_calls_df, "GEX").sub(strike_series(all_puts_df, "GEX"), fill_value=0)
    vex_by_k = strike_series(all_calls_df, "VEX").add(strike_series(all_puts_df, "VEX"), fill_value=0)
    chm_by_k = strike_series(all_calls_df, "Charm").add(strike_series(all_puts_df, "Charm"), fill_value=0)

    all_k2 = sorted(set(gex_by_k.index.tolist() + vex_by_k.index.tolist() + chm_by_k.index.tolist()))
    all_k2 = [k for k in all_k2 if min_k <= k <= max_k]

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Bar(x=all_k2, y=[float(gex_by_k.get(k, 0)) for k in all_k2],
                              name="GEX", marker_color="#42a5f5", opacity=0.7))
    fig_dist.add_trace(go.Bar(x=all_k2, y=[float(vex_by_k.get(k, 0)) for k in all_k2],
                              name="Vanna", marker_color="#ab47bc", opacity=0.7))
    fig_dist.add_trace(go.Bar(x=all_k2, y=[float(chm_by_k.get(k, 0)) for k in all_k2],
                              name="Charm", marker_color="#26a69a", opacity=0.7))
    fig_dist.add_vline(x=S, line_dash="dash", line_color="#FFEB3B", line_width=1.5,
                       annotation_text=f"Spot ${S:.1f}")
    fig_dist.update_layout(
        barmode="relative",
        title="GEX / Vanna / Charm حسب Strike",
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        height=400,
        yaxis_tickformat=".2s",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # ── تحليل سريع نصي ──
    st.markdown("### تحليل سريع")

    # انحياز GEX
    if net_gex > 0:
        gex_bias = "إيجابي → يميل لتثبيت السعر (دعم/مقاومة)"
    elif net_gex < 0:
        gex_bias = "سلبي → يميل لتسارع الحركة (كسر المستويات)"
    else:
        gex_bias = "محايد"

    # انحياز Vanna
    if net_vex > 0:
        vex_bias = "إيجابي → انخفاض الـ IV يدعم السعر / ارتفاعه يضغط"
    elif net_vex < 0:
        vex_bias = "سلبي → ارتفاع الـ IV يدعم السعر / انخفاضه يضغط"
    else:
        vex_bias = "محايد"

    # انحياز Charm
    if net_charm > 0:
        charm_bias = "إيجابي → مرور الزمن يميل للضغط على السعر"
    elif net_charm < 0:
        charm_bias = "سلبي → مرور الزمن يميل لدعم السعر"
    else:
        charm_bias = "محايد"

    # الانحياز الإجمالي
    impacts = [("GEX", abs(gex_impact), gex_impact),
               ("Vanna", abs(vex_impact), vex_impact),
               ("Charm", abs(charm_impact), charm_impact)]
    dominant = max(impacts, key=lambda x: x[1])

    if total_hedge > 0:
        overall = "صعودي تقريباً (الـ Dealers يحتاجون شراء صافٍ عند تحقق الافتراضات)"
    elif total_hedge < 0:
        overall = "هبوطي تقريباً (الـ Dealers يحتاجون بيع صافٍ عند تحقق الافتراضات)"
    else:
        overall = "محايد"

    st.success(f"""
**الخلاصة:**

- **GEX:** {gex_bias}
- **Vanna:** {vex_bias}
- **Charm:** {charm_bias}

- **اليوناني الأقوى حالياً:** **{dominant[0]}** (تأثير ≈ {format_val(dominant[2])})
- **الانحياز الإجمالي المتوقع:** **{overall}**

⚠️ هذا تحليل تقريبي مبني على Open Interest وليس على تدفق الصفقات الحقيقي.
    """)

else:
    # Summary table للأنماط الأخرى
    st.markdown("---")
    st.subheader("ملخص سريع")
    summary = {
        "Call Total": call_mat.sum(),
        "Put Total": put_mat.sum(),
        "Net Total": net_mat.sum()
    }
    c1, c2, c3 = st.columns(3)
    c1.metric("Call Total", format_val(summary["Call Total"]))
    c2.metric("Put Total", format_val(summary["Put Total"]))
    c3.metric("Net Total", format_val(summary["Net Total"]))

st.caption("ملاحظة: الـ Greeks محسوبة بـ Black-Scholes محسّنة. البيانات من yfinance. التحليل الشامل تقريبي.")
