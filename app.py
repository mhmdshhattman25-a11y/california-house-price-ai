from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

# ========================
# إعدادات الصفحة الأساسية
# ========================
st.set_page_config(
    page_title="California House Price AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
SCALER_PATH = BASE_DIR / "house_price_scaler.pkl"
CLASSIFIER_PATH = BASE_DIR / "house_price_classifier.pkl"

CA_AVG_PRICE = 206856.0
CA_MAX_PRICE = 500000.0

# ========================
# تنسيقات وألوان احترافية (CSS)
# ========================
st.markdown("""
<style>
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(125deg, #070b14 0%, #1e1b4b 45%, #0369a1 100%);
        padding: 28px 32px;
        border-radius: 20px;
        color: #ffffff;
        margin-bottom: 22px;
        border: 1px solid rgba(125, 211, 252, 0.28);
        box-shadow: 0 14px 32px rgba(3, 105, 161, 0.24);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(125, 211, 252, 0.35);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        color: #e0f2fe;
        margin-bottom: 10px;
        letter-spacing: 0.4px;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 8px 0 0 0;
        font-size: 1rem;
        color: #cbd5e1;
    }
    .glass-panel {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .price-card {
        background: linear-gradient(145deg, #0f172a 0%, #172554 100%);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 18px;
        padding: 24px 20px;
        text-align: center;
        color: #ffffff;
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.3);
        height: 100%;
    }
    .price-label {
        font-size: 0.92rem;
        color: #94a3b8;
        margin-bottom: 8px;
        font-weight: 600;
    }
    .price-value {
        font-size: 2.45rem;
        font-weight: 800;
        color: #38bdf8;
        margin: 0;
        line-height: 1.15;
    }
    .price-sub {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 8px;
    }
    .tier-card {
        border-radius: 18px;
        padding: 24px 20px;
        text-align: center;
        color: #ffffff;
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.3);
        height: 100%;
    }
    .tier-low {
        background: linear-gradient(135deg, #064e3b 0%, #059669 100%);
        border: 1px solid rgba(110, 231, 183, 0.4);
    }
    .tier-medium {
        background: linear-gradient(135deg, #78350f 0%, #d97706 100%);
        border: 1px solid rgba(252, 211, 77, 0.4);
    }
    .tier-high {
        background: linear-gradient(135deg, #701a75 0%, #e11d48 100%);
        border: 1px solid rgba(253, 164, 175, 0.4);
    }
    .mini-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 15px;
        padding: 16px 14px;
        text-align: center;
        color: #f8fafc;
        margin-top: 8px;
        transition: all 0.2s ease;
    }
    .mini-card:hover {
        transform: translateY(-3px);
        border-color: rgba(56, 189, 248, 0.55);
        box-shadow: 0 8px 18px rgba(0, 0, 0, 0.25);
    }
    .mini-title {
        font-size: 0.83rem;
        color: #94a3b8;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .mini-val {
        font-size: 1.32rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .mini-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 4px;
    }
    .spec-pill {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 10px 14px;
        font-size: 0.88rem;
        color: #e2e8f0;
        text-align: center;
    }
    .insight-box {
        background: linear-gradient(90deg, rgba(14, 165, 233, 0.14) 0%, rgba(30, 58, 138, 0.14) 100%);
        border-right: 4px solid #38bdf8;
        padding: 16px 20px;
        border-radius: 12px;
        margin-top: 14px;
        direction: rtl;
        text-align: right;
        line-height: 1.75;
    }
</style>
""", unsafe_allow_html=True)


# ========================
# هندسة الخصائص وتحميل الملفات
# ========================
def add_features(data: pd.DataFrame) -> pd.DataFrame:
    df_fe = data.copy()
    df_fe["BedroomRatio"] = df_fe["AveBedrms"] / (df_fe["AveRooms"] + 1e-5)
    df_fe["RoomsPerPerson"] = df_fe["AveRooms"] / (df_fe["AveOccup"] + 1e-5)
    df_fe["Households"] = df_fe["Population"] / (df_fe["AveOccup"] + 1e-5)
    df_fe["Dist_SF"] = np.sqrt(
        (df_fe["Latitude"] - 37.7749) ** 2 + (df_fe["Longitude"] - (-122.4194)) ** 2
    )
    df_fe["Dist_LA"] = np.sqrt(
        (df_fe["Latitude"] - 34.0522) ** 2 + (df_fe["Longitude"] - (-118.2437)) ** 2
    )
    df_fe["Dist_SD"] = np.sqrt(
        (df_fe["Latitude"] - 32.7157) ** 2 + (df_fe["Longitude"] - (-117.1611)) ** 2
    )
    df_fe["MinDistCity"] = np.minimum(
        np.minimum(df_fe["Dist_SF"], df_fe["Dist_LA"]), df_fe["Dist_SD"]
    )
    return df_fe


def calc_monthly_mortgage(principal: float, annual_rate_pct: float, years: int) -> float:
    if principal <= 0:
        return 0.0
    n_months = years * 12
    r = (annual_rate_pct / 100.0) / 12.0
    if r > 0:
        return principal * (r * (1 + r) ** n_months) / ((1 + r) ** n_months - 1)
    return principal / n_months


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"ملف الموديل غير موجود: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"ملف السكيلر غير موجود: {SCALER_PATH}")

    reg_model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    clf_model = joblib.load(CLASSIFIER_PATH) if CLASSIFIER_PATH.exists() else None
    return reg_model, scaler, clf_model


try:
    reg_model, scaler, clf_model = load_artifacts()
except Exception as e:
    st.error(f"❌ تعذر تحميل ملفات المشروع: {e}")
    st.stop()


# ========================
# المدن الجاهزة وإدارة الحالة
# ========================
CITIES = {
    "إدخال يدوي (Custom)": None,
    "Los Angeles (لوس أنجلوس)": (34.05, -118.25, 4.5, 30.0, 5.2, 1.1, 1500.0, 3.0),
    "San Francisco (سان فرانسيسكو)": (37.77, -122.42, 7.8, 45.0, 6.0, 1.1, 1200.0, 2.3),
    "San Diego (سان دييغو)": (32.72, -117.16, 5.4, 24.0, 5.8, 1.0, 1300.0, 2.7),
    "Sacramento (ساكرامنتو)": (38.58, -121.49, 3.6, 22.0, 5.3, 1.0, 1100.0, 2.8),
    "Fresno (فريسنو)": (36.74, -119.79, 2.4, 20.0, 4.8, 1.0, 1400.0, 3.2),
    "Beverly Hills Area (منطقة بيفرلي هيلز)": (34.07, -118.40, 11.5, 38.0, 6.8, 1.3, 950.0, 2.4),
}

defaults = {
    "med_inc": 3.5,
    "house_age": 20.0,
    "rooms": 5.0,
    "bedrooms": 1.0,
    "population": 1000.0,
    "occupancy": 3.0,
    "latitude": 34.05,
    "longitude": -118.25,
    "result": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_city_preset():
    preset = CITIES.get(st.session_state.selected_city)
    if preset:
        (
            st.session_state.latitude,
            st.session_state.longitude,
            st.session_state.med_inc,
            st.session_state.house_age,
            st.session_state.rooms,
            st.session_state.bedrooms,
            st.session_state.population,
            st.session_state.occupancy,
        ) = preset


def reset_inputs():
    st.session_state.selected_city = "إدخال يدوي (Custom)"
    for k, v in defaults.items():
        st.session_state[k] = v


# ========================
# الشريط الجانبي (Sidebar)
# ========================
with st.sidebar:
    st.header("⚙️ إعدادات وتجارب سريعة")
    st.selectbox(
        "📍 اختر مدينة جاهزة في كاليفورنيا:",
        list(CITIES.keys()),
        key="selected_city",
        on_change=apply_city_preset
    )
    st.button("🔄 إعادة ضبط القيم الافتراضية", on_click=reset_inputs, use_container_width=True)

    st.divider()
    st.subheader("🏦 إعدادات التمويل والقسط")
    down_payment_pct = st.slider("نسبة المقدم (%)", 5, 50, 20)
    loan_years = st.slider("مدة القرض (سنوات)", 5, 30, 20)
    interest_rate = st.slider("معدل الفائدة السنوي (%)", 1.0, 12.0, 6.5, step=0.25)

    st.divider()
    st.caption("حالة الأنظمة المحمّلة:")
    st.success("✅ موديل التوقع + StandardScaler جاهزان")
    if clf_model is not None:
        st.success("✅ موديل التصنيف متصل")
    else:
        st.info("ℹ️ التصنيف يعمل بالمعيار الإحصائي التلقائي")


# ========================
# الهيدر الرئيسي
# ========================
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">CALIFORNIA REAL ESTATE INTELLIGENCE • ML REGRESSION & CLASSIFICATION</div>
    <h1>🏠 California House Price AI</h1>
    <p>تقييم ذكي لأسعار العقارات في كاليفورنيا، تصنيف الفئة السعرية، محاكاة التمويل، وخريطة ثلاثية الأبعاد</p>
</div>
""", unsafe_allow_html=True)


# ========================
# إدخال بيانات المنزل
# ========================
st.subheader("📝 بيانات المنزل")

with st.container():
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        med_inc = st.number_input(
            "Median Income ($10k)",
            min_value=0.5, max_value=15.0, step=0.1,
            key="med_inc",
            help="مثال: 3.5 يعني متوسط دخل سنوي 35,000 دولار"
        )
        population = st.number_input(
            "Population",
            min_value=1.0, max_value=40000.0, step=50.0,
            key="population",
            help="إجمالي عدد السكان في المنطقة السكنية"
        )

    with col2:
        house_age = st.number_input(
            "House Age (years)",
            min_value=1.0, max_value=52.0, step=1.0,
            key="house_age",
            help="متوسط عمر المنازل بالسنوات"
        )
        occupancy = st.number_input(
            "Average Occupancy",
            min_value=0.5, max_value=15.0, step=0.1,
            key="occupancy",
            help="متوسط عدد الأفراد المقيمين في المنزل الواحد"
        )

    with col3:
        rooms = st.number_input(
            "Average Rooms",
            min_value=1.0, max_value=20.0, step=0.5,
            key="rooms",
            help="متوسط عدد الغرف لكل منزل"
        )
        latitude = st.number_input(
            "Latitude",
            min_value=32.5, max_value=42.0, step=0.05,
            key="latitude",
            help="خط العرض داخل كاليفورنيا (32.5 إلى 42.0)"
        )

    with col4:
        bedrooms = st.number_input(
            "Average Bedrooms",
            min_value=0.5, max_value=10.0, step=0.5,
            key="bedrooms",
            help="متوسط عدد غرف النوم لكل منزل"
        )
        longitude = st.number_input(
            "Longitude",
            min_value=-124.5, max_value=-114.0, step=0.05,
            key="longitude",
            help="خط الطول داخل كاليفورنيا (-124.5 إلى -114.0)"
        )

if bedrooms > rooms:
    st.warning("⚠️ ملاحظة: متوسط غرف النوم أكبر من متوسط إجمالي الغرف؛ راجع القيمتين للحصول على توقع أدق.")

if st.button("🔮 توقع السعر وتصنيف المنزل", type="primary", use_container_width=True):
    input_data = pd.DataFrame([[
        med_inc, house_age, rooms, bedrooms,
        population, occupancy, latitude, longitude
    ]], columns=[
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ])

    input_fe = add_features(input_data)
    input_scaled = scaler.transform(input_fe)

    pred_val = float(reg_model.predict(input_scaled)[0])
    price = max(0.0, pred_val) * 100000.0

    probs_dict = None
    if clf_model is not None:
        tier = str(clf_model.predict(input_scaled)[0])
        if hasattr(clf_model, "predict_proba"):
            probs = clf_model.predict_proba(input_scaled)[0]
            probs_dict = {str(c): float(p) for c, p in zip(clf_model.classes_, probs)}
    else:
        if pred_val < 1.39:
            tier = "Low"
        elif pred_val < 2.28:
            tier = "Medium"
        else:
            tier = "High"

    st.session_state.result = {
        "price": price,
        "tier": tier,
        "probs": probs_dict,
        "rooms": rooms,
        "bedrooms": bedrooms,
        "med_inc": med_inc,
        "house_age": house_age,
        "occupancy": occupancy,
        "lat": latitude,
        "lon": longitude,
    }


# ========================
# عرض النتائج والتحليلات
# ========================
TIER_INFO = {
    "Low": {
        "ar": "سعر اقتصادي (منخفض)",
        "emoji": "🟢",
        "css": "tier-low",
        "rgb": [16, 185, 129, 225],
        "desc": "العقار يقع في الشريحة السعرية الاقتصادية مقارنة ببقية مناطق كاليفورنيا."
    },
    "Medium": {
        "ar": "سعر متوسط",
        "emoji": "🟠",
        "css": "tier-medium",
        "rgb": [245, 158, 11, 225],
        "desc": "العقار يقع في الفئة السعرية المتوسطة المتوازنة في سوق كاليفورنيا."
    },
    "High": {
        "ar": "سعر مرتفع (فاخر)",
        "emoji": "🔴",
        "css": "tier-high",
        "rgb": [225, 29, 72, 225],
        "desc": "العقار ضمن الفئة المرتفعة؛ غالباً بسبب ارتفاع الدخل في المنطقة أو القرب من المراكز الساحلية الكبرى."
    }
}

res = st.session_state.result
if res is not None:
    price = res["price"]
    tier = res["tier"]
    t_info = TIER_INFO.get(tier, TIER_INFO["Medium"])

    st.divider()
    st.subheader("📊 نتيجة التوقع والتحليل المالي")

    # شريط ملخص مواصفات العقار
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(f"<div class='spec-pill'>💵 <b>دخل المنطقة:</b> ${res['med_inc'] * 10000:,.0f}/سنة</div>", unsafe_allow_html=True)
    s2.markdown(f"<div class='spec-pill'>🕰️ <b>عمر العقار:</b> {int(res['house_age'])} سنة</div>", unsafe_allow_html=True)
    s3.markdown(f"<div class='spec-pill'>🚪 <b>متوسط الغرف:</b> {res['rooms']:.1f} غرفة</div>", unsafe_allow_html=True)
    s4.markdown(f"<div class='spec-pill'>👥 <b>الإشغال بالمنزل:</b> {res['occupancy']:.1f} فرد</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # الكروت الرئيسية للسعر والتصنيف
    c_price, c_tier = st.columns(2)
    with c_price:
        st.markdown(f"""
        <div class="price-card">
            <div class="price-label">السعر المتوقع للمنزل (Predicted House Price)</div>
            <p class="price-value">${price:,.2f}</p>
            <div class="price-sub">تقدير القيمة السوقية المتوسطة للعقار</div>
        </div>
        """, unsafe_allow_html=True)

    with c_tier:
        st.markdown(f"""
        <div class="tier-card {t_info['css']}">
            <div style="font-size:0.92rem; opacity:0.92; margin-bottom:8px; font-weight:600;">الفئة السعرية (Price Category)</div>
            <div style="font-size:1.95rem; font-weight:800; line-height:1.2;">{t_info['emoji']} {t_info['ar']}</div>
            <div style="font-size:0.85rem; margin-top:8px; opacity:0.92;">Classification Label: <b>{tier}</b></div>
        </div>
        """, unsafe_allow_html=True)

    # الحسابات المالية
    diff_pct = ((price - CA_AVG_PRICE) / CA_AVG_PRICE) * 100
    diff_label = f"أعلى بـ {abs(diff_pct):.1f}%" if diff_pct >= 0 else f"أقل بـ {abs(diff_pct):.1f}%"
    price_per_room = price / max(res["rooms"], 1.0)

    down_payment_val = price * (down_payment_pct / 100.0)
    loan_amount = max(0.0, price - down_payment_val)
    monthly_mortgage = calc_monthly_mortgage(loan_amount, interest_rate, loan_years)

    annual_income = res["med_inc"] * 10000.0
    price_to_income = price / max(annual_income, 1.0)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="mini-card">
            <div class="mini-title">مقارنة بمتوسط كاليفورنيا</div>
            <div class="mini-val">{diff_label}</div>
            <div class="mini-sub">المتوسط العام: ${CA_AVG_PRICE:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="mini-card">
            <div class="mini-title">القسط الشهري التقريبي</div>
            <div class="mini-val">${monthly_mortgage:,.0f} / شهر</div>
            <div class="mini-sub">مقدم {down_payment_pct}% • {loan_years} سنة • {interest_rate}%</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="mini-card">
            <div class="mini-title">متوسط سعر الغرفة</div>
            <div class="mini-val">${price_per_room:,.0f}</div>
            <div class="mini-sub">بناءً على {res['rooms']:.1f} غرفة</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="mini-card">
            <div class="mini-title">نسبة السعر للدخل السنوي</div>
            <div class="mini-val">{price_to_income:.1f}x</div>
            <div class="mini-sub">دخل المنطقة: ${annual_income:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    # شريط موقع السعر في السوق
    st.markdown("<br>", unsafe_allow_html=True)
    market_ratio = min(max(price / CA_MAX_PRICE, 0.0), 1.0)
    st.write(f"**📈 موقع السعر داخل نطاق الداتا ({market_ratio * 100:.1f}% من سقف ${CA_MAX_PRICE:,.0f}):**")
    st.progress(market_ratio)

    # احتمالات التصنيف
    if res["probs"]:
        st.write("**🤖 احتمالات موديل التصنيف (`HistGradientBoosting` / `RandomForest`):**")
        p1, p2, p3 = st.columns(3)
        p1.metric("🟢 Low (اقتصادي)", f"{res['probs'].get('Low', 0.0) * 100:.2f}%")
        p2.metric("🟠 Medium (متوسط)", f"{res['probs'].get('Medium', 0.0) * 100:.2f}%")
        p3.metric("🔴 High (مرتفع)", f"{res['probs'].get('High', 0.0) * 100:.2f}%")

    # سيناريوهات تغير السعر +/- 10%
    with st.expander("⚖️ محاكاة سيناريوهات السعر والقسط (±10%)"):
        low_p = price * 0.90
        high_p = price * 1.10
        low_m = calc_monthly_mortgage(max(0.0, low_p * (1 - down_payment_pct / 100.0)), interest_rate, loan_years)
        high_m = calc_monthly_mortgage(max(0.0, high_p * (1 - down_payment_pct / 100.0)), interest_rate, loan_years)

        sc_df = pd.DataFrame([
            {"السيناريو": "تفاوض / انخفاض (-10%)", "السعر التقديري": f"${low_p:,.2f}", "القسط الشهري": f"${low_m:,.0f}/شهر"},
            {"السيناريو": "التوقع الأساسي (Base)", "السعر التقديري": f"${price:,.2f}", "القسط الشهري": f"${monthly_mortgage:,.0f}/شهر"},
            {"السيناريو": "ارتفاع السوق (+10%)", "السعر التقديري": f"${high_p:,.2f}", "القسط الشهري": f"${high_m:,.0f}/شهر"},
        ])
        st.dataframe(sc_df, use_container_width=True, hide_index=True)

    # ملخص ذكي + تحميل تقرير
    age_note = (
        "المنزل حديث نسبياً"
        if res["house_age"] <= 15
        else ("عمر المنزل متوسط" if res["house_age"] <= 35 else "المنزل قديم نسبياً وقد يحتاج صيانة أو تجديد")
    )
    cap_note = (
        " • ⚠️ السعر قريب جداً من الحد الأقصى المثبت في الداتا ($500,001)."
        if price >= 495000
        else ""
    )

    st.markdown(f"""
    <div class="insight-box">
        <b>💡 ملخص التقييم:</b> {t_info['desc']}{cap_note}<br>
        • {age_note} (عمره {int(res['house_age'])} سنة).<br>
        • المقدم المطلوب بنسبة {down_payment_pct}% يساوي تقريباً <b>${down_payment_val:,.0f}</b> (قيمة التمويل: <b>${loan_amount:,.0f}</b>).
    </div>
    """, unsafe_allow_html=True)

    report_text = (
        f"California House Price AI Report\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"Coordinates: ({res['lat']:.4f}, {res['lon']:.4f})\n"
        f"Predicted Price: ${price:,.2f}\n"
        f"Price Tier: {tier} ({t_info['ar']})\n"
        f"Comparison vs CA Avg: {diff_label}\n"
        f"Price per Room: ${price_per_room:,.2f}\n"
        f"Estimated Monthly Mortgage: ${monthly_mortgage:,.0f}\n"
    )
    st.download_button(
        "📄 تحميل ملخص التقييم (TXT)",
        data=report_text,
        file_name="house_price_valuation_report.txt",
        mime="text/plain",
        use_container_width=True
    )


# ========================
# الخريطة الـ 3D والأقمار الصناعية والتضاريس
# ========================
st.divider()
st.subheader("🗺️ خريطة الموقع (3D + أقمار صناعية وتضاريس)")

tab_3d, tab_sat = st.tabs(["🏙️ خريطة 3D للمباني والسعر", "🛰️ أقمار صناعية وتضاريس (Google Maps)"])

with tab_3d:
    map_styles = {
        "مباني 3D (OpenFreeMap)": "https://tiles.openfreemap.org/styles/liberty",
        "داكن احترافي (Carto Dark)": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        "فاتح (Carto Light)": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    }
    chosen_style_name = st.radio(
        "اختر ستايل الخريطة الـ 3D (اسحب مع Ctrl لتدوير وإمالة الكاميرا):",
        list(map_styles.keys()),
        horizontal=True
    )

    if res is not None:
        tower_height = max(90.0, min(res["price"] / 650.0, 800.0))
        tower_color = TIER_INFO.get(res["tier"], TIER_INFO["Medium"])["rgb"]
        price_txt = f"${res['price']:,.0f}"
        tier_txt = TIER_INFO.get(res["tier"], TIER_INFO["Medium"])["ar"]
    else:
        tower_height = 220.0
        tower_color = [56, 189, 248, 225]
        price_txt = "اضغط توقع السعر أولاً"
        tier_txt = "غير محدد بعد"

    point_df = pd.DataFrame([{
        "lat": latitude,
        "lon": longitude,
        "elevation": tower_height,
        "color": tower_color,
        "label": "موقع المنزل المختار",
        "price_text": price_txt,
        "tier": tier_txt,
    }])

    column_layer = pdk.Layer(
        "ColumnLayer",
        data=point_df,
        get_position="[lon, lat]",
        get_elevation="elevation",
        elevation_scale=1,
        radius=55,
        get_fill_color="color",
        pickable=True,
        auto_highlight=True,
        extruded=True,
    )

    ring_layer = pdk.Layer(
        "ScatterplotLayer",
        data=point_df,
        get_position="[lon, lat]",
        get_radius=135,
        get_fill_color=[56, 189, 248, 70],
        get_line_color=[56, 189, 248, 220],
        stroked=True,
        line_width_min_pixels=2,
    )

    view_state = pdk.ViewState(
        latitude=latitude,
        longitude=longitude,
        zoom=14.5,
        pitch=60,
        bearing=-20
    )

    deck = pdk.Deck(
        layers=[ring_layer, column_layer],
        initial_view_state=view_state,
        map_style=map_styles[chosen_style_name],
        tooltip={
            "html": "<b>{label}</b><br/>السعر: {price_text}<br/>الفئة: {tier}",
            "style": {"backgroundColor": "#0f172a", "color": "white", "borderRadius": "8px"}
        }
    )
    st.pydeck_chart(deck, use_container_width=True)

with tab_sat:
    gmap_modes = {
        "🛰️ أقمار صناعية + شوارع (Hybrid)": "h",
        "🏡 أقمار صناعية صافية (Satellite)": "k",
        "⛰️ تضاريس وجبال (Terrain)": "p",
    }
    selected_gmap = st.radio("نوع عرض جوجل مابس:", list(gmap_modes.keys()), horizontal=True)
    gmap_code = gmap_modes[selected_gmap]

    components.html(f"""
    <iframe
        width="100%"
        height="450"
        style="border:0; border-radius:14px; box-shadow: 0 6px 18px rgba(0,0,0,0.3);"
        loading="lazy"
        allowfullscreen
        referrerpolicy="no-referrer-when-downgrade"
        src="https://maps.google.com/maps?q={latitude},{longitude}&t={gmap_code}&z=16&ie=UTF8&iwloc=&output=embed">
    </iframe>
    """, height=465)

    st.link_button(
        "🌍 افتح الموقع مباشرة في Google Maps 3D",
        f"https://www.google.com/maps/@{latitude},{longitude},350a,35y,45t/data=!3m1!1e3",
        use_container_width=True
    )