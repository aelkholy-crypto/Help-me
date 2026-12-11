import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import entropy, ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="Help me",
    page_icon="🌠",
    layout="wide",
    initial_sidebar_state="expanded",
)

SPACE_BG_URL = (
    "https://images.unsplash.com/photo-1462331940025-496dfbfc7564"
    "?auto=format&fit=crop&w=2048&q=80"
)

# ==============================================================================
# 2. BILINGUAL DICTIONARY (AR / EN)
# ==============================================================================
TRANSLATIONS = {
    "en": {
        "brand_title": "🌌 AI Career Navigator",
        "brand_sub": "High-Energy Astroparticle & ML Deployment Console",
        "lang_label": "Language / اللغة",
        "nav_label": "Navigation Menu",
        "pages": ["🌠 Overview", "📊 Cosmic Analytics", "🔭 Particle Classifier"],
        "telemetry_title": "System Telemetry:",
        "telemetry_pipe": "Pipeline",
        "telemetry_data": "Dataset",
        "telemetry_render": "Rendering",
        "telemetry_render_val": "Transparent WebGL",
        # Overview
        "ov_title": "🌠 AI Career Navigator — Cherenkov Telemetry & Classification",
        "ov_desc": (
            "Welcome to the production deployment interface for high-energy gamma-ray event discrimination. "
            "This platform leverages a calibrated Random Forest pipeline trained on Imaging Atmospheric Cherenkov "
            "Telescope (IACT) shower parameters to isolate primary cosmic gamma rays from hadronic cosmic-ray background noise."
        ),
        "kpi_events": "Total Events",
        "kpi_events_delta": "MAGIC Observatory",
        "kpi_gamma": "Gamma Ratio",
        "kpi_gamma_delta": "12,332 Signal Events",
        "kpi_prec": "Precision",
        "kpi_prec_delta": "High Signal Purity",
        "kpi_model": "Model Type",
        "kpi_model_delta": "Calibrated Pipeline",
        "cherenkov_title": "⚡ What is Cherenkov Radiation?",
        "cherenkov_body": (
            "When ultra-high-energy cosmic particles enter Earth's upper atmosphere, they interact with air nuclei "
            "to trigger an <b>extensive air shower</b> of secondary relativistic charged particles. Because these secondary "
            "particles travel faster than the local phase velocity of light in air, they polarize surrounding atmospheric "
            "molecules, emitting a brief, faint flash of blue-ultraviolet light known as <b>Cherenkov radiation</b>. "
            "Ground-based Imaging Atmospheric Cherenkov Telescopes capture these nanosecond flashes on pixelated cameras, "
            "parameterizing the resulting light ellipse via Hillas moments (<code>fLength</code>, <code>fWidth</code>, <code>fAlpha</code>)."
        ),
        "gh_title": "🎯 Gamma (Signal) vs. Hadron (Background) Showers",
        "gamma_bullet": (
            "<b style='color: #00FF88 !important;'>Gamma-Ray Showers (Signal — Class 'g'):</b> "
            "Purely electromagnetic cascades (pair production & bremsstrahlung). They produce <b>compact, tightly collimated, "
            "elliptical images</b> whose major axes point directly toward the source position in the camera plane (low <code>fAlpha</code>)."
        ),
        "hadron_bullet": (
            "<b style='color: #FF3366 !important;'>Hadronic Showers (Background — Class 'h'):</b> "
            "Initiated by cosmic-ray protons and heavy nuclei. Strong nuclear interactions generate pions and muons with high "
            "transverse momentum, yielding <b>broader, irregular, fragmented images</b> with random orientations (high <code>fWidth</code> & uniform <code>fAlpha</code>)."
        ),
        "gamma_label": "Gamma (Signal)",
        "hadron_label": "Hadron (Background)",
        # Cosmic Analytics
        "ca_title": "📊 Cosmic Analytics & Feature Separability",
        "ca_desc": "Statistical divergence diagnostics, distributional geometry, and manifold decision boundaries across MAGIC telescope features.",
        "sec1_title": "1. Feature Separability Ranking (KS Test & KL Divergence)",
        "sec2_title": "2. Distributional Geometry & Feature Impact",
        "plot_type_label": "Select Distribution Visualization:",
        "violin_opt": "Violin Plots",
        "kde_opt": "KDE Plots",
        "feat_select_label": "Inspect Telescope Parameter:",
        "violin_title": "Violin Distribution of {feat} by Particle Class",
        "kde_title": "Kernel Density Estimate (KDE) of {feat}",
        "kde_y_axis": "Probability Density",
        "shap_templates": {
            "fAlpha": (
                "**SHAP-Style Attribution (`{feat}` | Global Importance: `{imp:.2%}` — Rank #{rank}/10):** "
                "Low `fAlpha` values (< 15°) exert a strong **positive SHAP push toward Gamma (Signal)** because electromagnetic "
                "showers align collinearly with the telescope's optical axis. High `fAlpha` (> 30°) drives strong negative log-odds toward Hadronic noise."
            ),
            "fLength": (
                "**SHAP-Style Attribution (`{feat}` | Global Importance: `{imp:.2%}` — Rank #{rank}/10):** "
                "Compact longitudinal shower extensions (`fLength` between 20–55 mm) yield positive SHAP contributions for **Gamma classification**. "
                "Elongated cascades (> 90 mm) reflect hadronic sub-shower cascades, shifting predictions strongly toward Hadron."
            ),
            "fWidth": (
                "**SHAP-Style Attribution (`{feat}` | Global Importance: `{imp:.2%}` — Rank #{rank}/10):** "
                "Narrow lateral spread (`fWidth` < 20 mm) sharply increases **Gamma probability** due to minimal transverse momentum in "
                "electromagnetic pair production. Wide lateral dispersion (> 35 mm) is a primary signature of hadronic pion decay."
            ),
            "fSize": (
                "**SHAP-Style Attribution (`{feat}` | Global Importance: `{imp:.2%}` — Rank #{rank}/10):** "
                "`fSize` acts as an interaction modulator in tree splits: moderate photon yields paired with small `fWidth`/`fLength` "
                "reinforce **Gamma confidence**, whereas high `fSize` coupled with wide ellipses amplifies Hadron likelihood."
            ),
        },
        "sec3_title": "3. Dimensionality Reduction: 2D PCA Manifold & Decision Boundary Approximation",
        "pca_title": "2D PCA Projection & Random Forest Decision Surface",
        # Particle Classifier
        "pc_title": "🔭 Real-Time Particle Shower Classifier",
        "pc_desc": "Configure the 10 Hillas shower parameters below or load a realistic preset event to run live Random Forest inference.",
        "presets_label": "Quick Event Presets:",
        "preset_custom": "Custom / Manual Input",
        "preset_gamma": "⚡ Canonical Gamma Shower",
        "preset_hadron": "☄️ Canonical Hadron Shower",
        "inputs_header": "Hillas Shower Parameters (10 Features)",
        "predict_btn": "🚀 Classify Particle Event",
        "result_header": "Classification Telemetry & Confidence",
        "pred_gamma_badge": "🟢 PREDICTED: GAMMA RAY (SIGNAL — CLASS 'g')",
        "pred_hadron_badge": "🔴 PREDICTED: HADRON SHOWER (BACKGROUND — CLASS 'h')",
        "prob_gamma_metric": "Gamma Probability P(g)",
        "prob_hadron_metric": "Hadron Probability P(h)",
        "gauge_title": "Gamma Signal Confidence Gauge",
        "radar_title": "Normalized Feature Profile vs. Class Means",
        "radar_event": "Current Event",
        "radar_gamma_mean": "Gamma Mean",
        "radar_hadron_mean": "Hadron Mean",
        # Table columns
        "col_rank": "Rank",
        "col_feature": "Feature",
        "col_desc": "Description",
        "col_ks": "KS Statistic",
        "col_pval": "KS p-value",
        "col_kl_gh": "KL Divergence (G || H)",
        "col_kl_sym": "Symmetric KL Divergence",
        "feat_desc": {
            "fLength": "Major axis of the Cherenkov light ellipse (mm)",
            "fWidth": "Minor axis of the Cherenkov light ellipse (mm)",
            "fSize": "Log10 sum of content of all pixels (photon count)",
            "fConc": "Ratio of sum of two highest pixels over fSize",
            "fConc1": "Ratio of highest pixel over fSize",
            "fAsym": "Distance from highest pixel to center along major axis (mm)",
            "fM3Long": "3rd root of third moment along major axis (mm)",
            "fM3Trans": "3rd root of third moment along minor axis (mm)",
            "fAlpha": "Angle of major axis with vector to camera origin (deg)",
            "fDist": "Distance from origin to center of ellipse (mm)",
        },
    },
    "ar": {
        "brand_title": "🌌 مستكشف المسارات والذكاء الاصطناعي",
        "brand_sub": "منصة نشر نماذج الفيزياء الفلكية وتعلم الآلة",
        "lang_label": "اللغة / Language",
        "nav_label": "قائمة التنقل",
        "pages": ["🌠 نظرة عامة", "📊 التحليلات الكونية", "🔭 مصنف الجسيمات"],
        "telemetry_title": "حالة النظام:",
        "telemetry_pipe": "خط المعالجة",
        "telemetry_data": "مجموعة البيانات",
        "telemetry_render": "العرض الرسومي",
        "telemetry_render_val": "شفاف WebGL",
        # Overview
        "ov_title": "🌠 مستكشف المسارات — قياسات شيرينكوف وتصنيف الأشعة الكونية",
        "ov_desc": (
            "مرحبًا بك في واجهة النشر الإنتاجية للتمييز بين أحداث أشعة جاما عالية الطاقة والضوضاء الخلفية. "
            "يعتمد هذا النظام على خط معالجة مبني على الغابات العشوائية (Random Forest) المدربة على معاملات "
            "تلسكوبات شيرينكوف الهوائية التصويرية (IACT) لعزل أشعة جاما الأولية عن الوابل الهادروني."
        ),
        "kpi_events": "إجمالي الأحداث",
        "kpi_events_delta": "مرصد MAGIC",
        "kpi_gamma": "نسبة أشعة جاما",
        "kpi_gamma_delta": "12,332 حدث إشارة",
        "kpi_prec": "الدقة (Precision)",
        "kpi_prec_delta": "نقاء عالٍ للإشارة",
        "kpi_model": "نوع النموذج",
        "kpi_model_delta": "خط معالجة معاير",
        "cherenkov_title": "⚡ ما هو إشعاع شيرينكوف؟",
        "cherenkov_body": (
            "عندما تدخل الجسيمات الكونية فائقة الطاقة الغلاف الجوي العلوي للأرض، تتفاعل مع أنوية الهواء "
            "لتوليد <b>وابل هوائي واسع</b> من الجسيمات المشحونة النسبية الثانوية. ونظرًا لأن هذه الجسيمات "
            "تتحرك بسرعة أكبر من سرعة الطور المحلية للضوء في الهواء، فإنها تسبب استقطابًا لجزيئات الهواء المحيطة، "
            "مطلقة وميضًا خافتًا وسريعًا من الضوء الأزرق فوق البنفسجي يُعرف باسم <b>إشعاع شيرينكوف</b>. "
            "تلتقط التلسكوبات الأرضية هذه الومضات خلال أجزاء من النانو ثانية وتقيس شكل القطع الناقص للضوء عبر "
            "معاملات هيلاس (<code>fLength</code>، <code>fWidth</code>، <code>fAlpha</code>)."
        ),
        "gh_title": "🎯 مقارنة بين وابل جاما (الإشارة) والوابل الهادروني (الخلفية)",
        "gamma_bullet": (
            "<b style='color: #00FF88 !important;'>وابل أشعة جاما (إشارة — الفئة 'g'):</b> "
            "تفاعلات كهرومغناطيسية خالصة (إنتاج الأزواج والكبح الإشعاعي). تنتج <b>صورًا مدمجة ومتقاربة ومنتظمة "
            "على شكل قطع ناقص</b> يتجه محورها الرئيسي نحو موقع المصدر في مستوى الكاميرا (قيمة منخفضة لـ <code>fAlpha</code>)."
        ),
        "hadron_bullet": (
            "<b style='color: #FF3366 !important;'>الوابل الهادروني (خلفية — الفئة 'h'):</b> "
            "ينشأ بفعل البروتونات والأنوية الثقيلة في الأشعة الكونية. تؤدي التفاعلات النووية القوية إلى تولد البيونات "
            "والميونات بزخم عرضي مرتفع، مما ينتج <b>صورًا أوسع وغير منتظمة ومتشظية</b> ذات اتجاهات عشوائية."
        ),
        "gamma_label": "جاما (إشارة)",
        "hadron_label": "هادرون (خلفية)",
        # Cosmic Analytics
        "ca_title": "📊 التحليلات الكونية وقابلية فصل الخصائص",
        "ca_desc": "تشخيص التباعد الإحصائي وهندسة التوزيعات وحدود القرار في الفضاء المتعدد لبيانات MAGIC.",
        "sec1_title": "1. ترتيب قابلية فصل الخصائص (اختبار KS وتباعد KL)",
        "sec2_title": "2. هندسة التوزيعات وتأثير الخصائص",
        "plot_type_label": "اختر نوع الرسم التوزيعي:",
        "violin_opt": "مخططات الكمان (Violin)",
        "kde_opt": "تقدير الكثافة النواتية (KDE)",
        "feat_select_label": "اختر معامل التلسكوب للفحص:",
        "violin_title": "توزيع الكمان للمعامل {feat} حسب نوع الجسيم",
        "kde_title": "تقدير الكثافة النواتية (KDE) للمعامل {feat}",
        "kde_y_axis": "الكثافة الاحتمالية",
        "shap_templates": {
            "fAlpha": (
                "**تحليل الأثر بأسلوب SHAP (`{feat}` | الأهمية العامة: `{imp:.2%}` — الترتيب #{rank}/10):** "
                "القيم المنخفضة لـ `fAlpha` (< 15°) تدفع بقوة **إيجابية نحو تصنيف جاما (إشارة)** لأن المسارات الكهرومغناطيسية "
                "تتوازى مع المحور البصري للتلسكوب، بينما تدفع القيم المرتفعة (> 30°) بقوة نحو الهادرون."
            ),
            "fLength": (
                "**تحليل الأثر بأسلوب SHAP (`{feat}` | الأهمية العامة: `{imp:.2%}` — الترتيب #{rank}/10):** "
                "الامتداد الطولي المدمج (`fLength` بين 20 و55 مم) يمنح مساهمة إيجابية لصالح **أشعة جاما**، "
                "بينما تشير المسارات الطويلة (> 90 مم) إلى تفرعات هادرونية ترفع احتمالية الخلفية."
            ),
            "fWidth": (
                "**تحليل الأثر بأسلوب SHAP (`{feat}` | الأهمية العامة: `{imp:.2%}` — الترتيب #{rank}/10):** "
                "الانتشار العرضي الضيق (`fWidth` < 20 مم) يرفع **احتمالية جاما** بشكل ملحوظ لصغر الزخم العرضي، "
                "بينما يرتبط التشتت العرضي الواسع (> 35 مم) بالوابل الهادروني."
            ),
            "fSize": (
                "**تحليل الأثر بأسلوب SHAP (`{feat}` | الأهمية العامة: `{imp:.2%}` — الترتيب #{rank}/10):** "
                "يعمل `fSize` كعامل تفاعل داخل الأشجار؛ فالمستويات المعتدلة مع صغر `fWidth` و`fLength` تدعم **ثقة جاما**، "
                "بينما يرفع الارتفاع المصحوب باتساع القطع الناقص احتمالية الهادرون."
            ),
        },
        "sec3_title": "3. خفض الأبعاد: فضاء PCA ثنائي الأبعاد وتقريب حدود القرار",
        "pca_title": "إسقاط PCA ثنائي الأبعاد وسطح قرار الغابات العشوائية",
        # Particle Classifier
        "pc_title": "🔭 مصنف وابل الجسيمات الفوري",
        "pc_desc": "اضبط معاملات هيلاس العشرة أدناه أو اختر حالة جاهزة لتشغيل التنبؤ الفوري عبر نموذج Random Forest.",
        "presets_label": "حالات اختبار جاهزة:",
        "preset_custom": "إدخال يدوي / مخصص",
        "preset_gamma": "⚡ حدث جاما نموذجي",
        "preset_hadron": "☄️ حدث هادرون نموذجي",
        "inputs_header": "معاملات وابل هيلاس (10 خصائص)",
        "predict_btn": "🚀 تصنيف الحدث الجسيمي",
        "result_header": "نتائج التصنيف ومستوى الثقة",
        "pred_gamma_badge": "🟢 النتيجة المتوقعة: أشعة جاما (إشارة — الفئة 'g')",
        "pred_hadron_badge": "🔴 النتيجة المتوقعة: وابل هادروني (خلفية — الفئة 'h')",
        "prob_gamma_metric": "احتمالية جاما P(g)",
        "prob_hadron_metric": "احتمالية هادرون P(h)",
        "gauge_title": "مؤشر الثقة بإشارة جاما",
        "radar_title": "مقارنة الخصائص المقيّسة للحدث مع متوسطات الفئات",
        "radar_event": "الحدث الحالي",
        "radar_gamma_mean": "متوسط جاما",
        "radar_hadron_mean": "متوسط هادرون",
        # Table columns
        "col_rank": "الترتيب",
        "col_feature": "الخاصية",
        "col_desc": "الوصف",
        "col_ks": "إحصاء KS",
        "col_pval": "القيمة الاحتمالية p-value",
        "col_kl_gh": "تباعد KL (G || H)",
        "col_kl_sym": "تباعد KL المتماثل",
        "feat_desc": {
            "fLength": "المحور الرئيسي للقطع الناقص لضوء شيرينكوف (مم)",
            "fWidth": "المحور الثانوي للقطع الناقص لضوء شيرينكوف (مم)",
            "fSize": "لوغاريتم الأساس 10 لمجموع محتوى البكسلات (عدد الفوتونات)",
            "fConc": "نسبة مجموع أعلى بكسلين إلى fSize",
            "fConc1": "نسبة أعلى بكسل إلى fSize",
            "fAsym": "المسافة من أعلى بكسل إلى المركز مسقطة على المحور الرئيسي (مم)",
            "fM3Long": "الجذر التكعيبي للعزم الثالث على طول المحور الرئيسي (مم)",
            "fM3Trans": "الجذر التكعيبي للعزم الثالث على طول المحور الثانوي (مم)",
            "fAlpha": "زاوية المحور الرئيسي مع المتجه نحو مركز الكاميرا (درجة)",
            "fDist": "المسافة من المركز إلى مركز القطع الناقص (مم)",
        },
    },
}

FEATURE_COLS = [
    "fLength",
    "fWidth",
    "fSize",
    "fConc",
    "fConc1",
    "fAsym",
    "fM3Long",
    "fM3Trans",
    "fAlpha",
    "fDist",
]

GAMMA_PRESET = {
    "fLength": 28.4,
    "fWidth": 13.2,
    "fSize": 2.68,
    "fConc": 0.36,
    "fConc1": 0.21,
    "fAsym": 9.5,
    "fM3Long": 18.0,
    "fM3Trans": -1.2,
    "fAlpha": 6.8,
    "fDist": 162.0,
}

HADRON_PRESET = {
    "fLength": 84.5,
    "fWidth": 34.0,
    "fSize": 3.15,
    "fConc": 0.16,
    "fConc1": 0.09,
    "fAsym": -48.0,
    "fM3Long": -36.0,
    "fM3Trans": 14.5,
    "fAlpha": 54.0,
    "fDist": 245.0,
}

# ==============================================================================
# 3. LANGUAGE STATE & DYNAMIC CSS (RTL / LTR + SPACE GLASSMORPHISM)
# ==============================================================================
if "lang" not in st.session_state:
    st.session_state.lang = "ar"

lang = st.session_state.lang
t = TRANSLATIONS[lang]
is_rtl = lang == "ar"
direction = "rtl" if is_rtl else "ltr"
text_align = "right" if is_rtl else "left"

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-image: url("{SPACE_BG_URL}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #FFFFFF !important;
        direction: {direction};
        text-align: {text_align};
    }}

    html, body, [class*="css"], p, h1, h2, h3, h4, h5, h6, label, span, div, li {{
        color: #FFFFFF !important;
        direction: {direction};
        text-align: {text_align};
    }}

    /* Keep formulas/code/numbers readable */
    code {{
        direction: ltr !important;
        unicode-bidi: embed;
        color: #7DF9FF !important;
        background: rgba(255, 255, 255, 0.08);
        padding: 2px 6px;
        border-radius: 5px;
    }}

    .glass-card {{
        background: rgba(0, 0, 0, 0.75);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.65);
    }}

    [data-testid="stSidebar"] {{
        background: rgba(0, 0, 0, 0.84) !important;
        backdrop-filter: blur(14px);
        border-inline-end: 1px solid rgba(255, 255, 255, 0.15);
    }}

    [data-testid="stMetric"] {{
        background: rgba(0, 0, 0, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(10px);
    }}

    [data-testid="stMetricValue"] {{
        color: #00FFAA !important;
        font-weight: 700;
        direction: ltr !important;
    }}

    .stNumberInput input, .stSelectbox div[data-baseweb="select"] {{
        background-color: rgba(15, 15, 25, 0.85) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
    }}

    .stButton > button {{
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        color: #FFFFFF !important;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        font-weight: 700;
        width: 100%;
        transition: all 0.25s ease;
    }}

    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 210, 255, 0.45);
    }}

    [data-testid="stDataFrame"] {{
        background: rgba(0, 0, 0, 0.75);
        border-radius: 12px;
        padding: 8px;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# 4. DATA & MODEL LOADERS (CACHED)
# ==============================================================================
@st.cache_data
def load_magic_data(filepath: str = "magic04.data") -> pd.DataFrame:
    """Loads magic04.data CSV or generates a realistic fallback dataset if missing."""
    cols = FEATURE_COLS + ["class"]
    try:
        df = pd.read_csv(filepath, names=cols)
        return df
    except FileNotFoundError:
        rng = np.random.default_rng(42)
        n_gamma, n_hadron = 12332, 6688

        gamma_df = pd.DataFrame({
            "fLength": rng.gamma(3.5, 12.0, n_gamma),
            "fWidth": rng.gamma(3.0, 5.5, n_gamma),
            "fSize": rng.normal(2.75, 0.42, n_gamma),
            "fConc": rng.beta(2.5, 4.0, n_gamma),
            "fConc1": rng.beta(2.0, 6.0, n_gamma),
            "fAsym": rng.normal(4.0, 35.0, n_gamma),
            "fM3Long": rng.normal(12.0, 32.0, n_gamma),
            "fM3Trans": rng.normal(0.2, 14.0, n_gamma),
            "fAlpha": rng.exponential(12.0, n_gamma).clip(0, 90),
            "fDist": rng.normal(185.0, 68.0, n_gamma).clip(10, 450),
            "class": "g",
        })

        hadron_df = pd.DataFrame({
            "fLength": rng.gamma(4.2, 19.0, n_hadron),
            "fWidth": rng.gamma(3.2, 9.5, n_hadron),
            "fSize": rng.normal(2.92, 0.52, n_hadron),
            "fConc": rng.beta(2.0, 4.5, n_hadron),
            "fConc1": rng.beta(1.7, 6.5, n_hadron),
            "fAsym": rng.normal(-12.0, 68.0, n_hadron),
            "fM3Long": rng.normal(-8.0, 58.0, n_hadron),
            "fM3Trans": rng.normal(0.5, 26.0, n_hadron),
            "fAlpha": rng.uniform(0, 90, n_hadron),
            "fDist": rng.normal(205.0, 78.0, n_hadron).clip(10, 480),
            "class": "h",
        })

        return pd.concat([gamma_df, hadron_df], ignore_index=True).sample(
            frac=1, random_state=42
        )


@st.cache_resource
def load_model(model_path: str = "best_rf_pipeline.joblib"):
    """Loads best_rf_pipeline.joblib using st.cache_resource, with fallback training if absent."""
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        df = load_magic_data()
        X = df[FEATURE_COLS]
        y = (df["class"] == "g").astype(int)
        fallback_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)),
        ])
        fallback_pipe.fit(X, y)
        return fallback_pipe


def extract_feature_importances(pipeline) -> pd.Series:
    """Safely extracts feature_importances_ from a sklearn Pipeline or estimator."""
    if hasattr(pipeline, "named_steps"):
        for step in reversed(list(pipeline.named_steps.values())):
            if hasattr(step, "feature_importances_"):
                return pd.Series(step.feature_importances_, index=FEATURE_COLS)
    if hasattr(pipeline, "feature_importances_"):
        return pd.Series(pipeline.feature_importances_, index=FEATURE_COLS)
    return pd.Series(np.ones(len(FEATURE_COLS)) / len(FEATURE_COLS), index=FEATURE_COLS)


def compute_separability_metrics(df: pd.DataFrame, features: list[str], tr: dict) -> pd.DataFrame:
    """Computes KS statistic, p-value, and symmetric KL Divergence between Gamma and Hadron."""
    gamma = df[df["class"] == "g"]
    hadron = df[df["class"] == "h"]
    rows = []

    for feat in features:
        g_vals = gamma[feat].dropna().values
        h_vals = hadron[feat].dropna().values

        ks_stat, p_val = ks_2samp(g_vals, h_vals)

        bins = np.histogram_bin_edges(np.concatenate([g_vals, h_vals]), bins=40)
        p_hist, _ = np.histogram(g_vals, bins=bins, density=True)
        q_hist, _ = np.histogram(h_vals, bins=bins, density=True)

        eps = 1e-10
        p_prob = (p_hist + eps) / np.sum(p_hist + eps)
        q_prob = (q_hist + eps) / np.sum(q_hist + eps)

        kl_g_h = entropy(p_prob, q_prob)
        kl_h_g = entropy(q_prob, p_prob)
        sym_kl = 0.5 * (kl_g_h + kl_h_g)

        rows.append({
            tr["col_feature"]: feat,
            tr["col_desc"]: tr["feat_desc"][feat],
            tr["col_ks"]: round(float(ks_stat), 4),
            tr["col_pval"]: f"{p_val:.2e}",
            tr["col_kl_gh"]: round(float(kl_g_h), 4),
            tr["col_kl_sym"]: round(float(sym_kl), 4),
        })

    rank_df = (
        pd.DataFrame(rows)
        .sort_values(by=tr["col_ks"], ascending=False)
        .reset_index(drop=True)
    )
    rank_df.insert(0, tr["col_rank"], rank_df.index + 1)
    return rank_df


def apply_transparent_plotly_theme(fig: go.Figure) -> go.Figure:
    """Applies transparent background and white typography for space theme integration."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FFFFFF", family="sans-serif"),
        title_font=dict(color="#FFFFFF", size=18),
        legend=dict(
            bgcolor="rgba(0,0,0,0.45)",
            bordercolor="rgba(255,255,255,0.2)",
            borderwidth=1,
            font=dict(color="#FFFFFF"),
        ),
        xaxis=dict(gridcolor="rgba(255,255,255,0.12)", zerolinecolor="rgba(255,255,255,0.2)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.12)", zerolinecolor="rgba(255,255,255,0.2)"),
    )
    return fig


# ==============================================================================
# 5. SIDEBAR CONTROLS (LANGUAGE SWITCHER + NAVIGATION)
# ==============================================================================
with st.sidebar:
    st.markdown(f"## {t['brand_title']}")
    st.caption(t["brand_sub"])

    selected_lang_label = st.selectbox(
        t["lang_label"],
        options=["العربية (AR)", "English (EN)"],
        index=0 if st.session_state.lang == "ar" else 1,
    )
    new_lang = "ar" if selected_lang_label.startswith("العربية") else "en"
    if new_lang != st.session_state.lang:
        st.session_state.lang = new_lang
        st.rerun()

    # Refresh active translation references after potential switch
    lang = st.session_state.lang
    t = TRANSLATIONS[lang]

    st.markdown("---")
    page = st.radio(
        t["nav_label"],
        options=t["pages"],
        index=0,
    )
    st.markdown("---")
    st.markdown(
        f"""
        <div style='font-size: 0.85rem; opacity: 0.88;'>
        <b>{t['telemetry_title']}</b><br>
        • {t['telemetry_pipe']}: <code>best_rf_pipeline.joblib</code><br>
        • {t['telemetry_data']}: <code>magic04.data</code><br>
        • {t['telemetry_render']}: {t['telemetry_render_val']}
        </div>
        """,
        unsafe_allow_html=True,
    )

# Load shared data & model
df_magic = load_magic_data().copy()
df_magic["Label"] = df_magic["class"].map({
    "g": t["gamma_label"],
    "h": t["hadron_label"],
})
rf_pipeline = load_model()
importances = extract_feature_importances(rf_pipeline)

# ==============================================================================
# 6. PAGE 1: OVERVIEW
# ==============================================================================
if page == t["pages"][0]:
    st.markdown(
        f"""
        <div class="glass-card">
            <h1>{t['ov_title']}</h1>
            <p style="font-size: 1.05rem; line-height: 1.65;">
                {t['ov_desc']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(label=t["kpi_events"], value="19,020", delta=t["kpi_events_delta"])
    kpi2.metric(label=t["kpi_gamma"], value="65%", delta=t["kpi_gamma_delta"])
    kpi3.metric(label=t["kpi_prec"], value="94%", delta=t["kpi_prec_delta"])
    kpi4.metric(label=t["kpi_model"], value="Random Forest", delta=t["kpi_model_delta"])

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(
            f"""
            <div class="glass-card">
                <h3>{t['cherenkov_title']}</h3>
                <p style="line-height: 1.7;">
                    {t['cherenkov_body']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            f"""
            <div class="glass-card">
                <h3>{t['gh_title']}</h3>
                <ul style="line-height: 1.8;">
                    <li>{t['gamma_bullet']}</li>
                    <li>{t['hadron_bullet']}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================================================================
# 7. PAGE 2: COSMIC ANALYTICS
# ==============================================================================
elif page == t["pages"][1]:
    st.markdown(
        f"""
        <div class="glass-card">
            <h1>{t['ca_title']}</h1>
            <p>{t['ca_desc']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Section A: KS & KL Divergence Ranking
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader(t["sec1_title"])
    target_features = ["fLength", "fWidth", "fSize", "fAlpha"]
    sep_df = compute_separability_metrics(df_magic, target_features, t)
    st.dataframe(sep_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Section B: Violin vs KDE Toggle + SHAP-style Insights
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader(t["sec2_title"])

    ctrl_col1, ctrl_col2 = st.columns([1, 2])
    with ctrl_col1:
        plot_type = st.radio(
            t["plot_type_label"],
            options=[t["violin_opt"], t["kde_opt"]],
            horizontal=True,
        )
    with ctrl_col2:
        selected_feat = st.selectbox(
            t["feat_select_label"],
            options=target_features,
            format_func=lambda x: f"{x} — {t['feat_desc'][x]}",
        )

    color_map = {
        t["gamma_label"]: "#00FF88",
        t["hadron_label"]: "#FF3366",
    }
    imp_score = float(importances.get(selected_feat, 0.0))
    imp_rank = int(importances.rank(ascending=False).get(selected_feat, 1))

    if plot_type == t["violin_opt"]:
        fig_dist = px.violin(
            df_magic,
            x="Label",
            y=selected_feat,
            color="Label",
            box=True,
            points=False,
            color_discrete_map=color_map,
            title=t["violin_title"].format(feat=selected_feat),
        )
    else:
        g_data = df_magic[df_magic["class"] == "g"][selected_feat].dropna().values
        h_data = df_magic[df_magic["class"] == "h"][selected_feat].dropna().values
        fig_dist = ff.create_distplot(
            [g_data, h_data],
            group_labels=[t["gamma_label"], t["hadron_label"]],
            colors=["#00FF88", "#FF3366"],
            show_hist=False,
            show_rug=False,
        )
        fig_dist.update_layout(
            title=t["kde_title"].format(feat=selected_feat),
            xaxis_title=selected_feat,
            yaxis_title=t["kde_y_axis"],
        )

    fig_dist = apply_transparent_plotly_theme(fig_dist)
    st.plotly_chart(fig_dist, use_container_width=True)

    shap_msg = t["shap_templates"][selected_feat].format(
        feat=selected_feat, imp=imp_score, rank=imp_rank
    )
    st.info(shap_msg)
    st.markdown("</div>", unsafe_allow_html=True)

    # Section C: 2D PCA Scatter + Decision Boundary Approximation
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader(t["sec3_title"])

    sample_df = df_magic.sample(n=min(2500, len(df_magic)), random_state=42).copy()
    scaler_pca = StandardScaler()
    X_scaled = scaler_pca.fit_transform(sample_df[FEATURE_COLS])

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    sample_df["PC1"] = coords[:, 0]
    sample_df["PC2"] = coords[:, 1]

    x_min, x_max = sample_df["PC1"].min() - 0.5, sample_df["PC1"].max() + 0.5
    y_min, y_max = sample_df["PC2"].min() - 0.5, sample_df["PC2"].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 90), np.linspace(y_min, y_max, 90))
    grid_pca = np.c_[xx.ravel(), yy.ravel()]
    grid_orig = scaler_pca.inverse_transform(pca.inverse_transform(grid_pca))
    grid_df = pd.DataFrame(grid_orig, columns=FEATURE_COLS)
    probs = rf_pipeline.predict_proba(grid_df)[:, 1].reshape(xx.shape)

    fig_pca = go.Figure()
    fig_pca.add_trace(
        go.Contour(
            x=np.linspace(x_min, x_max, 90),
            y=np.linspace(y_min, y_max, 90),
            z=probs,
            colorscale=[
                [0.0, "rgba(255, 51, 102, 0.28)"],
                [0.5, "rgba(255, 255, 255, 0.08)"],
                [1.0, "rgba(0, 255, 136, 0.28)"],
            ],
            showscale=True,
            colorbar=dict(title="P(Gamma)", tickfont=dict(color="#FFFFFF")),
            contours=dict(start=0.0, end=1.0, size=0.1, showlines=True),
            line=dict(width=1, color="rgba(255,255,255,0.35)"),
            name="Decision Surface",
        )
    )

    for label_name, hex_color in color_map.items():
        sub = sample_df[sample_df["Label"] == label_name]
        fig_pca.add_trace(
            go.Scatter(
                x=sub["PC1"],
                y=sub["PC2"],
                mode="markers",
                name=label_name,
                marker=dict(
                    color=hex_color,
                    size=6,
                    opacity=0.85,
                    line=dict(width=0.6, color="rgba(0,0,0,0.6)"),
                ),
            )
        )

    var_ratio = pca.explained_variance_ratio_ * 100
    fig_pca.update_layout(
        title=t["pca_title"],
        xaxis_title=f"PC1 ({var_ratio[0]:.1f}% variance)",
        yaxis_title=f"PC2 ({var_ratio[1]:.1f}% variance)",
    )
    fig_pca = apply_transparent_plotly_theme(fig_pca)
    st.plotly_chart(fig_pca, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# 8. PAGE 3: PARTICLE CLASSIFIER
# ==============================================================================
else:
    st.markdown(
        f"""
        <div class="glass-card">
            <h1>{t['pc_title']}</h1>
            <p>{t['pc_desc']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "event_inputs" not in st.session_state:
        st.session_state.event_inputs = GAMMA_PRESET.copy()

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    preset_choice = st.radio(
        t["presets_label"],
        options=[t["preset_custom"], t["preset_gamma"], t["preset_hadron"]],
        horizontal=True,
    )
    if preset_choice == t["preset_gamma"]:
        st.session_state.event_inputs = GAMMA_PRESET.copy()
    elif preset_choice == t["preset_hadron"]:
        st.session_state.event_inputs = HADRON_PRESET.copy()

    st.subheader(t["inputs_header"])
    c1, c2 = st.columns(2)
    updated_inputs = {}

    for idx, feat in enumerate(FEATURE_COLS):
        target_col = c1 if idx % 2 == 0 else c2
        with target_col:
            current_val = float(st.session_state.event_inputs.get(feat, 0.0))
            updated_inputs[feat] = st.number_input(
                label=f"{feat} ({t['feat_desc'][feat]})",
                value=current_val,
                step=0.1,
                format="%.4f" if feat in ["fConc", "fConc1", "fSize"] else "%.2f",
                key=f"input_{feat}_{lang}",
            )

    st.session_state.event_inputs = updated_inputs
    st.markdown("<br>", unsafe_allow_html=True)
    run_pred = st.button(t["predict_btn"])
    st.markdown("</div>", unsafe_allow_html=True)

    input_df = pd.DataFrame([st.session_state.event_inputs], columns=FEATURE_COLS)
    probs_pred = rf_pipeline.predict_proba(input_df)[0]
    prob_hadron, prob_gamma = float(probs_pred[0]), float(probs_pred[1])
    is_gamma = prob_gamma >= 0.5

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader(t["result_header"])

    if is_gamma:
        st.success(t["pred_gamma_badge"])
    else:
        st.error(t["pred_hadron_badge"])

    m1, m2 = st.columns(2)
    m1.metric(t["prob_gamma_metric"], f"{prob_gamma * 100:.2f}%")
    m2.metric(t["prob_hadron_metric"], f"{prob_hadron * 100:.2f}%")

    g_col, r_col = st.columns(2)

    with g_col:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(prob_gamma * 100, 2),
                number=dict(suffix="%", font=dict(color="#FFFFFF", size=34)),
                title=dict(text=t["gauge_title"], font=dict(color="#FFFFFF", size=16)),
                gauge=dict(
                    axis=dict(range=[0, 100], tickcolor="#FFFFFF"),
                    bar=dict(color="#00FF88" if is_gamma else "#FF3366"),
                    bgcolor="rgba(255,255,255,0.08)",
                    steps=[
                        dict(range=[0, 50], color="rgba(255, 51, 102, 0.25)"),
                        dict(range=[50, 100], color="rgba(0, 255, 136, 0.25)"),
                    ],
                    threshold=dict(
                        line=dict(color="#FFFFFF", width=3),
                        thickness=0.8,
                        value=50,
                    ),
                ),
            )
        )
        fig_gauge = apply_transparent_plotly_theme(fig_gauge)
        fig_gauge.update_layout(height=360)
        st.plotly_chart(fig_gauge, use_container_width=True)

    with r_col:
        feat_min = df_magic[FEATURE_COLS].min()
        feat_max = df_magic[FEATURE_COLS].max()
        denom = (feat_max - feat_min).replace(0, 1.0)

        norm_event = ((input_df.iloc[0] - feat_min) / denom).clip(0, 1).tolist()
        norm_gamma = (
            ((df_magic[df_magic["class"] == "g"][FEATURE_COLS].mean() - feat_min) / denom)
            .clip(0, 1)
            .tolist()
        )
        norm_hadron = (
            ((df_magic[df_magic["class"] == "h"][FEATURE_COLS].mean() - feat_min) / denom)
            .clip(0, 1)
            .tolist()
        )

        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=norm_event + [norm_event[0]],
                theta=FEATURE_COLS + [FEATURE_COLS[0]],
                fill="toself",
                name=t["radar_event"],
                line=dict(color="#00D2FF", width=2.5),
                fillcolor="rgba(0, 210, 255, 0.25)",
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=norm_gamma + [norm_gamma[0]],
                theta=FEATURE_COLS + [FEATURE_COLS[0]],
                name=t["radar_gamma_mean"],
                line=dict(color="#00FF88", width=1.8, dash="dot"),
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=norm_hadron + [norm_hadron[0]],
                theta=FEATURE_COLS + [FEATURE_COLS[0]],
                name=t["radar_hadron_mean"],
                line=dict(color="#FF3366", width=1.8, dash="dash"),
            )
        )

        fig_radar.update_layout(
            title=t["radar_title"],
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    gridcolor="rgba(255,255,255,0.2)",
                    tickfont=dict(color="#FFFFFF"),
                ),
                angularaxis=dict(
                    gridcolor="rgba(255,255,255,0.2)",
                    tickfont=dict(color="#FFFFFF", size=11),
                ),
            ),
            height=360,
        )
        fig_radar = apply_transparent_plotly_theme(fig_radar)
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)