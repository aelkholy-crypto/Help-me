import ast
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# إعداد الصفحة والتصميم
# ==========================================
st.set_page_config(
    page_title="AI Career Navigator",
    page_icon="🧭",
    layout="wide",
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #131b2e 50%, #1a1025 100%);
        color: #f0f4f8;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(10px);
    }
    .skill-badge-have {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid #059669;
        padding: 4px 10px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.85rem;
    }
    .skill-badge-miss {
        display: inline-block;
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #dc2626;
        padding: 4px 10px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.85rem;
    }
    .gradient-title {
        background: linear-gradient(90deg, #3b82f6, #ef4444);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 1. تحميل وتجهيز الداتا (مربوط بملفات النوتبوك)
# ==========================================
DATA_DIR = Path(".")  # غيرها لو ملفات الداتا في فولدر تاني زي Path("data")

def parse_list_safe(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            v = json.loads(x)
            return v if isinstance(v, list) else []
        except Exception:
            try:
                v = ast.literal_eval(x)
                return v if isinstance(v, list) else []
            except Exception:
                return []
    return []

@st.cache_data(show_spinner="جاري تحميل وبناء محرك التوجيه المهني...")
def load_and_build_models():
    # تحميل الملفات الأساسية
    occ_df = pd.read_csv(DATA_DIR / "occupation_data.csv")
    skills_df = pd.read_csv(DATA_DIR / "essential_skills.csv")
    soft_df = pd.read_csv(DATA_DIR / "software_skills.csv")
    
    # استخدام النسخة المنضفة من النوتبوك أو الأصلية
    know_file = DATA_DIR / "knowledge_clean.csv" if (DATA_DIR / "knowledge_clean.csv").exists() else DATA_DIR / "knowledge.csv"
    know_df = pd.read_csv(know_file, on_bad_lines="skip")
    
    coursera_file = DATA_DIR / "coursera_clean.csv" if (DATA_DIR / "coursera_clean.csv").exists() else DATA_DIR / "coursera_courses.csv"
    courses_df = pd.read_csv(coursera_file)
    courses_df["course_skills"] = courses_df["course_skills"].apply(parse_list_safe)

    # تجميع المهارات والأدوات لكل وظيفة من O*NET
    top_skills = (
        skills_df[skills_df["Scale ID"] == "IM"]
        .sort_values("Data Value", ascending=False)
        .groupby("O*NET-SOC Code")["Element Name"]
        .apply(list)
        .to_dict()
    )

    top_know = (
        know_df[know_df["Scale ID"] == "IM"]
        .sort_values("Data Value", ascending=False)
        .groupby("O*NET-SOC Code")["Element Name"]
        .apply(lambda s: list(s)[:8])
        .to_dict()
    )

    # نركز على البرامج المطلوبة (Hot Technology / In Demand) أو أول 15 برنامج
    soft_sorted = soft_df.sort_values(["Hot Technology", "In Demand"], ascending=False)
    top_soft = (
        soft_sorted.groupby("O*NET-SOC Code")["Workplace Example"]
        .apply(lambda s: list(dict.fromkeys(s))[:15])
        .to_dict()
    )

    # بناء البروفايل النصي لكل وظيفة للمطابقة بالذكاء الاصطناعي
    occ_profiles = []
    for _, row in occ_df.iterrows():
        code = row["O*NET-SOC Code"]
        s_list = top_skills.get(code, [])
        k_list = top_know.get(code, [])
        t_list = top_soft.get(code, [])
        
        full_profile = (
            f"{row['Title']} {row['Title']} "
            f"{row['Description']} "
            f"{' '.join(s_list)} "
            f"{' '.join(k_list)} "
            f"{' '.join(t_list)}"
        )
        occ_profiles.append({
            "code": code,
            "title": row["Title"],
            "description": row["Description"],
            "skills": s_list,
            "knowledge": k_list,
            "software": t_list,
            "profile_text": full_profile
        })

    profiles_df = pd.DataFrame(occ_profiles)

    # تدريب موديل TF-IDF للوظائف
    occ_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)
    occ_matrix = occ_vectorizer.fit_transform(profiles_df["profile_text"])

    # تدريب موديل TF-IDF للكورسات
    courses_df["course_text"] = (
        courses_df["course_title"].fillna("") + " " +
        courses_df["course_skills"].apply(lambda x: " ".join(x)) + " " +
        courses_df["course_description"].fillna("")
    )
    course_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
    course_matrix = course_vectorizer.fit_transform(courses_df["course_text"])

    return profiles_df, occ_vectorizer, occ_matrix, courses_df, course_vectorizer, course_matrix

# ==========================================
# 2. دوال استخراج النص وتحليل الـ CV
# ==========================================
def extract_text_from_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text
    else:
        return uploaded_file.read().decode("utf-8", errors="ignore")

def analyze_cv(cv_text, profiles_df, occ_vectorizer, occ_matrix, top_n=5):
    cv_vec = occ_vectorizer.transform([cv_text])
    similarities = cosine_similarity(cv_vec, occ_matrix).flatten()
    
    top_indices = similarities.argsort()[::-1][:top_n]
    results = []
    cv_lower = cv_text.lower()

    for idx in top_indices:
        job = profiles_df.iloc[idx]
        score = round(float(similarities[idx]) * 100, 1)
        # تطبيع بسيط للنسبة عشان تكون معبرة بصرياً
        display_score = min(round(score * 2.2, 1), 98.5) if score > 5 else score

        # فحص المهارات والبرامج الموجودة والناقصة في الـ CV
        all_req = list(dict.fromkeys(job["software"][:10] + job["knowledge"][:5] + job["skills"][:5]))
        matched = [item for item in all_req if item.lower() in cv_lower]
        missing = [item for item in all_req if item.lower() not in cv_lower]

        results.append({
            "title": job["title"],
            "code": job["code"],
            "description": job["description"],
            "match_score": display_score,
            "matched_skills": matched,
            "missing_skills": missing,
            "all_software": job["software"],
            "all_knowledge": job["knowledge"]
        })
    return results

def recommend_courses(missing_skills, job_title, courses_df, course_vectorizer, course_matrix, top_k=4):
    query = f"{job_title} {' '.join(missing_skills)}"
    q_vec = course_vectorizer.transform([query])
    sims = cosine_similarity(q_vec, course_matrix).flatten()
    top_idx = sims.argsort()[::-1][:top_k]
    return courses_df.iloc[top_idx]

# ==========================================
# 3. واجهة المستخدم (UI)
# ==========================================
st.markdown('<div class="gradient-title">🧭 AI Career Navigator</div>', unsafe_allow_html=True)
st.write("ارفع السيرة الذاتية (CV) وسيقوم النظام بتحليل مهاراتك، ترشيح أنسب المسارات الوظيفية من O*NET، تحديد الفجوة المهارية، واقتراح كورسات Coursera لسدها.")

try:
    profiles_df, occ_vectorizer, occ_matrix, courses_df, course_vectorizer, course_matrix = load_and_build_models()
except FileNotFoundError as e:
    st.error(f"⚠️ تأكد من وجود ملفات الداتا (`occupation_data.csv`, `essential_skills.csv`, `software_skills.csv`, `knowledge_clean.csv`, `coursera_clean.csv`) في نفس مجلد التطبيق.\n\nالخطأ: {e}")
    st.stop()

col_up, col_opt = st.columns([2, 1])
with col_up:
    uploaded_cv = st.file_uploader("ارفع ملف الـ CV هنا (PDF أو TXT)", type=["pdf", "txt"])
with col_opt:
    top_n_jobs = st.slider("عدد الوظائف المقترحة", min_value=3, max_value=10, value=5)

cv_text_input = ""
if uploaded_cv is not None:
    cv_text_input = extract_text_from_file(uploaded_cv)
else:
    with st.expander("أو الصق نص الـ CV يدوياً للتجربة السريعة"):
        cv_text_input = st.text_area("نص السيرة الذاتية (بالإنجليزية للحصول على أدق مطابقة مع O*NET)", height=150)

if cv_text_input.strip():
    if st.button("🚀 ابدأ التحليل وتحديد المسار المهني", type="primary"):
        with st.spinner("جاري تحليل الـ CV ومطابقته مع 1000+ وظيفة..."):
            matches = analyze_cv(cv_text_input, profiles_df, occ_vectorizer, occ_matrix, top_n=top_n_jobs)

        st.divider()
        st.subheader("🎯 أنسب الوظائف لمهاراتك الحالية")

        for i, match in enumerate(matches, start=1):
            with st.container():
                st.markdown(f"""
                <div class="glass-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h3 style="margin:0; color:#60a5fa;">#{i} {match['title']} <span style="font-size:0.8rem; color:#94a3b8;">({match['code']})</span></h3>
                        <span style="background:linear-gradient(90deg,#2563eb,#dc2626); padding:5px 14px; border-radius:20px; font-weight:bold;">
                            توافق: {match['match_score']}%
                        </span>
                    </div>
                    <p style="color:#cbd5e1; margin-top:10px; font-size:0.95rem;">{match['description']}</p>
                </div>
                """, unsafe_allow_html=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**✅ مهارات وأدوات متوفرة في الـ CV:**")
                    if match["matched_skills"]:
                        badges = "".join(f'<span class="skill-badge-have">{s}</span>' for s in match["matched_skills"])
                        st.markdown(badges, unsafe_allow_html=True)
                    else:
                        st.caption("تمت المطابقة بناءً على السياق العام للخبرات والتعليم.")

                with c2:
                    st.markdown("**⚠️ مهارات وأدوات مقترح إضافتها (Skill Gap):**")
                    if match["missing_skills"]:
                        badges = "".join(f'<span class="skill-badge-miss">{s}</span>' for s in match["missing_skills"][:8])
                        st.markdown(badges, unsafe_allow_html=True)
                    else:
                        st.success("لديك تغطية ممتازة لأهم متطلبات هذه الوظيفة!")

                # ترشيح الكورسات بناءً على الفجوة المهارية
                with st.expander(f"📚 كورسات Coursera المقترحة لوظيفة ({match['title']})"):
                    rec_courses = recommend_courses(
                        match["missing_skills"][:6],
                        match["title"],
                        courses_df,
                        course_vectorizer,
                        course_matrix,
                        top_k=3
                    )
                    for _, course in rec_courses.iterrows():
                        st.markdown(
                            f"- **[{course['course_title']}]({course['course_url']})** — *{course['course_organization']}* "
                            f"| ⭐ {course['course_rating']} | المستوى: `{course['course_difficulty']}`"
                        )
                st.write("")
