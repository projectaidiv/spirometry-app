"""الموقع الرئيسي — شغّله بالأمر:  streamlit run app.py

تصميم الصفحة: هيدر كبير + تبويبات في الأعلى (بدون قائمة جانبية) + لوحة نتائج.
"""
import json
import random
from pathlib import Path

import streamlit as st

from config import FVC_PCT_CUTOFF, QUIZ_LENGTH, RATIO_CUTOFF
from explain import PATTERNS, build_explanation
from plots import flow_volume_figure
from quiz_data import QUESTIONS
from spiro_core import build_inputs, load_model, model_exists, predict, rule_pattern, validate

st.set_page_config(
    page_title="Spirometry Pattern Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ====================== الشكل (CSS) ======================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, label, p, h1, h2, h3, h4, li, span, div {
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif;
}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { direction: rtl; text-align: right; max-width: 1150px; padding-top: 1.2rem; }
input, [data-baseweb="input"] input { direction: ltr; text-align: left; }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 1.02rem; padding: .6rem 1.1rem; }

.hero {
    background: linear-gradient(120deg, #0F766E 0%, #0E7490 55%, #1D4ED8 100%);
    color: #fff; border-radius: 22px; padding: 1.7rem 2rem; margin-bottom: 1rem;
    position: relative; overflow: hidden;
}
.hero:after {
    content: "🫁"; position: absolute; left: 1.2rem; bottom: -1.2rem; font-size: 7.5rem; opacity: .16;
}
.hero h1 { margin: 0 0 .3rem 0; font-size: 1.95rem; color: #fff; }
.hero p { margin: 0; opacity: .92; font-size: 1.02rem; }
.hero .chips { margin-top: .8rem; }
.chip {
    display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
    border-radius: 999px; padding: .15rem .8rem; margin-left: .4rem; font-size: .85rem;
}
.notice {
    background: #FEF3C7; border: 1px solid #FCD34D; color: #78350F; border-radius: 12px;
    padding: .6rem 1rem; font-size: .93rem; margin-bottom: 1rem;
}
.card {
    background: #fff; border: 1px solid #E2E8F0; border-radius: 18px; padding: 1.1rem 1.3rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, .05); margin-bottom: 1rem;
}
.card h3 { margin-top: 0; font-size: 1.12rem; color: #0F172A; }
.verdict { display: flex; align-items: center; gap: 1.2rem; border-radius: 18px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; }
.verdict .ring {
    width: 112px; height: 112px; border-radius: 50%; flex: none; display: flex;
    align-items: center; justify-content: center;
}
.verdict .ring > div {
    width: 84px; height: 84px; border-radius: 50%; background: #fff; display: flex;
    align-items: center; justify-content: center; font-weight: 700; font-size: 1.35rem; color: #0F172A;
}
.verdict .small { font-size: .85rem; opacity: .75; }
.verdict .big { font-size: 1.7rem; font-weight: 700; line-height: 1.25; }
.pbar { margin: .45rem 0; }
.pbar .row { display: flex; justify-content: space-between; font-size: .92rem; margin-bottom: .15rem; }
.pbar .track { background: #E2E8F0; border-radius: 999px; height: 12px; overflow: hidden; direction: ltr; }
.pbar .fill { height: 100%; border-radius: 999px; }
.qcard {
    background: linear-gradient(180deg, #F0FDFA 0%, #fff 100%); border: 1px solid #99F6E4;
    border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: .8rem;
}
.qcard .topic { font-size: .8rem; color: #0F766E; font-weight: 600; }
.qcard .text { font-size: 1.25rem; font-weight: 600; color: #0F172A; margin-top: .2rem; }
.opt { border-radius: 12px; padding: .65rem 1rem; margin: .4rem 0; border: 1px solid #E2E8F0; background: #fff; }
.opt.ok { background: #DCFCE7; border-color: #16A34A; font-weight: 600; }
.opt.bad { background: #FEE2E2; border-color: #DC2626; }
.why { background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 12px; padding: .7rem 1rem; margin: .6rem 0; }
.score-big { font-size: 3rem; font-weight: 700; color: #0F766E; text-align: center; }
div.stButton > button { border-radius: 12px; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)

DISCLAIMER = (
    "⚠️ أداة تعليمية فقط: الأرقام تجريبية، والنتيجة <b>مش تشخيص طبي</b> ومش بيانات مرضى حقيقية، "
    "ولا تغني عن الطبيب المختص."
)

st.markdown(
    """
<div class="hero">
  <h1>🫁 مصنّف أنماط الـ Spirometry</h1>
  <p>أدخل أرقام اختبار وظائف التنفس، والموديل يقولك النمط (طبيعي / انسدادي / تقييدي) مع شرح يوضح السبب. وبعدها اختبر نفسك في كويز سريع.</p>
  <div class="chips"><span class="chip">Machine Learning</span><span class="chip">Python</span><span class="chip">Educational</span></div>
</div>
""",
    unsafe_allow_html=True,
)
st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)


# ====================== أدوات مساعدة ======================
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


def prob_bars(probs: dict) -> str:
    html = ""
    for key, p in probs.items():
        info = PATTERNS[key]
        html += (
            f'<div class="pbar"><div class="row"><span>{info["name"]} ({info["en"]})</span>'
            f"<b>{p * 100:.1f}%</b></div>"
            f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;background:{info["color"]}"></div></div></div>'
        )
    return html


EXAMPLES = {
    "normal": dict(sex="ذكر", age=25, height=175, fev1=4.40, fvc=5.30),
    "obstructive": dict(sex="ذكر", age=62, height=170, fev1=1.75, fvc=3.90),
    "restrictive": dict(sex="أنثى", age=45, height=160, fev1=1.60, fvc=1.90),
}


def load_example(name):
    st.session_state.update(EXAMPLES[name])
    st.session_state.pop("result", None)


for k, v in EXAMPLES["normal"].items():
    st.session_state.setdefault(k, v)


# ====================== تبويب المصنّف ======================
def classifier_tab():
    if not model_exists():
        st.error("ملف الموديل غير موجود. شغّل الأمر: python train_model.py")
        return

    left, right = st.columns([1, 1.25], gap="large")

    with left:
        st.markdown("#### 📝 المدخلات")
        st.caption("جرّب مثال جاهز:")
        c1, c2, c3 = st.columns(3)
        c1.button("🟢 طبيعي", on_click=load_example, args=("normal",), use_container_width=True)
        c2.button("🟠 انسدادي", on_click=load_example, args=("obstructive",), use_container_width=True)
        c3.button("🟣 تقييدي", on_click=load_example, args=("restrictive",), use_container_width=True)

        st.radio("الجنس", ["ذكر", "أنثى"], horizontal=True, key="sex")
        a, b = st.columns(2)
        a.number_input("العمر (سنة)", 18, 90, step=1, key="age")
        b.number_input("الطول (سم)", 140, 210, step=1, key="height")
        a, b = st.columns(2)
        a.number_input("FEV1 (لتر)", 0.2, 8.0, step=0.05, format="%.2f", key="fev1")
        b.number_input("FVC (لتر)", 0.3, 9.0, step=0.05, format="%.2f", key="fvc")

        fev1, fvc = st.session_state.fev1, st.session_state.fvc
        if fvc > 0:
            st.info(f"النسبة FEV1/FVC بتتحسب أوتوماتيك = **{fev1 / fvc:.2f}**")

        if st.button("🔍 صنّف النمط", type="primary", use_container_width=True):
            err = validate(fev1, fvc)
            if err:
                st.session_state.pop("result", None)
                st.error("الـ FEV1 لازم يكون أقل من أو يساوي الـ FVC. راجع الأرقام.")
            else:
                d = build_inputs(st.session_state.sex == "ذكر", st.session_state.age,
                                 st.session_state.height, fev1, fvc)
                st.session_state["result"] = (d, predict(get_model(), d))

    with right:
        res = st.session_state.get("result")
        if not res:
            st.markdown(
                '<div class="card"><h3>👈 ابدأ من هنا</h3>'
                "اكتب الأرقام أو اختار مثال جاهز، وبعدين اضغط <b>صنّف النمط</b>. "
                "هتلاقي هنا النتيجة ونسبة الثقة وشرح السبب ورسمة توضيحية.</div>",
                unsafe_allow_html=True,
            )
            return

        d, out = res
        top, conf = out["top"], out["confidence"]
        info = PATTERNS[top]
        rule = rule_pattern(d["ratio"], d["fvc_pct"])

        st.markdown(
            f"""
<div class="verdict" style="background:{info['soft']};border:1px solid {info['color']}55">
  <div class="ring" style="background:conic-gradient({info['color']} {conf * 360:.0f}deg, #fff 0)"><div>{int(conf * 100)}%</div></div>
  <div>
    <div class="small">النمط الأقرب (نسبة ثقة الموديل)</div>
    <div class="big" style="color:{info['color']}">{info['name']}</div>
    <div class="small">{info['en']}</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(f"FEV1/FVC (الحد {RATIO_CUTOFF:.2f})", f"{d['ratio']:.2f}")
        m2.metric("FEV1 % متوقع", f"{d['fev1_pct']:.0f}%")
        m3.metric(f"FVC % متوقع (الحد {FVC_PCT_CUTOFF}%)", f"{d['fvc_pct']:.0f}%")

        st.markdown('<div class="card"><h3>📊 احتمال كل نمط</h3>' + prob_bars(out["probs"]) + "</div>",
                    unsafe_allow_html=True)

    # --- تحت العمودين: الشرح والرسمة ---
    if not res:
        return
    e1, e2 = st.columns([1.2, 1], gap="large")
    with e1:
        with st.container(border=True):
            st.markdown("#### 💡 ليه اختار النموذج ده؟")
            for line in build_explanation(d, top, conf, rule):
                st.markdown(f"- {line}")
            st.markdown(f"**معلومة:** {info['about']}")
            if info["examples"] != "—":
                st.markdown(f"**أمثلة على الأسباب:** {info['examples']}")
        st.caption(
            f"القيم المتوقعة المستخدمة (تقريبية): FEV1 ≈ {d['fev1_pred']:.2f} لتر، FVC ≈ {d['fvc_pred']:.2f} لتر "
            "حسب العمر والطول والجنس."
        )
    with e2:
        st.pyplot(flow_volume_figure(d, top, info["color"]), clear_figure=True)
        st.caption("رسمة توضيحية بتتولّد من الأرقام، مش قياس حقيقي.")
    st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)


# ====================== تبويب الكويز ======================
def new_quiz():
    order = random.sample(range(len(QUESTIONS)), min(QUIZ_LENGTH, len(QUESTIONS)))
    st.session_state.quiz = {"order": order, "i": 0, "score": 0, "picked": None, "wrong": [], "perm": None}


def current_perm(quiz):
    if quiz["perm"] is None:
        perm = list(range(4))
        random.shuffle(perm)
        quiz["perm"] = perm
    return quiz["perm"]


def pick(display_idx):
    quiz = st.session_state.quiz
    q = QUESTIONS[quiz["order"][quiz["i"]]]
    orig = quiz["perm"][display_idx]
    quiz["picked"] = display_idx
    if orig == q["answer"]:
        quiz["score"] += 1
    else:
        quiz["wrong"].append(quiz["order"][quiz["i"]])


def next_question():
    quiz = st.session_state.quiz
    quiz["i"] += 1
    quiz["picked"] = None
    quiz["perm"] = None


def quiz_tab():
    if "quiz" not in st.session_state:
        new_quiz()
    quiz = st.session_state.quiz
    total = len(quiz["order"])

    # ----- شاشة النتيجة -----
    if quiz["i"] >= total:
        score = quiz["score"]
        st.markdown(f'<div class="card"><div class="score-big">{score} / {total}</div></div>', unsafe_allow_html=True)
        if score >= total * 0.8:
            st.success("ممتاز! مستواك قوي في الأساسيات 🎉")
        elif score >= total * 0.5:
            st.info("كويس! راجع الأسئلة اللي غلطت فيها تحت وجرّب تاني.")
        else:
            st.warning("محتاج مراجعة بسيطة، شوف الشرح تحت وجرّب جولة جديدة.")
        if quiz["wrong"]:
            st.markdown("##### 📚 مراجعة الأسئلة اللي غلطت فيها")
            for qi in quiz["wrong"]:
                q = QUESTIONS[qi]
                st.markdown(
                    f'<div class="card"><b>{q["q"]}</b><br>✅ الإجابة الصح: {q["options"][q["answer"]]}'
                    f'<div class="why">💡 {q["why"]}</div></div>',
                    unsafe_allow_html=True,
                )
        st.button("🔄 جولة جديدة", on_click=new_quiz, type="primary")
        return

    # ----- سؤال -----
    q = QUESTIONS[quiz["order"][quiz["i"]]]
    perm = current_perm(quiz)
    st.progress(quiz["i"] / total, text=f"السؤال {quiz['i'] + 1} من {total}  |  النقاط: {quiz['score']}")
    st.markdown(
        f'<div class="qcard"><div class="topic">{q["topic"]}</div><div class="text">{q["q"]}</div></div>',
        unsafe_allow_html=True,
    )

    picked = quiz["picked"]
    if picked is None:
        for di, orig in enumerate(perm):
            st.button(q["options"][orig], key=f"opt_{quiz['i']}_{di}", on_click=pick, args=(di,),
                      use_container_width=True)
    else:
        for di, orig in enumerate(perm):
            cls = "ok" if orig == q["answer"] else ("bad" if di == picked else "")
            mark = "✅ " if orig == q["answer"] else ("❌ " if di == picked else "")
            st.markdown(f'<div class="opt {cls}">{mark}{q["options"][orig]}</div>', unsafe_allow_html=True)
        if perm[picked] == q["answer"]:
            st.success("إجابة صحيحة! 🎯")
        else:
            st.error("إجابة غير صحيحة")
        st.markdown(f'<div class="why">💡 <b>السبب العلمي:</b> {q["why"]}</div>', unsafe_allow_html=True)
        label = "السؤال التالي ⬅️" if quiz["i"] + 1 < total else "شوف النتيجة 🏁"
        st.button(label, on_click=next_question, type="primary")


# ====================== تبويب عن المشروع ======================
def about_tab():
    try:
        res = json.loads((Path(__file__).parent / "model" / "results.json").read_text(encoding="utf-8"))
    except Exception:
        res = None

    st.markdown("### ℹ️ عن المشروع")
    st.write(
        "مشروع تعليمي بيساعد الطلبة يفهموا إزاي أرقام الـ Spirometry (FEV1 و FVC والنسبة بينهم) "
        "بتتحوّل لنمط تنفسي، وبيشرح السبب بدل ما يعرض نتيجة مجرّدة."
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### ⚙️ إزاي بيشتغل؟")
        st.markdown(
            "1. بتدخل العمر والطول والجنس وقيم FEV1 و FVC.\n"
            "2. الموقع بيحسب النسبة FEV1/FVC والـ % من القيمة المتوقعة.\n"
            "3. موديل Random Forest بيحسب احتمال كل نمط.\n"
            "4. بنقارن نتيجته بقاعدة الكتاب ونعرض شرح مرتبط بأرقامك."
        )
        st.markdown("#### 🧪 البيانات")
        st.write(
            "الداتا **تجريبية (Synthetic)** اتولّدت بالكود على أساس معايير ATS/ERS و GOLD المبسطة "
            "(3,600 حالة متساوية بين الأنماط الثلاثة). مفيش أي بيانات مرضى حقيقية."
        )
    with c2:
        st.markdown("#### 🤖 الموديل")
        st.write("Random Forest Classifier من مكتبة scikit-learn، بيستخدم 6 مدخلات: النسبة، FEV1%، FVC%، العمر، الطول، الجنس.")
        if res:
            st.markdown("#### 📈 أداء الموديل (على داتا اختبار منفصلة)")
            st.metric("Test Accuracy", f"{res['test_accuracy'] * 100:.1f}%")
            st.caption(
                "الرقم عالي لأن الداتا تجريبية ومبنية على نفس القواعد. "
                "ده مش دليل إن الموديل هيبقى بنفس الدقة على مرضى حقيقيين."
            )

    st.markdown("#### 🚧 حدود المشروع")
    st.markdown(
        "- أداة تعليمية، مش تشخيص طبي.\n"
        "- 3 أنماط فقط، ومفيش نمط مختلط (Mixed).\n"
        "- القيم المتوقعة معادلات تقريبية مش مرجع طبي معتمد.\n"
        "- الاختبار الحقيقي بيحتاج مقارنة قبل وبعد موسّع الشعب وتفسير من طبيب."
    )
    st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)


tab1, tab2, tab3 = st.tabs(["🫁 مصنّف النمط", "🧠 كويز سريع", "ℹ️ عن المشروع"])
with tab1:
    classifier_tab()
with tab2:
    quiz_tab()
with tab3:
    about_tab()
