"""النصوص التعليمية: أسماء الأنماط + شرح "ليه النموذج اختار النمط ده؟" مبني على المدخلات."""
from config import FVC_PCT_CUTOFF, LOW_CONFIDENCE, RATIO_CUTOFF

PATTERNS = {
    "normal": {
        "name": "طبيعي",
        "en": "Normal",
        "color": "#15803D",
        "soft": "#DCFCE7",
        "about": "النسبة FEV1/FVC والـ FVC كلاهما في الحدود الطبيعية، يعني مفيش علامة انسداد ولا تقييد في الأرقام دي.",
        "examples": "—",
    },
    "obstructive": {
        "name": "نمط انسدادي",
        "en": "Obstructive Pattern",
        "color": "#C2410C",
        "soft": "#FFEDD5",
        "about": "الهواء بيطلع من الرئة ببطء بسبب ضيق أو انسداد في الشعب الهوائية، فالـ FEV1 بيقل أكتر من الـ FVC وبتنزل النسبة.",
        "examples": "COPD، الربو (Asthma)، توسع الشعب الهوائية (Bronchiectasis).",
    },
    "restrictive": {
        "name": "نمط تقييدي",
        "en": "Restrictive Pattern",
        "color": "#6D28D9",
        "soft": "#EDE9FE",
        "about": "الرئة مش بتتمدد كفاية (حجم الرئة أصغر)، فالـ FVC بيقل، لكن الهواء اللي بيطلع بيطلع بسرعة طبيعية فالنسبة بتبقى طبيعية أو عالية.",
        "examples": "التليف الرئوي (Pulmonary Fibrosis)، تشوهات القفص الصدري، ضعف العضلات التنفسية، السمنة المفرطة.",
    },
}


def obstruction_grade(fev1_pct: float) -> str:
    """درجات الشدة بتصنيف GOLD المبسط (على أساس FEV1 % من المتوقع)."""
    if fev1_pct >= 80:
        return "خفيف (Mild)"
    if fev1_pct >= 50:
        return "متوسط (Moderate)"
    if fev1_pct >= 30:
        return "شديد (Severe)"
    return "شديد جدًا (Very Severe)"


def restriction_grade(fvc_pct: float) -> str:
    """درجات مبسطة للنمط التقييدي على أساس FVC % من المتوقع."""
    if fvc_pct >= 70:
        return "خفيف (Mild)"
    if fvc_pct >= 50:
        return "متوسط (Moderate)"
    return "شديد (Severe)"


def build_explanation(d: dict, top: str, confidence: float, rule: str) -> list:
    """يرجع قايمة جمل (Markdown) بتشرح سبب النتيجة من الأرقام نفسها."""
    ratio, fvc_pct, fev1_pct = d["ratio"], d["fvc_pct"], d["fev1_pct"]
    lines = []

    # 1) النسبة
    if ratio < RATIO_CUTOFF:
        lines.append(
            f"**النسبة FEV1/FVC = {ratio:.2f}** وهي **أقل من {RATIO_CUTOFF:.2f}**، "
            "ودي أهم علامة على وجود انسداد في المجرى الهوائي."
        )
    else:
        lines.append(
            f"**النسبة FEV1/FVC = {ratio:.2f}** وهي **{RATIO_CUTOFF:.2f} أو أعلى**، "
            "يعني مفيش علامة انسداد من النسبة."
        )

    # 2) FVC
    if fvc_pct < FVC_PCT_CUTOFF:
        lines.append(
            f"**FVC = {fvc_pct:.0f}% من المتوقع** وهو **أقل من {FVC_PCT_CUTOFF}%**، "
            "وده بيخلّينا نشك إن حجم الرئة مقيّد."
        )
    else:
        lines.append(f"**FVC = {fvc_pct:.0f}% من المتوقع**، وده في الحدود الطبيعية (أعلى من أو يساوي {FVC_PCT_CUTOFF}%).")

    # 3) سبب الاختيار + الشدة
    if top == "obstructive":
        lines.append(
            "عشان كده الأقرب هو **النمط الانسدادي**. "
            f"وبما إن FEV1 = {fev1_pct:.0f}% من المتوقع، فدرجة الشدة التعليمية: **{obstruction_grade(fev1_pct)}**."
        )
        if fvc_pct < FVC_PCT_CUTOFF:
            lines.append(
                "⚠️ الـ FVC كمان منخفض مع النسبة المنخفضة، وده ممكن يكون انسداد شديد (Air trapping) "
                "أو نمط مختلط (Mixed). الأداة دي مش بتصنّف الأنماط المختلطة."
            )
    elif top == "restrictive":
        lines.append(
            "عشان كده الأقرب هو **النمط التقييدي**: النسبة طبيعية لكن الـ FVC منخفض. "
            f"الشدة التعليمية حسب FVC: **{restriction_grade(fvc_pct)}**."
        )
        lines.append(
            "في الواقع لازم نأكّد التقييد بقياس **TLC** (سعة الرئة الكلية) بجهاز Plethysmography، "
            "لأن الـ Spirometry لوحده بيدّي دليل مش تأكيد."
        )
    else:
        lines.append("عشان كده الأقرب هو **الطبيعي**: لا انسداد ولا تقييد ظاهر في الأرقام المدخلة.")

    # 4) مقارنة الموديل بالقاعدة
    if rule == top:
        lines.append(
            "✅ القاعدة المرجعية من الكتاب "
            f"(النسبة < {RATIO_CUTOFF:.2f} ← انسدادي، وإلا FVC < {FVC_PCT_CUTOFF}% ← تقييدي، وإلا طبيعي) "
            f"طلّعت **نفس النتيجة** ({PATTERNS[rule]['name']})."
        )
    else:
        lines.append(
            f"🔎 القاعدة المرجعية بتقول **{PATTERNS[rule]['name']}** لكن الموديل مال لـ **{PATTERNS[top]['name']}**. "
            "ده بيحصل غالبًا لما الأرقام قريبة من الحد الفاصل، فالموديل بيوزّن كل الأرقام مع بعض بدل حد واحد."
        )

    # 5) الثقة
    if confidence < LOW_CONFIDENCE:
        lines.append(
            f"⚠️ **الثقة {confidence * 100:.0f}% (حدّية)**: الأرقام قريبة من الحدود بين نمطين، "
            "فالنتيجة مش حاسمة. جرّب تتأكد من الأرقام المدخلة."
        )
    return lines
