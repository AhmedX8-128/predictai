import os

import pandas as pd
import requests
import streamlit as st


st.set_page_config(page_title="PREDICT AI", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"]{max-width:1190px;padding:2.6rem 2rem;}
header[data-testid="stHeader"]{background:transparent;height:2rem;}
[data-testid="stMetric"], [data-testid="stForm"]{
 background:white;border:1px solid #dfe6ef;border-radius:14px;padding:16px 20px;}
[data-testid="stMetricValue"]{font-weight:620;letter-spacing:-1px}
.brand{letter-spacing:2.4px;font-size:14px;font-weight:750;color:#087969;padding-top:9px;}
h1{font-size:2rem!important;letter-spacing:-.8px;}
h3{font-size:1.15rem!important;}
</style>
""", unsafe_allow_html=True)
brand, switch = st.columns([4, 1])
brand.markdown('<div class="brand">◈ &nbsp; PREDICT AI</div>', unsafe_allow_html=True)
ar = switch.segmented_control("Language", ["EN", "عربي"], default="EN",
                              label_visibility="collapsed") == "عربي"
if ar:
    st.markdown("""<style>
    [data-testid="stMarkdownContainer"],h1,h2,h3,[data-testid="stCaptionContainer"]{
        direction:rtl;text-align:right;letter-spacing:normal!important}
    .brand{direction:ltr;text-align:left}
    </style>""", unsafe_allow_html=True)


def t(en, arabic):
    return arabic if ar else en


API = os.getenv("PREDICTAI_API_URL", "http://127.0.0.1:8101").rstrip("/")
st.title(t("Machine condition monitor", "متابعة حالة الماكينات"))
st.caption(t("AI4I 2020  /  Synthetic readings   •   Random forest   •   Current operating conditions",
             "بيانات اصطناعية من AI4I 2020  •  تقييم ظروف التشغيل الحالية"))


def fetch(path, **params):
    try:
        res = requests.get(API + path, params=params, timeout=5)
        res.raise_for_status()
        return res.json()
    except requests.RequestException:
        st.error(t("Could not load readings. Check the API.", "تعذر تحميل القراءات. تحقق من الخدمة."))
        return []


overview = st.container()
left, right = st.columns([1, 1.18], gap="large")
with left:
    st.subheader(t("New reading", "قراءة جديدة"))
    preset = st.radio(t("Example", "مثال"), ["M-002", "M-001"], horizontal=True)
    high = preset == "M-002"
    with st.form("reading" + preset):
        a, b = st.columns(2)
        machine = a.text_input(t("Machine ID", "معرّف الماكينة"), preset).strip()
        product = b.selectbox(t("Product type", "نوع المنتج"), ["L", "M", "H"], index=0 if high else 1)
        air = a.number_input(t("Air (K)", "حرارة الهواء (كلفن)"), 0.1, value=303.8 if high else 298.1, step=0.1)
        process = b.number_input(t("Process (K)", "حرارة التشغيل (كلفن)"), 0.1, value=313.1 if high else 308.6, step=0.1)
        speed = a.number_input(t("Speed (rpm)", "السرعة (لفة/دقيقة)"), 0, value=1256 if high else 1551)
        torque = b.number_input(t("Torque (Nm)", "العزم (نيوتن متر)"), 0.0, value=58.7 if high else 42.8, step=0.1)
        wear = st.number_input(t("Tool wear (min)", "مدة الاستخدام (دقيقة)"), 0, value=213 if high else 0)
        submit = st.form_submit_button(t("Assess & save", "تقييم وحفظ"), type="primary", width="stretch")
    if submit:
        payload = dict(machine_id=machine, product_type=product, air_temperature_k=air,
                       process_temperature_k=process, rotational_speed_rpm=speed,
                       torque_nm=torque, tool_wear_min=wear)
        try:
            response = requests.post(API + "/predict", json=payload, timeout=8)
            response.raise_for_status()
            st.session_state.selected = machine
        except requests.RequestException:
            st.error(t("Check the ID, values and API. Verify history before retrying.",
                       "راجع المعرّف والقيم والخدمة، وتحقق من السجل قبل إعادة المحاولة."))

machines = fetch("/machines")
with overview:
    x, y, z = st.columns(3)
    x.metric(t("Machines", "الماكينات"), len(machines))
    y.metric(t("Latest readings in alert", "ماكينات في حالة تنبيه"), sum(m["alert"] for m in machines))
    z.metric(t("Within threshold", "ضمن العتبة"), sum(not m["alert"] for m in machines))
with right:
    st.subheader(t("Reading history", "سجل القراءات"))
    if not machines:
        st.info(t("Save the M-002 example to see its score here.", "احفظ مثال M-002 لعرض النتيجة هنا."))
    else:
        from urllib.parse import quote

        ids = [m["machine_id"] for m in machines]
        if st.session_state.get("selected") not in ids:
            st.session_state.selected = ids[0]
        selected = st.selectbox(t("Machine", "الماكينة"), ids, key="selected")
        rows = fetch("/machines/" + quote(selected, safe="") + "/readings", limit=10)
        if rows:
            last = rows[0]
            score, limit = last["failure_probability"], last["alert_threshold"]
            status = t("Alert", "تنبيه") if last["alert"] else t("Within threshold", "ضمن العتبة")
            (st.warning if last["alert"] else st.success)(
                f"{status}  ·  {score:.0%}  /  {t('Threshold', 'العتبة')} {limit:.0%}")
            chart = pd.DataFrame(rows[::-1])
            s, l = t("Score", "الدرجة"), t("Threshold", "العتبة")
            chart[s] = chart.failure_probability * 100
            chart[l] = chart.alert_threshold * 100
            if len(chart) > 1:
                chart["reading"] = "#" + chart.id.astype(str).str.zfill(4)
                st.line_chart(chart, x="reading", y=[s, l], height=180,
                              color=["#087969", "#dc823d"], x_label=t("Reading", "القراءة"), y_label="%")
            st.dataframe([{t("Reading", "القراءة"): r["id"], "UTC": r["recorded_at_utc"],
                           s: f"{r['failure_probability']:.0%}"} for r in rows], hide_index=True, height=180)
    st.caption(t("The score describes this reading. It has no forecast horizon.",
                 "الدرجة تصف القراءة الحالية ولا تحدد موعد عطل مستقبلي."))
st.subheader(t("Latest reading per machine", "آخر قراءة لكل ماكينة"))
st.button(t("Refresh", "تحديث"))
if machines:
    st.dataframe([{t("Machine", "الماكينة"): m["machine_id"], "UTC": m["recorded_at_utc"],
                   t("Score", "الدرجة"): f"{m['failure_probability']:.0%}",
                   t("Alert", "تنبيه"): bool(m["alert"])} for m in machines], hide_index=True)
