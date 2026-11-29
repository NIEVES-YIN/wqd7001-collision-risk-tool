"""Collision Severity Risk Tool (WQD7001 GA2, Group 14).

Run locally:   streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from risk_model import RiskModel

st.set_page_config(page_title="Collision Severity Risk Tool", page_icon="🚦", layout="wide")

GREEN, RED, GREY = "#00703c", "#c8102e", "#9aa5a0"


@st.cache_resource
def load():
    return RiskModel()


m = load()
meta, opts, base = m.meta, m.meta["options"], m.meta["base_rate"]

PRESETS = {
    "Rural road at night, motorcyclist": dict(speed_limit=60, road_type="Single carriageway", urban_or_rural_area="Rural",
        first_road_class="A", junction_detail="Not at junction", light_conditions="Dark - no lighting",
        weather_conditions="Fine", road_surface_conditions="Wet or damp", hour=22, day_of_week="Sat",
        number_of_vehicles=1, driver_age_band="25-69", vehicles=["Motorcycle"], pedestrian_involved=False),
    "Urban 20 mph, pedestrian": dict(speed_limit=20, road_type="Single carriageway", urban_or_rural_area="Urban",
        first_road_class="Unclassified", junction_detail="T or staggered", light_conditions="Daylight",
        weather_conditions="Fine", road_surface_conditions="Dry", hour=8, day_of_week="Tue",
        number_of_vehicles=1, driver_age_band="25-69", vehicles=["Car"], pedestrian_involved=True),
    "Motorway, two cars, daytime": dict(speed_limit=70, road_type="Dual carriageway", urban_or_rural_area="Rural",
        first_road_class="Motorway", junction_detail="Not at junction", light_conditions="Daylight",
        weather_conditions="Fine", road_surface_conditions="Dry", hour=13, day_of_week="Wed",
        number_of_vehicles=2, driver_age_band="25-69", vehicles=["Car"], pedestrian_involved=False),
}
VEHICLES = {"Car": "has_car", "Motorcycle": "has_motorcycle", "Pedal cycle": "has_pedal_cycle", "E-scooter": "has_e_scooter",
            "Bus or coach": "has_bus", "Van": "has_van", "Lorry (HGV)": "has_hgv"}

if "speed_limit" not in st.session_state:
    st.session_state.update(PRESETS["Rural road at night, motorcyclist"])


def choices(col, drop_unknown=True):
    return [o for o in opts[col] if not (drop_unknown and o == "Unknown")]


# ---------- header ----------
st.title("How likely is a collision here to be fatal or serious?")
st.write("Describe the road, the time, the conditions and who is involved. The tool uses the group's best model "
         "(XGBoost, trained on Great Britain's 2025 STATS19 data) to place the situation in a risk group "
         "and explain what drives it.")

cols = st.columns(len(PRESETS))
for c, (name, values) in zip(cols, PRESETS.items()):
    if c.button(name, width="stretch"):
        st.session_state.update(values)
        st.rerun()

left, right = st.columns([1.15, 1], gap="large")

# ---------- inputs ----------
with left:
    st.subheader("Road")
    a, b = st.columns(2)
    a.selectbox("Speed limit (mph)", [20, 30, 40, 50, 60, 70], key="speed_limit")
    b.selectbox("Road type", choices("road_type"), key="road_type")
    a.selectbox("Area", choices("urban_or_rural_area"), key="urban_or_rural_area")
    b.selectbox("Road class", choices("first_road_class"), key="first_road_class")
    a.selectbox("Junction", choices("junction_detail"), key="junction_detail")
    b.selectbox("Pedestrian crossing nearby", choices("pedestrian_crossing"), key="pedestrian_crossing",
                index=0)

    st.subheader("Time and conditions")
    a, b = st.columns(2)
    a.slider("Hour of day", 0, 23, key="hour")
    b.selectbox("Day of week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], key="day_of_week")
    a.selectbox("Light", choices("light_conditions"), key="light_conditions")
    b.selectbox("Weather", choices("weather_conditions"), key="weather_conditions")
    a.selectbox("Road surface", choices("road_surface_conditions"), key="road_surface_conditions")
    b.selectbox("Hazard on the road", choices("carriageway_hazards"), key="carriageway_hazards", index=0)

    st.subheader("Who is involved")
    st.multiselect("Vehicles involved", list(VEHICLES), key="vehicles")
    a, b = st.columns(2)
    a.number_input("Number of vehicles", 1, 10, key="number_of_vehicles")
    b.selectbox("Youngest driver's age", ["Under 25", "25-69", "70+"], key="driver_age_band")
    a.checkbox("A pedestrian is involved", key="pedestrian_involved")
    b.checkbox("Any driver is aged 70 or over", key="older_driver")

ss = st.session_state
inp = {k: ss[k] for k in ["speed_limit", "road_type", "urban_or_rural_area", "first_road_class", "junction_detail",
                          "pedestrian_crossing", "hour", "day_of_week", "light_conditions", "weather_conditions",
                          "road_surface_conditions", "carriageway_hazards", "number_of_vehicles", "driver_age_band"]}
inp.update({col: int(name in ss["vehicles"]) for name, col in VEHICLES.items()})
inp["pedestrian_involved"] = int(ss["pedestrian_involved"])
inp["older_driver"] = int(ss.get("older_driver", False))

row = m.build_row(inp)
r = m.predict(row)
contrib, _ = m.explain(row)

# ---------- result ----------
with right:
    g = r["group"]
    level = "Higher risk" if g >= 9 else "Lower risk" if g <= 3 else "Moderate risk"
    st.subheader("Result")
    k1, k2 = st.columns(2)
    k1.metric("Risk group", f"{g} of 10", help="1 = the safest 10% of 2025 test collisions, 10 = the riskiest 10%")
    k2.metric("KSI rate in this group", f"{r['group_ksi']*100:.0f}%",
              delta=f"{(r['group_ksi']-base)*100:+.0f} points vs the 26% average", delta_color="inverse")
    if r["flagged"]:
        st.error(f"**{level}.** Above the model's alert threshold: it would flag this collision as likely fatal or serious.")
    else:
        st.success(f"**{level}.** Below the model's alert threshold: it would not flag this collision.")

    dec = pd.DataFrame({"group": range(1, 11), "ksi": [v * 100 for v in meta["decile_ksi"]]})
    dec["this"] = dec["group"].eq(g).map({True: "This situation", False: "Other groups"})
    bars = alt.Chart(dec).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("group:O", title="Risk group (1 = lowest, 10 = highest)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("ksi:Q", title="KSI rate (%)"),
        color=alt.Color("this:N", scale=alt.Scale(domain=["This situation", "Other groups"], range=[GREEN, GREY]),
                        legend=None),
        tooltip=[alt.Tooltip("group:O", title="Risk group"), alt.Tooltip("ksi:Q", title="KSI rate %", format=".1f")])
    avg = alt.Chart(pd.DataFrame({"y": [base * 100]})).mark_rule(color=RED, strokeDash=[4, 3]).encode(y="y:Q")
    st.altair_chart((bars + avg).properties(height=230), width="stretch")
    st.caption("Bars: actual KSI rate of each risk group in the test data. Red dashed line: 2025 average (26%). Each group holds 10% of the 20,305 test collisions.")

    st.subheader("What drives this estimate")
    top = contrib.head(8)
    why = pd.DataFrame({"factor": [m.describe(f, row) for f in top.index], "push": top.values})
    why["direction"] = why["push"].map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
    chart = alt.Chart(why).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("push:Q", title="Push on the risk score (log-odds, SHAP)", axis=alt.Axis(tickCount=5)),
        y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=13)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RED, GREEN]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["factor", alt.Tooltip("push:Q", format="+.3f"), "direction"])
    st.altair_chart(chart.properties(height=40 * len(why)), width="stretch")
    st.caption("Compared with an average 2025 collision. These are exact SHAP values from the XGBoost model.")

# ---------- notes ----------
mt = meta["metrics"]
with st.expander("About the model and how to use it responsibly"):
    st.markdown(f"""
- **Model:** XGBoost with class weights, trained on {meta['n_train']:,} collisions (80% of 2025) and tested on {meta['n_test']:,} unseen ones.
  Test PR-AUC {mt['pr_auc']:.3f} (guessing: {base:.3f}), ROC-AUC {mt['roc_auc']:.3f}. At its alert threshold it finds
  {mt['recall']*100:.0f}% of KSI collisions and {mt['fatal_recall']*100:.0f}% of fatal ones; {mt['precision']*100:.0f}% of the collisions it flags are KSI.
- **Why a risk group, not a percentage:** class weights make the raw score higher than the true chance, so the tool reports
  the group and that group's real KSI rate in the test data.
- **Inputs not shown** (such as month or junction control) are set to their most common 2025 value.
- It estimates severity **if** a collision happens; it does not predict how often collisions happen.
- Use it to compare and prioritise road conditions, **not** to judge places, communities or drivers. Unreported collisions are not in the data.
- Source: Department for Transport, Road Safety Data 2025. WQD7001 GA2, Group 14.
""")
