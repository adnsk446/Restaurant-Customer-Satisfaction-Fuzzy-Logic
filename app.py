"""
app.py
------
Streamlit interface for "Restaurant Customer Satisfaction Using Fuzzy Logic".

All the fuzzy-logic machinery (membership functions, rules, inference,
sensitivity analysis, etc.) lives in fuzzy_system.py. This file only
contains the UI: sliders, buttons, results, charts and explanations.

Run with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import fuzzy_system as fs

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Restaurant Customer Satisfaction Using Fuzzy Logic",
    page_icon="🍽️",
    layout="centered",
)

st.title("🍽️ Restaurant Customer Satisfaction Using Fuzzy Logic")
st.caption(
    "A Mamdani Fuzzy Inference System that predicts overall customer "
    "satisfaction from seven restaurant experience ratings."
)

DEFAULTS = {
    "food_quality": 5,
    "service_quality": 5,
    "ambience": 5,
    "cleanliness": 5,
    "price_value": 5,
    "waiting_time": 5,
    "staff_friendliness": 5,
}

SLIDER_SPECS = [
    ("food_quality", "🍜 Food Quality", "Taste, freshness and quality of the food."),
    ("service_quality", "🧑‍🍳 Service Quality", "How well the order was taken and served."),
    ("ambience", "🎶 Ambience", "Atmosphere, décor and comfort of the restaurant."),
    ("cleanliness", "🧼 Cleanliness", "Hygiene of the tables, kitchen and restrooms."),
    ("price_value", "💰 Price / Value for Money", "Is the price fair for what you get?"),
    ("waiting_time", "⏱️ Waiting Time", "How long you waited. Lower is better!"),
    ("staff_friendliness", "🙂 Staff Friendliness", "Politeness and helpfulness of the staff."),
]

if "inputs" not in st.session_state:
    st.session_state.inputs = dict(DEFAULTS)
if "result" not in st.session_state:
    st.session_state.result = None

# --------------------------------------------------------------------------- #
# Input sliders
# --------------------------------------------------------------------------- #
st.subheader("Rate Your Experience (0 - 10)")

cols = st.columns(2)
for i, (key, label, help_text) in enumerate(SLIDER_SPECS):
    with cols[i % 2]:
        st.session_state.inputs[key] = st.slider(
            label, min_value=0, max_value=10,
            value=st.session_state.inputs[key], step=1,
            help=help_text, key=f"slider_{key}",
        )

btn_col1, btn_col2 = st.columns([3, 1])
with btn_col1:
    calculate_clicked = st.button("✨ Calculate Satisfaction", type="primary", use_container_width=True)
with btn_col2:
    reset_clicked = st.button("↺ Reset", use_container_width=True)

if reset_clicked:
    st.session_state.inputs = dict(DEFAULTS)
    st.session_state.result = None
    st.rerun()

if calculate_clicked:
    st.session_state.result = fs.run_inference(dict(st.session_state.inputs))

result = st.session_state.result

# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
if result is not None:
    st.divider()
    st.subheader("Customer Satisfaction Score")

    score_col, gauge_col = st.columns([1, 2])
    with score_col:
        st.markdown(f"### {result.score:.0f} / 100")
        st.markdown(f"**{result.category} Satisfaction**")

    with gauge_col:
        st.progress(min(max(result.score / 100, 0.0), 1.0))
        band_cols = st.columns(5)
        bands = ["Very Low\n0-20", "Low\n21-40", "Medium\n41-60", "High\n61-80", "Very High\n81-100"]
        for bc, band in zip(band_cols, bands):
            bc.caption(band)

    # --------------------------------------------------------------------- #
    # Analysis
    # --------------------------------------------------------------------- #
    st.subheader("📊 Analysis")

    inputs = st.session_state.inputs
    df = pd.DataFrame({
        "Category": [label for _, label, _ in SLIDER_SPECS],
        "Score": [inputs[key] for key, _, _ in SLIDER_SPECS],
    })
    st.dataframe(df, hide_index=True, use_container_width=True)

    positives, negatives = fs.analyze_contributions(inputs)
    pos_text = ", ".join(positives) if positives else "none"
    neg_text = ", ".join(negatives) if negatives else "none"
    st.markdown(
        f"**{pos_text}** {'are' if len(positives) > 1 else 'is'} strong "
        f"contributor{'s' if len(positives) > 1 else ''} to satisfaction, "
        f"while **{neg_text}** {'are' if len(negatives) > 1 else 'is'} "
        f"reducing the overall satisfaction the most."
    )

    # --------------------------------------------------------------------- #
    # Recommendations
    # --------------------------------------------------------------------- #
    st.subheader("💡 Recommendations")
    recs = fs.get_recommendations(inputs)
    if recs:
        for rec in recs:
            st.markdown(f"- {rec}")
    else:
        st.markdown("All aspects are rated well — keep up the good work!")

    # --------------------------------------------------------------------- #
    # View Fuzzy Analysis (expandable)
    # --------------------------------------------------------------------- #
    with st.expander("🔍 View Fuzzy Analysis (Fuzzification, Rules, Defuzzification)"):
        st.markdown("#### Input Membership Values")
        st.caption("How strongly each rating belongs to each linguistic term.")
        for key, label, _ in SLIDER_SPECS:
            degrees = result.input_memberships[key]
            display_map = fs.WAITING_LABEL_DISPLAY if fs.INPUT_VARIABLES[key]["reverse"] else fs.QUALITY_LABEL_DISPLAY
            deg_str = "  |  ".join(f"{display_map[l]} = {d:.2f}" for l, d in degrees.items())
            st.markdown(f"**{label} = {inputs[key]}** &nbsp;→&nbsp; {deg_str}")

        st.markdown("#### Activated Rules")
        st.caption("The strongest rules that fired for your inputs (firing strength = degree of truth).")
        fired = sorted(
            [(r, s) for r, s in result.rule_firing if s > 0.05],
            key=lambda rs: -rs[1],
        )[:10]
        if fired:
            for rule, strength in fired:
                st.markdown(f"- **{rule.text()}**  \n  Firing strength: `{strength:.2f}`")
        else:
            st.markdown("No rule fired strongly for this combination of inputs.")

        st.markdown("#### Defuzzification (Centroid Method)")
        fig = go.Figure()
        for label, mf in result.output_mfs.items():
            fig.add_trace(go.Scatter(
                x=fs.OUTPUT_UNIVERSE, y=mf, mode="lines",
                name=fs.OUTPUT_LABEL_DISPLAY[label],
                line=dict(dash="dot", width=1),
                opacity=0.5,
            ))
        fig.add_trace(go.Scatter(
            x=fs.OUTPUT_UNIVERSE, y=result.aggregated_output, mode="lines",
            name="Aggregated Output", fill="tozeroy", line=dict(width=2, color="#d62728"),
        ))
        fig.add_vline(x=result.score, line_dash="dash", line_color="black",
                       annotation_text=f"Centroid = {result.score:.1f}")
        fig.update_layout(
            xaxis_title="Satisfaction Score (0-100)", yaxis_title="Membership Degree",
            height=350, margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"The aggregated fuzzy output (red) is defuzzified into a single "
            f"crisp score of **{result.score:.2f}** using the centroid (center "
            f"of gravity) method."
        )
else:
    st.info("Set your ratings above and click **Calculate Satisfaction** to see the result.")

# --------------------------------------------------------------------------- #
# Membership Functions
# --------------------------------------------------------------------------- #
with st.expander("📈 Membership Functions"):
    st.caption("The Gaussian membership functions used by the live calculator.")
    var_choice = st.selectbox(
        "Choose a variable to view",
        options=list(fs.INPUT_VARIABLES.keys()) + ["satisfaction (output)"],
        format_func=lambda k: fs.INPUT_VARIABLES[k]["label"] if k in fs.INPUT_VARIABLES else "Satisfaction (Output)",
    )
    fig_mf = go.Figure()
    if var_choice == "satisfaction (output)":
        mf_set = fs.build_output_mf_set("gaussian")
        x = fs.OUTPUT_UNIVERSE
        display_map = fs.OUTPUT_LABEL_DISPLAY
    else:
        mf_set = fs.build_input_mf_set(var_choice, "gaussian")
        x = fs.INPUT_UNIVERSE
        display_map = fs.WAITING_LABEL_DISPLAY if fs.INPUT_VARIABLES[var_choice]["reverse"] else fs.QUALITY_LABEL_DISPLAY
    for label, mf in mf_set.items():
        fig_mf.add_trace(go.Scatter(x=x, y=mf, mode="lines", name=display_map[label]))
    fig_mf.update_layout(
        xaxis_title="Rating", yaxis_title="Membership Degree",
        height=350, margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_mf, use_container_width=True)

# --------------------------------------------------------------------------- #
# Sensitivity Analysis
# --------------------------------------------------------------------------- #
with st.expander("📉 Sensitivity Analysis"):
    st.caption(
        "See how changing ONE input (with all others held at your current "
        "ratings) affects the final satisfaction score."
    )
    sens_var = st.selectbox(
        "Vary this input from 0 to 10",
        options=list(fs.INPUT_VARIABLES.keys()),
        format_func=lambda k: fs.INPUT_VARIABLES[k]["label"],
        key="sens_var",
    )
    base_inputs = dict(st.session_state.inputs)
    x_vals, y_vals = fs.sensitivity_curve(base_inputs, sens_var, steps=21)
    fig_sens = go.Figure()
    fig_sens.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="lines+markers"))
    fig_sens.update_layout(
        xaxis_title=fs.INPUT_VARIABLES[sens_var]["label"],
        yaxis_title="Satisfaction Score",
        height=350, margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_sens, use_container_width=True)
    if fs.INPUT_VARIABLES[sens_var]["reverse"]:
        st.caption("Notice that satisfaction generally **decreases** as waiting time increases.")
    else:
        st.caption("Notice that satisfaction generally **increases** with this rating.")

# --------------------------------------------------------------------------- #
# Membership Function Comparison (Triangular vs Trapezoidal vs Gaussian)
# --------------------------------------------------------------------------- #
with st.expander("🧪 Membership Function Comparison (Triangular / Trapezoidal / Gaussian)"):
    st.markdown(
        "The original project notebook experimented with three different "
        "membership-function families. No ground-truth satisfaction dataset "
        "was available, so the families are compared here by their **shape "
        "and behaviour** rather than by accuracy metrics (no MAE/RMSE/"
        "correlation numbers are reported, since that would require real "
        "labelled data)."
    )
    cmp_var = st.selectbox(
        "Compare membership functions for",
        options=list(fs.INPUT_VARIABLES.keys()),
        format_func=lambda k: fs.INPUT_VARIABLES[k]["label"],
        key="cmp_var",
    )
    fig_cmp = go.Figure()
    colors = {"gaussian": "#1f77b4", "triangular": "#ff7f0e", "trapezoidal": "#2ca02c"}
    for mf_type in fs.MF_TYPES:
        mf_set = fs.build_input_mf_set(cmp_var, mf_type)
        display_map = fs.WAITING_LABEL_DISPLAY if fs.INPUT_VARIABLES[cmp_var]["reverse"] else fs.QUALITY_LABEL_DISPLAY
        for label, mf in mf_set.items():
            fig_cmp.add_trace(go.Scatter(
                x=fs.INPUT_UNIVERSE, y=mf, mode="lines",
                name=f"{display_map[label]} ({fs.MF_TYPE_DISPLAY[mf_type]})",
                line=dict(color=colors[mf_type]),
                legendgroup=mf_type,
            ))
    fig_cmp.update_layout(
        xaxis_title="Rating", yaxis_title="Membership Degree",
        height=420, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(font=dict(size=9)),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)
    st.markdown(
        """
**Shape and behaviour differences:**

- **Triangular** membership functions rise and fall linearly to a single peak.
  They are the simplest and cheapest to compute, but the sharp corners mean
  the degree of membership changes abruptly near the edges of each term.
- **Trapezoidal** functions have a flat top, so a *range* of ratings is
  treated as "fully" belonging to a term (e.g. any rating from 8-10 can be
  fully "Good"). This gives more tolerance around the centre of each
  category compared to triangular functions.
- **Gaussian** functions are smooth bell curves with no sharp corners, so
  small changes in the input rating always produce small, smooth changes in
  membership degree. This is why the live calculator uses Gaussian
  functions by default — it avoids sudden jumps in the satisfaction score
  when a slider moves by one unit.

No ground-truth restaurant satisfaction dataset was found in the original
notebook, so this comparison is limited to shape/behaviour only — no
accuracy metrics (MAE, RMSE, correlation) are reported here.
        """
    )

st.divider()
st.caption(
    "Fuzzy Logic Restaurant Customer Satisfaction Project · "
    "Mamdani Inference · Centroid Defuzzification · Built with Streamlit"
)
