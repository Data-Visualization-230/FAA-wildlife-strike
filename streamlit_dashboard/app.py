"""FAA Wildlife Strike dashboard, 6-minute edition (Group 2, DATA 230)  —  run with:  python -m streamlit run app.py

Pages follow the Tableau plan: Overview, When & where, What drives damage, ML results.
Numbers come from data/strikes.parquet (the cleaned dataset) and data/ml/* (the ML notebook's exports).
"""
import streamlit as st

st.set_page_config(page_title="FAA Wildlife Strikes", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")

from common import (BLUE, INK, MUTED, NAVY, ORANGE, PAGES, N_ALL, N_ASSESSED, YMAX, YMIN, STATE_OPTS, REGION_OPTS, PHASE_ORDER, HEIGHT_ORDER,  # noqa: E402
                    apply_global, clear_filters, df, init_state, ml, n_fmt, ss)
import page_drivers, page_ml, page_overview, page_where  # noqa: E402

@st.cache_data(show_spinner=False, max_entries=6)
def _csv_bytes(years, states, regions):
    d = df[df["YEAR"].between(years[0], years[1])]
    if states:
        d = d[d["STATE"].isin(states)]
    if regions:
        d = d[d["FAA_REGION"].isin(regions)]
    return d.drop(columns=["SERIOUS"]).to_csv(index=False).encode("utf-8")


init_state()
ss["_card_n"] = 0
st.markdown(
    f"""
<style>
.block-container {{padding-top: 4rem; padding-bottom: 1.2rem; max-width: 1700px;}}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{gap: .65rem;}}
[data-testid="stDecoration"], footer, #MainMenu {{visibility: hidden; height: 0;}}
[data-testid="stToolbar"] {{visibility: hidden;}}
[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] * {{visibility: visible !important;}}
[data-testid="stExpandSidebarButton"] {{background: #fff; border: 1px solid #cfd7e3; border-radius: 999px; box-shadow: 0 2px 8px rgba(16,24,40,.12); color: #0b2a4a;}}
[data-testid="stSidebarCollapseButton"] {{visibility: visible !important;}}
[data-testid="stSidebar"] {{border-right: 1px solid #e3e8ef;}}
[data-testid="stSidebar"] .block-container {{padding-top: 1.2rem;}}

/* hero */
.hero {{display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
        background: linear-gradient(105deg, {NAVY} 0%, #123a6b 62%, #1d5a9e 100%); color: white; border-radius: 14px; padding: 11px 22px; margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(11,37,69,.18);}}
.hero-l {{display: flex; align-items: center; gap: 16px;}}
.hero-badge {{width: 38px; height: 38px; border-radius: 10px; background: rgba(255,255,255,.14); display: flex; align-items: center; justify-content: center; font-size: 1.25rem;}}
.hero-title {{font-size: 1.45rem; font-weight: 750; letter-spacing: -.01em; line-height: 1.15;}}
.hero-sub {{font-size: .92rem; color: #cfe0f5; margin-top: 2px;}}
.hero-r {{display: flex; gap: 8px; flex-wrap: wrap;}}
.pill {{background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.22); color: #eaf2fc; border-radius: 999px; padding: 4px 14px; font-size: .86rem; white-space: nowrap;}}

/* navigation pills (the page radio) and the small pill radios used inside pages */
[data-testid="stRadioGroup"] {{gap: .45rem; flex-wrap: wrap;}}
[data-testid="stRadioOption"] {{background: #fff; border: 1px solid #d9e0ea; border-radius: 999px; padding: .22rem .95rem; cursor: pointer; margin: 0;}}
[data-testid="stRadioOption"] > div > div:first-child {{display: none;}}
[data-testid="stRadioOption"] p {{font-size: .93rem; font-weight: 560; color: {INK};}}
[data-testid="stRadioOption"][data-selected="true"] {{background: {BLUE}; border-color: {BLUE};}}
[data-testid="stRadioOption"][data-selected="true"] p {{color: #fff;}}
.st-key-page [data-testid="stRadioOption"] {{padding: .3rem 1.4rem;}}
.st-key-page [data-testid="stRadioOption"] p {{font-size: 1.02rem; font-weight: 650;}}
.st-key-page [data-testid="stRadioOption"][data-selected="true"] {{background: {NAVY}; border-color: {NAVY};}}

/* cards (containers created by common.card) */
[class*="st-key-card_"] {{background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 10px 16px 4px 16px; box-shadow: 0 1px 3px rgba(16,36,64,.06);}}
.ctitle {{font-weight: 700; font-size: 1.06rem; color: {INK}; margin: .1rem 0 0 0;}}
.csub {{color: {MUTED}; font-size: .86rem; margin: 0 0 .2rem 0;}}
.note {{color: {MUTED}; font-size: .86rem; margin-top: .25rem; line-height: 1.4;}}

/* KPI cards */
.kpi {{background: #fff; border: 1px solid #e3e8ef; border-top: 4px solid var(--accent, {BLUE}); border-radius: 14px; padding: 10px 16px 8px 16px; min-height: 108px; margin-bottom: 1rem;
       box-shadow: 0 1px 3px rgba(16,36,64,.06);}}
.kpi-row {{display: flex; justify-content: space-between; align-items: flex-end; gap: 8px;}}
.kpi-label {{white-space: nowrap; color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 650;}}
.kpi-value {{color: {INK}; font-size: 2.05rem; font-weight: 760; line-height: 1.12; margin-top: 3px; letter-spacing: -.01em;}}
.kpi-spark {{padding-bottom: 4px; opacity: .95;}}
.kpi-sub {{color: {MUTED}; font-size: .86rem; margin-top: 2px; line-height: 1.35;}}
.delta {{display: inline-block; background: #eef2f8; color: {INK}; border-radius: 6px; padding: 1px 8px; margin-right: 7px; font-weight: 650; font-size: .82rem;}}

/* key insight banner */
.takeaway {{background: linear-gradient(90deg, #eaf2fd 0%, #f6f9fe 100%); border-left: 5px solid {BLUE}; border-radius: 10px; padding: 9px 16px; margin: 0 0 1rem 0;
            color: {INK}; font-size: 1.02rem; line-height: 1.45;}}
.tk-label {{display: inline-block; background: {BLUE}; color: #fff; border-radius: 6px; font-size: .72rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase;
            padding: 2px 9px; margin-right: 10px; vertical-align: 1px;}}
.chips {{margin: 0 0 1rem 0;}}
.chips b {{color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; margin-right: 10px;}}
.chips span {{display: inline-block; background: #e8f0fb; color: #0f4a94; border-radius: 999px; padding: 2px 12px; margin: 0 6px 6px 0; font-size: .86rem; font-weight: 560;}}

.legend-bar {{display: flex; align-items: center; gap: 8px; font-size: .82rem; color: {MUTED}; margin: 2px 0 6px 0;}}
.legend-bar div {{height: 10px; width: 160px; border-radius: 5px;}}

/* tabs */
button[data-baseweb="tab"] {{padding: .4rem 1.1rem;}}
button[data-baseweb="tab"] p {{font-size: 1.0rem; font-weight: 620;}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------------------------------------------------
# Header + navigation
# ---------------------------------------------------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><div class="hero-l"><div class="hero-badge">✈</div><div>'
    '<div class="hero-title">Wildlife strikes on aircraft</div>'
    '<div class="hero-sub">FAA Wildlife Strike Database · what makes a strike damaging — and can we predict it?</div></div></div>'
    f'<div class="hero-r"><span class="pill">{n_fmt(N_ALL)} reports · {YMIN}–{YMAX}</span><span class="pill">DATA 230 · Group 2</span></div></div>',
    unsafe_allow_html=True)
page = st.radio("Page", PAGES, key="page", horizontal=True, label_visibility="collapsed")

# ---------------------------------------------------------------------------------------------------------------------
# Sidebar: filters
# ---------------------------------------------------------------------------------------------------------------------
with st.sidebar:
    if page != "ML results":
        st.markdown("#### Filters")
        st.slider("Year range", YMIN, YMAX, (YMIN, YMAX), key="f_years")
        st.multiselect("State", STATE_OPTS, key="f_states", placeholder="All states (or click one on the map)")
        st.multiselect("FAA region", REGION_OPTS, key="f_regions", placeholder="All regions")
        st.button("Clear all filters", on_click=clear_filters)
        _dl = dict(file_name="wildlife_strikes_filtered.csv", mime="text/csv")
        try:                                                                # Streamlit >= 1.5x builds the file only when the button is clicked
            st.download_button("Download filtered data (CSV)", data=lambda: apply_global(df).drop(columns=["SERIOUS"]).to_csv(index=False), **_dl)
        except st.errors.StreamlitAPIException:                             # older Streamlit: build it up front (cached per filter set)
            st.download_button("Download filtered data (CSV)", data=_csv_bytes(tuple(ss["f_years"]), tuple(ss["f_states"]), tuple(ss["f_regions"])), key="dl_csv_compat", **_dl)
    else:
        st.markdown("#### Filter the predictions")
        preds_all = ml["preds"]
        grp_counts = preds_all["SPECIES_GROUP"].value_counts()
        st.multiselect("Species", list(grp_counts.index.astype(str)), key="m_species", placeholder="All species",
                       format_func=lambda s: f"{s}  ({int(grp_counts[s]):,})")
        ph_counts = preds_all["PHASE"].value_counts()
        st.multiselect("Phase of flight", [p for p in PHASE_ORDER if p in ph_counts.index], key="m_phase", placeholder="All phases")
        st.multiselect("Height above ground (ft)", [h for h in HEIGHT_ORDER if h in set(preds_all["HEIGHT_BAND"].astype(str))], key="m_height", placeholder="All heights")
        st.caption("Applies to the risk heatmap and the riskiest-strikes list (strikes from 2022 onward).")
        st.caption("**Model:** gradient boosting, trained on strikes before 2022 and tested on 2022 onward. Risk scores rank strikes — they do not prove cause.")
    st.markdown("---")
    st.caption(f"**Data:** FAA Wildlife Strike Database, {YMIN}–{YMAX} ({YMAX} is a partial year). **Damage rate** = damaging ÷ assessed strikes.")

# ---------------------------------------------------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------------------------------------------------
{"Overview": page_overview.render, "When & where": page_where.render, "What drives damage": page_drivers.render, "ML results": page_ml.render}[page]()
