"""Page 4 — ML results (plain-language): how good is it, try a threshold, what drives the risk, the riskiest strikes."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (BLUE, CHAMP, FEATURE_NAMES, GREY, HEIGHT_ORDER, INK, MUTED, ORANGE, PHASE_ORDER, SEQ, card, kpi, ml, n_fmt, p_fmt, show, ss, style, takeaway)

S_ALL = ml["preds"]["PREDICTED_RISK"].to_numpy(float)
Y_ALL = ml["preds"]["ACTUAL_DAMAGE"].to_numpy(int)
N_TEST, N_POS = len(Y_ALL), int(Y_ALL.sum())
BASE = N_POS / N_TEST


@st.cache_data(show_spinner=False)
def curves():
    """Cumulative-gains points and decile damage rates of the champion on the test years (taken at the distinct score levels)."""
    o = np.argsort(-S_ALL, kind="mergesort")
    s, y = S_ALL[o], Y_ALL[o]
    n, pos = len(y), int(y.sum())
    tp = np.cumsum(y)
    last = np.r_[np.where(np.diff(s) != 0)[0], n - 1]
    flagged, found = np.r_[0, (last + 1) / n], np.r_[0, tp[last] / pos]
    dec = [float(y[int(round(i * n / 10)):int(round((i + 1) * n / 10))].mean()) for i in range(10)]
    return dict(flagged=flagged, found=found, decile_rates=dec)


def confusion(thr):
    flag = S_ALL >= thr
    tp, fp = int((flag & (Y_ALL == 1)).sum()), int((flag & (Y_ALL == 0)).sum())
    fn, tn = int(((~flag) & (Y_ALL == 1)).sum()), int(((~flag) & (Y_ALL == 0)).sum())
    return tp, fp, fn, tn


def ml_selection():
    p = ml["preds"]
    m = pd.Series(True, index=p.index)
    if ss.get("m_species"):
        m &= p["SPECIES_GROUP"].isin(ss["m_species"])
    if ss.get("m_phase"):
        m &= p["PHASE"].isin(ss["m_phase"])
    if ss.get("m_height"):
        m &= p["HEIGHT_BAND"].isin(ss["m_height"])
    return p[m]


def ml_chips():
    active = [f"{lbl}: {', '.join(ss[k])}" for lbl, k in (("Species", "m_species"), ("Phase", "m_phase"), ("Height", "m_height")) if ss.get(k)]
    if active:
        st.markdown('<div class="chips"><b>Filters</b>' + "".join(f"<span>{c}</span>" for c in active) + "</div>", unsafe_allow_html=True)


def gains_figure(cv, marks, height=340):
    """Share of damaging strikes found by reviewing the riskiest X% of strikes. `marks` = [(x, y, label, filled)]."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash", width=1.3), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=cv["flagged"], y=cv["found"], mode="lines", line=dict(color=BLUE, width=3.4), showlegend=False, fill="tonexty", fillcolor="rgba(37,125,224,0.08)",
                             hovertemplate="review the riskiest %{x:.1%} → find %{y:.1%} of damaging strikes<extra></extra>"))
    for x_, y_, lab, filled in marks:
        fig.add_trace(go.Scatter(x=[x_], y=[y_], mode="markers+text", text=[lab], textposition="bottom right", textfont=dict(size=13, color=INK), showlegend=False,
                                 marker=dict(size=13, color=ORANGE if filled else "white", line=dict(color=ORANGE if not filled else "white", width=2.5)),
                                 hovertemplate=f"{lab}<br>review %{{x:.1%}} → find %{{y:.1%}}<extra></extra>"))
    fig.add_annotation(x=0.62, y=0.40, text="random review", showarrow=False, textangle=-33, font=dict(size=11, color=MUTED))
    fig.update_xaxes(title="Share of strikes reviewed (riskiest first)", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Share of damaging strikes found", tickformat=".0%", range=[0, 1.02])
    return style(fig, height, margin=dict(l=6, r=6, t=4, b=6))


# =====================================================================================================================
# Tab 1 — how good is it
# =====================================================================================================================
def tab_how_good():
    ch = ml["model_metrics"].set_index("model").loc[CHAMP]
    cv = curves()
    dec = cv["decile_rates"]
    rec10, prec10 = float(ch["recall in top 10%"]), float(ch["precision in top 10%"])
    takeaway(f"Rank every strike by the model's risk score and review the riskiest 10%: you find <b>{p_fmt(rec10, 0)}</b> of all damaging strikes — a random 10% would find 10%.")
    c = st.columns(4)
    kpi(c[0], "Strikes tested", n_fmt(N_TEST), "2022 onward · never seen in training")
    kpi(c[1], "Damaging in the test years", p_fmt(BASE), f"{n_fmt(N_POS)} damaging strikes", dmg=True)
    kpi(c[2], "Riskiest 10% of strikes", p_fmt(prec10, 0), f"were damaging · {prec10 / BASE:.1f}× the average", dmg=True)
    kpi(c[3], "Damage caught in that 10%", p_fmt(rec10, 0), "of all damaging strikes in the test years", dmg=True)

    left, right = st.columns(2)
    with left, card("Review the riskiest strikes first", "Gradient boosting (best of 3 models tested) · share of damaging strikes found"):
        show(gains_figure(cv, [(0.10, rec10, f"Riskiest 10% → {rec10 * 100:.0f}% found", True)]))
    with right, card("Damage rate in each tenth of strikes", f"Strikes ranked by predicted risk, riskiest (1) to least risky (10) · overall average {p_fmt(BASE)}"):
        fig = go.Figure(go.Bar(x=[f"{i}" for i in range(1, 11)], y=dec, marker_color=[ORANGE if i == 0 else BLUE for i in range(10)], customdata=np.array(dec) / BASE,
                               text=[f"{v * 100:.1f}%" for v in dec], textposition="outside", cliponaxis=False,
                               hovertemplate="group %{x}<br>%{y:.1%} damaging · %{customdata:.1f}× the average<extra></extra>"))
        fig.update_xaxes(title="Risk group (1 = riskiest 10% of strikes)")
        fig.update_yaxes(title=None, tickformat=".0%", range=[0, max(dec) * 1.2])
        show(style(fig, 340, margin=dict(l=6, r=6, t=4, b=6)))


# =====================================================================================================================
# Tab 2 — try a threshold
# =====================================================================================================================
def _set_thr(v):
    ss["m_thr"] = float(v) * 100


def calibrated_cuts():
    """Cut points on the risk scale that reproduce the notebook's two preset rules (lowest risk among the strikes each rule flagged)."""
    p = ml["preds"]
    return float(S_ALL[p["FLAG_F1_OPTIMAL"].to_numpy() == 1].min()), float(S_ALL[p["FLAG_RECALL80"].to_numpy() == 1].min())


def cm_cell(label, n, pct_txt, bg, fg):
    return (f'<div style="background:{bg};color:{fg};border-radius:10px;padding:12px 8px;text-align:center;">'
            f'<div style="font-size:.76rem;opacity:.92;text-transform:uppercase;letter-spacing:.05em;font-weight:650">{label}</div>'
            f'<div style="font-size:1.6rem;font-weight:760;line-height:1.2">{n:,}</div><div style="font-size:.84rem;opacity:.95">{pct_txt}</div></div>')


def tab_threshold():
    cv = curves()
    cut_bal, cut_more = calibrated_cuts()
    ss.setdefault("m_thr", cut_bal * 100)
    takeaway("<b>Turn the score into a decision.</b> A lower bar catches more damaging strikes but raises more false alarms; a higher bar is more precise but misses more.")
    with card():
        st.markdown('<div class="ctitle" style="margin-bottom:22px">Flag a strike for review when its predicted damage risk is at least…</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([3.2, 1, 1])
        c1.slider("Risk threshold", 1.0, 70.0, step=0.1, key="m_thr", format="%.1f%%", label_visibility="collapsed")
        c2.button(f"Balanced ({cut_bal * 100:.1f}%)", on_click=_set_thr, args=(cut_bal,), key="b_bal", width="stretch", help="Best balance of precision and recall (threshold set on 2019–21 validation data)")
        c3.button(f"Catch more ({cut_more * 100:.1f}%)", on_click=_set_thr, args=(cut_more,), key="b_more", width="stretch", help="Aims to catch about 80% of damaging strikes (threshold set on 2019–21 validation data)")
    thr = ss["m_thr"] / 100
    tp, fp, fn, tn = confusion(thr)
    pos = tp + fn
    flagged = tp + fp
    prec, rec = (tp / flagged if flagged else np.nan), tp / pos
    c = st.columns(4)
    kpi(c[0], "Flagged for review", n_fmt(flagged), f"{p_fmt(flagged / N_TEST)} of all strikes")
    kpi(c[1], "Damaging strikes caught", p_fmt(rec, 0), f"{n_fmt(tp)} of {n_fmt(pos)}", dmg=True)
    kpi(c[2], "Flagged that were damaging", p_fmt(prec, 0), f"{n_fmt(tp)} of the {n_fmt(flagged)} flagged", dmg=True)
    kpi(c[3], "Damaging strikes missed", n_fmt(fn), f"{p_fmt(fn / pos, 0)} of damaging strikes", dmg=True)

    left, right = st.columns([1, 1.15])
    with left, card("What the flags got right and wrong", "At this threshold, on the 2022+ test strikes"):
        st.markdown(
            '<div style="display:grid;grid-template-columns:100px 1fr 1fr;gap:8px;align-items:stretch;margin:4px 0 8px 0">'
            '<div></div><div style="text-align:center;font-weight:650;color:#5f6b7a">Flagged</div><div style="text-align:center;font-weight:650;color:#5f6b7a">Not flagged</div>'
            '<div style="display:flex;align-items:center;font-weight:650;color:#5f6b7a">Actually damaging</div>'
            + cm_cell("Caught", tp, f"{p_fmt(tp / pos, 0)} of damaging", BLUE, "#fff") + cm_cell("Missed", fn, f"{p_fmt(fn / pos, 0)} of damaging", ORANGE, "#fff") +
            '<div style="display:flex;align-items:center;font-weight:650;color:#5f6b7a">Not damaging</div>'
            + cm_cell("False alarm", fp, f"{p_fmt(fp / (N_TEST - pos), 1)} of harmless", "#fbd9c6", INK) + cm_cell("Correct", tn, f"{p_fmt(tn / (N_TEST - pos), 1)} of harmless", "#d4e5fa", INK) +
            '</div>', unsafe_allow_html=True)
    with right, card("Where this threshold sits", "Reviewing more strikes finds more damage — with diminishing returns"):
        show(gains_figure(cv, [(flagged / N_TEST, rec, "your threshold", True)], height=252))


# =====================================================================================================================
# Tab 3 — what drives the risk
# =====================================================================================================================
def tab_drivers():
    sel = ml_selection()
    ml_chips()
    fi = ml["feature_importance"].sort_values("importance (PR-AUC drop)", ascending=False).head(8).copy()
    fi["name"] = fi["feature"].map(lambda f: FEATURE_NAMES.get(f, f))
    top = fi.iloc[0]
    msg = f"The model leans most on <b>{top['name'].lower()}</b>, then {', '.join(n.lower() for n in fi['name'].iloc[1:4])}."
    if len(sel):
        g0 = sel.groupby(["PHASE", "HEIGHT_BAND"], observed=True).agg(n=("ACTUAL_DAMAGE", "size"), pred=("PREDICTED_RISK", "mean")).reset_index()
        g0 = g0[g0["n"] >= 30]
        if len(g0):
            r0 = g0.sort_values("pred", ascending=False).iloc[0]
            msg += f" The riskiest situation in this selection is <b>{str(r0['PHASE']).lower()}</b> at <b>{r0['HEIGHT_BAND']} ft</b> (average predicted risk {p_fmt(r0['pred'], 0)})."
    takeaway(msg)
    left, right = st.columns([1, 1.2])
    with left, card("What the model relies on most", "Longer bar = more important to its predictions"):
        v = fi["importance (PR-AUC drop)"] / fi["importance (PR-AUC drop)"].max()
        fig = go.Figure(go.Bar(y=fi["name"], x=v, orientation="h", marker_color=BLUE, hovertemplate="<b>%{y}</b><br>%{x:.0%} of the top factor<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
        fig.update_xaxes(visible=False, range=[0, 1.02])
        show(style(fig, 330, margin=dict(l=6, r=6, t=4, b=4)))
    with right, card("Predicted damage risk by phase of flight and height", "Average predicted risk, 2022+ test strikes · blank = under 30 strikes or phases with too little data"):
        if len(sel) == 0:
            st.info("No test strikes match these filters.")
            return
        g = sel.groupby(["PHASE", "HEIGHT_BAND"], observed=True).agg(n=("ACTUAL_DAMAGE", "size"), pred=("PREDICTED_RISK", "mean")).reset_index()
        g = g[g["n"] >= 30]
        ph = [p for p in PHASE_ORDER if p in set(g["PHASE"].astype(str))]
        hb = [h for h in HEIGHT_ORDER if h in set(g["HEIGHT_BAND"].astype(str))]
        if not ph or not hb:
            st.info("Too few strikes per cell in this selection — widen the filters.")
            return
        piv = g.pivot(index="PHASE", columns="HEIGHT_BAND", values="pred").reindex(index=ph, columns=hb)
        cnt = g.pivot(index="PHASE", columns="HEIGHT_BAND", values="n").reindex(index=ph, columns=hb)
        keep_rows = piv.notna().sum(axis=1) >= 3                                       # phases with only a cell or two (taxi, parked...) are left out
        piv, cnt, ph = piv[keep_rows], cnt[keep_rows], [p for p, k in zip(ph, keep_rows) if k]
        short = {"501-1,000": "501–1k", "1,001-3,000": "1–3k", "3,001-5,000": "3–5k", "5,000+": "5k+"}
        fig = go.Figure(go.Heatmap(z=piv.to_numpy(), x=[short.get(h, h) for h in hb], y=ph, colorscale=SEQ, xgap=2, ygap=2, customdata=cnt.to_numpy(),
                                   text=[[f"{v * 100:.0f}%" if pd.notna(v) else "" for v in row] for row in piv.to_numpy()], texttemplate="%{text}",
                                   hovertemplate="%{y} · %{x} ft<br><b>%{z:.1%}</b> predicted risk<br>%{customdata:,.0f} strikes<extra></extra>",
                                   colorbar=dict(thickness=10, len=0.9, tickformat=".0%", outlinewidth=0)))
        fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
        fig.update_xaxes(title="Height above ground (ft)", showgrid=False)
        show(style(fig, 330, margin=dict(l=6, r=6, t=4, b=4)))


# =====================================================================================================================
# Tab 4 — the riskiest strikes
# =====================================================================================================================
def tab_top():
    sel = ml_selection()
    ml_chips()
    if len(sel) == 0:
        st.warning("No test strikes match these filters.")
        return
    n = min(10, len(sel))
    top = sel.sort_values("PREDICTED_RISK", ascending=False).head(n)
    hit = int(top["ACTUAL_DAMAGE"].sum())
    takeaway(f"Of the <b>{n}</b> strikes the model rates riskiest here, <b>{hit}</b> ({p_fmt(hit / n, 0)}) really were damaging — against {p_fmt(sel['ACTUAL_DAMAGE'].mean())} for all strikes "
             "in this selection. This is the list a safety analyst would look at first.")
    t = pd.DataFrame({
        "Rank": np.arange(1, n + 1),
        "Date": pd.to_datetime(top["INCIDENT_DATE"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "Airport": top["AIRPORT"].astype(str).str.title().str.replace(r"\bArpt\b", "Airport", regex=True).to_numpy(),
        "Species": top["SPECIES"].astype(str).to_numpy(),
        "Size": top["ANIMAL_SIZE"].astype(str).to_numpy(),
        "Struck": top["NUM_STRUCK"].astype(str).to_numpy(),
        "Phase": top["PHASE"].astype(str).to_numpy(),
        "Predicted risk": (top["PREDICTED_RISK"] * 100).round(1).to_numpy(),
        "What happened": np.where(top["ACTUAL_DAMAGE"].to_numpy() == 1, "✔ Damaging", "✘ No damage"),
    })
    cc = st.column_config
    with card():
        st.dataframe(t, hide_index=True, height=35 * len(t) + 40, width="stretch", column_config={
            "Rank": cc.NumberColumn(width=50), "Date": cc.TextColumn(width=95), "Airport": cc.TextColumn(width=200), "Species": cc.TextColumn(width=170),
            "Size": cc.TextColumn(width=75), "Struck": cc.TextColumn(width=70), "Phase": cc.TextColumn(width=105),
            "Predicted risk": cc.ProgressColumn("Predicted risk", format="%.0f%%", min_value=0, max_value=100, width=140), "What happened": cc.TextColumn(width=115)})


def render():
    # tab labels stay fixed: changing a label makes Streamlit reset the tab bar to the first tab
    tabs = st.tabs(["1 · How good is it?", "2 · Try a threshold", "3 · What drives the risk", "4 · Riskiest strikes"])
    for tab, fn in zip(tabs, (tab_how_good, tab_threshold, tab_drivers, tab_top)):
        with tab:
            fn()
