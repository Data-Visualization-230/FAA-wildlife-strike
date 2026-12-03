"""Page 1 — Overview: four headline numbers, the trend (more strikes, fewer damaging), and the animals behind the damage."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (BLUE, INK, MUTED, ORANGE, TINT, YMAX, active_chips, apply_global, card, df, df_has_partial, kpi, n_fmt, p_fmt, rate_table, show, style, takeaway)


def window_rates(yr, d):
    """Damage rate in the first vs the last five years of the current selection (None when the span is too short)."""
    y0, y1 = int(d["YEAR"].min()), int(d["YEAR"].max())
    if y1 - y0 < 9:
        return None
    first, last = yr.loc[y0:y0 + 4], yr.loc[y1 - 4:y1]
    if first["assessed"].sum() < 100 or last["assessed"].sum() < 100:
        return None
    return y0, y1, first["damaging"].sum() / first["assessed"].sum(), last["damaging"].sum() / last["assessed"].sum()


def render():
    d = apply_global(df)
    active_chips()
    if d.empty:
        st.warning("No strikes match these filters.")
        return
    a, dmg, ser = int(d["DAMAGE"].notna().sum()), int(d["DAMAGE"].sum()), int(d["SERIOUS"].sum())
    yr = rate_table(d, "YEAR")
    yr_ok = yr[yr["assessed"] >= 30]
    win = window_rates(yr, d)
    full = [y for y in yr.index if y != YMAX]
    vol_delta = None
    if len(full) >= 10:
        v0, v1 = yr.loc[full[:5], "strikes"].mean(), yr.loc[full[-5:], "strikes"].mean()
        if v0 > 0:
            vol_delta = f"▲ {v1 / v0:.0f}× yearly volume"

    c = st.columns(4)
    kpi(c[0], "Strikes reported", n_fmt(len(d)), f"{d['YEAR'].min()}–{d['YEAR'].max()}", spark=yr["strikes"].to_numpy(), delta=vol_delta)
    kpi(c[1], "Damage rate", p_fmt(dmg / a if a else np.nan), f"of {n_fmt(a)} assessed strikes", dmg=True, spark=yr_ok["rate"].to_numpy(),
        delta=(f"{'▼' if win[3] < win[2] else '▲'} {abs(win[3] - win[2]) * 100:.1f} pts" if win else None))
    kpi(c[2], "Damaging strikes", n_fmt(dmg), "minor to destroyed", dmg=True, spark=yr["damaging"].to_numpy())
    kpi(c[3], "Substantial / destroyed", n_fmt(ser), f"{p_fmt(ser / dmg if dmg else np.nan, 0)} of damaging strikes", dmg=True, spark=yr["serious"].to_numpy())

    if win:
        y0, y1, r_first, r_last = win
        vol = (f" Reports per year grew from about <b>{n_fmt(round(yr.loc[full[:5], 'strikes'].mean(), -2))}</b> to "
               f"<b>{n_fmt(round(yr.loc[full[-5:], 'strikes'].mean(), -2))}</b>.") if len(full) >= 10 else ""
        takeaway(f"Damage is becoming <b>less common</b>: <b>{p_fmt(r_first)}</b> of assessed strikes in {y0}–{y0 + 4} were damaging, <b>{p_fmt(r_last)}</b> in {y1 - 4}–{y1}." + vol)

    left, right = st.columns([1.5, 1])
    with left, card("More strikes reported, fewer of them damaging",
                    "Strikes per year (top) and the share that were damaging (bottom)" + (f" · {YMAX} is a partial year" if df_has_partial(d) else "")):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.42, 0.58], vertical_spacing=0.08)
        colors = [BLUE] * len(yr)
        if df_has_partial(d):
            colors[-1] = TINT
        fig.add_trace(go.Bar(x=yr.index, y=yr["strikes"], marker_color=colors, showlegend=False,
                             hovertemplate="<b>%{x}</b><br>%{y:,} strikes reported<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=yr_ok.index, y=yr_ok["rate"], mode="lines+markers", line=dict(color=ORANGE, width=3), showlegend=False,
                                 marker=dict(size=7, color=ORANGE, line=dict(color="white", width=1.5)), customdata=np.c_[yr_ok["assessed"], yr_ok["damaging"]],
                                 hovertemplate="<b>%{x}</b><br>%{y:.1%} damaging<br>%{customdata[1]:,} of %{customdata[0]:,} assessed<extra></extra>"), row=2, col=1)
        if len(yr_ok):
            for xx, yy, anchor, ysh in ((yr_ok.index[0], yr_ok["rate"].iloc[0], "left", 20), (yr_ok.index[-1], yr_ok["rate"].iloc[-1], "right", -22)):
                fig.add_annotation(x=xx, y=yy, text=f"<b>{yy * 100:.1f}%</b>", showarrow=False, yshift=ysh, xanchor=anchor, font=dict(size=14, color=INK), row=2, col=1)
        fig.update_yaxes(title=None, tickformat="~s", row=1, col=1)
        fig.update_yaxes(title=None, tickformat=".0%", rangemode="tozero", row=2, col=1)
        fig.update_xaxes(title=None, dtick=5)
        show(style(fig, 420, margin=dict(l=6, r=6, t=6, b=6)))
    with right, card("Which animals cause the most damage?", "Damaging strikes by identified species · label: count · damage rate"):
        k = d[d["SPECIES_KNOWN"]]
        sp = k.groupby("SPECIES", observed=True).agg(assessed=("DAMAGE", "count"), damaging=("DAMAGE", "sum")).reset_index()
        sp["SPECIES"] = sp["SPECIES"].astype(str)
        sp = sp[sp["damaging"] > 0].sort_values("damaging", ascending=False).head(8)
        if sp.empty:
            st.info("No identified species with damaging strikes in this selection.")
        else:
            sp["rate"] = sp["damaging"] / sp["assessed"]
            fig = go.Figure(go.Bar(y=sp["SPECIES"], x=sp["damaging"], orientation="h", marker_color=ORANGE, customdata=np.c_[sp["rate"], sp["assessed"]],
                                   text=[f"{int(n):,}  ·  {r * 100:.0f}%" for n, r in zip(sp["damaging"], sp["rate"])], textposition="outside", cliponaxis=False,
                                   hovertemplate="<b>%{y}</b><br>%{x:,} damaging strikes<br>damage rate %{customdata[0]:.1%} of %{customdata[1]:,.0f} assessed<extra></extra>"))
            fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
            fig.update_xaxes(visible=False, range=[0, float(sp["damaging"].max()) * 1.45])
            show(style(fig, 420, margin=dict(l=6, r=6, t=6, b=6)))
