"""Page 2 — When & where: US map (click a state to filter everything), month × hour heatmap, airports with the most damaging strikes."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

from common import (INK, MONTHS, MUTED, ORANGE, SEQ, US_CODES, YMAX, YMIN, active_chips, apply_global, card, df, k_fmt, load_geo, n_fmt, on_map_select, p_fmt, rate_table,
                    rgb_parts, show, ss, style, takeaway, text_on)

NO_DATA = "#e3e7ec"
CROWDED = {"VT", "NH", "MA", "CT", "RI", "NJ", "DE", "MD", "DC", "HI"}      # too small to label on the outline map (use the tile grid or the tooltip)


def state_stats():
    """Per-state counts for the map and funnel plot. Ignores the state filter itself so you can always pick a different state."""
    yrs, regs = ss.get("f_years", (YMIN, YMAX)), ss.get("f_regions", [])
    m = df["YEAR"].between(yrs[0], yrs[1]) & df["STATE"].isin(US_CODES)
    if regs:
        m &= df["FAA_REGION"].isin(regs)
    gs = rate_table(df[m], "STATE")
    gs.index = gs.index.astype(str)
    return gs.reindex(US_CODES)


def metric_values(gs, metric, min_n):
    """Returns (values, colorbar tickvals, ticktext, cmin, cmax, t) where t in 0..1 drives the colour."""
    if metric == "Damage rate":
        z = gs["rate"].where(gs["assessed"] >= min_n)
        zmin, zmax = (float(z.min()), float(z.max())) if z.notna().any() else (0.0, 1.0)
        t = ((z - zmin) / ((zmax - zmin) or 1.0)).clip(0, 1)
        ticks = np.linspace(zmin, zmax, 5)
        return z, ticks, [f"{v * 100:.0f}%" for v in ticks], zmin, zmax, t
    col = "strikes" if metric == "Strikes" else "damaging"
    z = gs[col].where(gs[col] > 0).astype(float)
    zmax = float(z.max()) if z.notna().any() else 1.0
    t = (np.log1p(z) / np.log1p(zmax)).clip(0, 1)                              # counts are very skewed: colour on a log scale
    cand = [v for v in (1, 10, 100, 1000, 10000, 100000) if v <= zmax]
    return z, [np.log1p(v) for v in cand], [k_fmt(v) for v in cand], 0.0, float(np.log1p(zmax)), t


def hover_arrays(gs, codes):
    s = gs.reindex(codes)
    rate_txt = np.array([f"{v * 100:.1f}%" if pd.notna(v) else "no assessed strikes" for v in s["rate"]], dtype=object)
    return np.c_[np.array(codes, dtype=object), s["strikes"].fillna(0).to_numpy(float), s["assessed"].fillna(0).to_numpy(float), s["damaging"].fillna(0).to_numpy(float), rate_txt]


HOVER = ("<b>%{customdata[0]}</b><br>%{customdata[1]:,.0f} strikes reported<br>%{customdata[2]:,.0f} assessed · %{customdata[3]:,.0f} damaging"
         "<br>damage rate: %{customdata[4]}<extra></extra>")


def geo_map(gs, metric, min_n):
    geo, gx, gy, gcodes = load_geo()
    z, tickvals, ticktext, cmin, cmax, t = metric_values(gs, metric, min_n)
    sel = set(ss.get("f_states", []))
    fig = go.Figure()
    order = [c for c in geo if c not in sel] + [c for c in geo if c in sel]      # selected outlines are drawn last (on top)
    fill_rgb = {}
    for code in order:
        tv, zv = t.get(code, np.nan), z.get(code, np.nan)
        rgb = NO_DATA if pd.isna(zv) else sample_colorscale(SEQ, [float(tv)])[0]
        fill_rgb[code] = rgb
        if rgb == NO_DATA:
            fill = NO_DATA if not sel or code in sel else "rgba(227,231,236,0.5)"
        else:
            r, g_, b = rgb_parts(rgb)
            fill = f"rgba({r},{g_},{b},{1.0 if (not sel or code in sel) else 0.28})"
        xs, ys = [], []
        for ring in geo[code]["rings"]:
            xs += [p[0] for p in ring] + [None]
            ys += [p[1] for p in ring] + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=fill, hoverinfo="skip", showlegend=False,
                                 line=dict(color=INK if code in sel else "#aebbd0", width=2.4 if code in sel else 0.7)))
    labs = [c for c in geo if c not in CROWDED]
    fig.add_trace(go.Scatter(x=[geo[c]["cx"] for c in labs], y=[geo[c]["cy"] for c in labs], mode="text", text=[f"<b>{c}</b>" for c in labs], hoverinfo="skip", showlegend=False,
                             textfont=dict(size=11, color=[text_on(fill_rgb[c]) if fill_rgb[c] != NO_DATA else MUTED for c in labs])))
    ss["_map_curve"] = len(fig.data)
    fig.add_trace(go.Scatter(x=gx, y=gy, mode="markers", marker=dict(size=11, opacity=0), customdata=hover_arrays(gs, gcodes), hovertemplate=HOVER, showlegend=False,
                             selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0))))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(colorscale=SEQ, cmin=cmin, cmax=cmax, color=[cmin], showscale=True, size=0.1,
                                         colorbar=dict(thickness=12, len=0.62, outlinewidth=0, tickvals=tickvals, ticktext=ticktext, x=1.0))))
    fig.update_xaxes(visible=False, range=[-60, 975], fixedrange=True)
    fig.update_yaxes(visible=False, range=[610, 10], fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(hoverdistance=12)
    return fig


def render():
    base = apply_global(df)
    active_chips()
    if base.empty:
        st.warning("No strikes match these filters.")
        return
    msum = base.groupby("MONTH", observed=True).size()
    peak3 = msum.sort_values(ascending=False).head(3).index.tolist()
    mrate = rate_table(base, "MONTH")
    mr = mrate[mrate["assessed"] >= 100]["rate"].dropna().sort_values()
    txt = f"Strikes peak in <b>{', '.join(MONTHS[m - 1] for m in sorted(peak3))}</b> (<b>{p_fmt(msum[peak3].sum() / msum.sum(), 0)}</b> of reports)"
    if len(mr) >= 8:
        txt += (f", but <b>the busiest months are not the riskiest</b>: the damage rate is <b>{p_fmt(mr.iloc[-1])}</b> in {MONTHS[int(mr.index[-1]) - 1]} "
                f"vs <b>{p_fmt(mr.iloc[0])}</b> in {MONTHS[int(mr.index[0]) - 1]}.")
    else:
        txt += "."
    takeaway(txt)

    gs = state_stats()
    left, right = st.columns([1.1, 1])
    with left, card("Where: damage rate by state", "Click a state to filter every page · click again to clear"):
        mm = st.radio("Map metric", ["Damage rate", "Strikes", "Damaging strikes"], horizontal=True, key="map_metric", label_visibility="collapsed")
        ss["map_style"] = "Geographic"
        fig = geo_map(gs, mm, 100 if mm == "Damage rate" else 0)
        show(style(fig, 450), key=f"map_Geographic_{ss['map_v']}", on_select=on_map_select)
    with right:
        timed = base[base["HOUR"].notna()]
        with card("When: strikes by month and hour of day", "Darker = more strikes"):
            g = timed.groupby(["MONTH", "HOUR"], observed=True).size().reindex(pd.MultiIndex.from_product([range(1, 13), range(24)], names=["MONTH", "HOUR"]))
            z = g.astype(float).unstack().to_numpy()
            fig = go.Figure(go.Heatmap(z=z, x=list(range(24)), y=MONTHS, colorscale=SEQ, xgap=2, ygap=2, hovertemplate="%{y} · %{x}:00<br><b>%{z:,.0f}</b> strikes<extra></extra>",
                                       colorbar=dict(thickness=10, len=0.9, tickformat="~s", outlinewidth=0)))
            fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
            fig.update_xaxes(title=None, dtick=3, showgrid=False)
            show(style(fig, 220, margin=dict(l=6, r=6, t=4, b=4)))
        with card("Where exactly: airports with the most damaging strikes", "Top 8 named airports · label: damaging strikes · share of all"):
            ap = rate_table(base, "AIRPORT").reset_index()
            ap["AIRPORT"] = ap["AIRPORT"].astype(str)
            total_dmg = float(base["DAMAGE"].sum())
            ranked = ap[(ap["damaging"] > 0) & ~ap["AIRPORT"].str.upper().isin(["UNKNOWN", "UNKNOWN AIRPORT"])].sort_values("damaging", ascending=False)
            ap = ranked.head(8)
            if ap.empty or total_dmg == 0:
                st.info("No damaging strikes at named airports in this selection.")
            else:
                ap = ap.assign(share=ap["damaging"] / total_dmg)
                ap["short"] = ap["AIRPORT"].str.title().str.replace(r"\b(International|Intl)\b", "Intl", regex=True).str.replace(r"\b(Airport|Arpt)\b", "", regex=True).str.strip()
                ap["short"] = ap["short"].str.replace("General Edward Lawrence Logan Intl", "Boston Logan Intl", regex=False).map(lambda t: t if len(t) <= 30 else t[:29].rstrip() + "…")
                fig = go.Figure(go.Bar(y=ap["short"], x=ap["damaging"], orientation="h", marker_color=ORANGE,
                                       text=[f"{int(n):,}  ·  {s * 100:.1f}%" for n, s in zip(ap["damaging"], ap["share"])], textposition="outside", cliponaxis=False,
                                       customdata=np.c_[ap["AIRPORT"], ap["assessed"], ap["rate"]],
                                       hovertemplate="<b>%{customdata[0]}</b><br>%{x:,.0f} damaging strikes<br>damage rate %{customdata[2]:.1%} of %{customdata[1]:,.0f} assessed<extra></extra>"))
                fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
                fig.update_xaxes(visible=False, range=[0, float(ap["damaging"].max()) * 1.4])
                show(style(fig, 220, margin=dict(l=6, r=6, t=4, b=4)))
