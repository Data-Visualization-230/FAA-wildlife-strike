"""Page 3 — What drives damage: four charts that filter each other (click any bar)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (BLUE, GREY, HEIGHT_ORDER, MUTED, PHASE_ORDER, SEQ, SIZE_ORDER, SPECIES_ORDER, STRUCK_ORDER, active_chips, apply_cross, apply_global, card, clear_cross, df,
                    make_cross_cb, p_fmt, rate_table, show, ss, style, takeaway)


def cat_bar(d, col, order, dim, horizontal, title, sub, grey=(), min_n=50, height=238, names=None):
    """Damage-rate bars in a fixed category order (so click indices never move). Selected bars stay full colour, the rest fade."""
    g = rate_table(d, col).reindex(order)
    g["assessed"] = g["assessed"].fillna(0)
    ok = g["assessed"] >= min_n
    rate = g["rate"].where(ok)
    sel = [str(s) for s in ss.get(f"x_{dim}", [])]
    sel_idx = [i for i, c in enumerate(order) if c in sel] or None
    colors = [GREY if c in grey else BLUE for c in order]
    nm = names or {}
    if horizontal:
        labels = [f"{nm.get(c, c)}   <b>{v * 100:.1f}%</b>" if pd.notna(v) else f"{nm.get(c, c)}   <i>n&lt;{min_n}</i>" for c, v in zip(order, rate)]
    else:
        labels = [f"{nm.get(c, c)}<br><b>{v * 100:.1f}%</b>" if pd.notna(v) else f"{nm.get(c, c)}<br><i>n&lt;{min_n}</i>" for c, v in zip(order, rate)]
    cd = np.c_[g["strikes"].fillna(0).astype(float), g["assessed"].astype(float), g["damaging"].fillna(0).astype(float), np.array(order, dtype=object),
               np.array([f"{v * 100:.1f}%" if pd.notna(v) else f"n < {min_n}" for v in rate], dtype=object)]
    ht = "<b>%{customdata[3]}</b><br>damage rate: %{customdata[4]}<br>%{customdata[1]:,} assessed · %{customdata[2]:,} damaging<extra></extra>"
    bar = dict(marker_color=colors, customdata=cd, hovertemplate=ht, selectedpoints=sel_idx, unselected=dict(marker=dict(opacity=0.3)), selected=dict(marker=dict(opacity=1)))
    top = float(np.nanmax(rate)) if ok.any() else 0.1
    if horizontal:
        fig = go.Figure(go.Bar(y=order, x=rate, orientation="h", **bar))
        fig.update_yaxes(autorange="reversed", title=None, showgrid=False, tickmode="array", tickvals=order, ticktext=labels)
        fig.update_xaxes(tickformat=".0%", range=[0, top * 1.05], showgrid=True, gridcolor="#eef1f5")
    else:
        fig = go.Figure(go.Bar(x=order, y=rate, **bar))
        fig.update_xaxes(title=None, tickmode="array", tickvals=order, ticktext=labels, tickangle=0, tickfont=dict(size=11))
        fig.update_yaxes(title=None, tickformat=".0%", range=[0, top * 1.1])
    if not ok.any():
        fig.add_annotation(text="Too few strikes for this combination of filters", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, font=dict(size=13, color=MUTED))
    with card(title, sub):
        show(style(fig, height, margin=dict(l=6, r=6, t=4, b=4)), key=f"xc_{dim}_{ss['x_v']}", on_select=make_cross_cb(dim, "y" if horizontal else "x"))


def render():
    base = apply_global(df)
    picks = [f"{dim}: {', '.join(ss[f'x_{dim}'])}" for dim in ("phase", "height", "species") if ss.get(f"x_{dim}")]
    if picks:
        c1, c2 = st.columns([6, 1])
        with c1:
            active_chips(picks)
        c2.button("Clear selections", on_click=clear_cross)
    else:
        active_chips()
    if base.empty:
        st.warning("No strikes match these filters.")
        return

    d_all = apply_cross(base)
    mt = d_all[d_all["ANIMAL_SIZE"].isin(SIZE_ORDER) & d_all["NUM_STRUCK"].isin(STRUCK_ORDER)]
    m = mt.groupby(["ANIMAL_SIZE", "NUM_STRUCK"], observed=True).agg(a=("DAMAGE", "count"), dmg=("DAMAGE", "sum"))
    m = m.reindex(pd.MultiIndex.from_product([SIZE_ORDER, STRUCK_ORDER]))
    rate = (m["dmg"] / m["a"]).where(m["a"] >= 30)
    ok = rate.dropna()
    if len(ok) >= 2:
        lo, hi = ok.idxmin(), ok.idxmax()
        takeaway(f"Bigger animals and bigger flocks mean more damage — from <b>{p_fmt(ok.min())}</b> ({lo[0].lower()} animal, {lo[1]} struck) to "
                 f"<b>{p_fmt(ok.max())}</b> ({hi[0].lower()} animals, {hi[1]} struck). <i>Click any bar to filter the other charts.</i>")

    top_l, top_r = st.columns([1, 1.1])
    with top_l, card("Animal size × number struck", "Damage rate · blank = too few strikes"):
        z = rate.unstack().reindex(index=SIZE_ORDER, columns=STRUCK_ORDER)
        nn = m["a"].unstack().reindex(index=SIZE_ORDER, columns=STRUCK_ORDER).fillna(0)
        text = [[("–" if nn.iloc[i, j] < 30 else f"{z.iloc[i, j] * 100:.1f}%") for j in range(len(STRUCK_ORDER))] for i in range(len(SIZE_ORDER))]
        fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=[f"{c} struck" for c in STRUCK_ORDER], y=SIZE_ORDER, colorscale=SEQ, xgap=3, ygap=3, text=text,
                                   texttemplate="%{text}", textfont=dict(size=15), customdata=nn.to_numpy(), zmin=0, zmax=(float(ok.max()) if len(ok) else 1.0),
                                   hovertemplate="%{y} animal · %{x}<br>damage rate <b>%{z:.1%}</b><br>%{customdata:,.0f} assessed strikes<extra></extra>",
                                   colorbar=dict(thickness=10, len=0.9, tickformat=".0%", outlinewidth=0)))
        fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
        fig.update_xaxes(title=None, showgrid=False, side="top")
        show(style(fig, 238, margin=dict(l=6, r=6, t=4, b=4)))
    with top_r:
        cat_bar(apply_cross(base, "phase"), "PHASE", [p for p in PHASE_ORDER if p != "Unknown"], "phase", True, "Phase of flight",
                "Damage rate · click a bar to filter", height=238)
    bot_l, bot_r = st.columns([1, 1.1])
    with bot_l:
        cat_bar(apply_cross(base, "height"), "HEIGHT_BAND", HEIGHT_ORDER, "height", False, "Height above ground (ft)",
                "Damage rate · grey = height not reported", grey=("Not reported",), height=238,
                names={"501-1,000": "501–1k", "1,001-3,000": "1–3k", "3,001-5,000": "3–5k", "5,000+": "5k+"})
    with bot_r:
        cat_bar(apply_cross(base, "species"), "SPECIES", SPECIES_ORDER[:10], "species", True, "Species with the highest damage rate",
                "Top 10 identified species (300+ assessed strikes)", height=238)
