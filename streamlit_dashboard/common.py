"""Shared constants, data loading, helpers and filter state for the dashboard (no page layout here)."""
import inspect
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

DATA = Path(__file__).resolve().parent / "data"
PAGES = ["Overview", "When & where", "What drives damage", "ML results"]

# Palette (checked with the dataviz validator): blue = volume / predictions, orange = damage / actual damage, aqua = a third
# series only where needed, grey = neutral context (baselines, "not reported"), never a data series.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTED, GRID, TINT, NAVY = "#1f2933", "#5f6b7a", "#e6eaf0", "#9db8d9", "#0b2545"
SEQ = [[0.0, "#eef4fc"], [0.25, "#c3daf7"], [0.5, "#7db3ef"], [0.75, "#257de0"], [1.0, "#0f4a94"]]   # one hue, light -> dark

PHASE_ORDER = ["Parked", "Taxi", "Take-Off Run", "Departure", "Climb", "En Route", "Descent", "Approach", "Landing Roll", "Arrival", "Local", "Unknown"]
HEIGHT_ORDER = ["Ground (0)", "1-100", "101-500", "501-1,000", "1,001-3,000", "3,001-5,000", "5,000+", "Not reported"]
SIZE_ORDER = ["Small", "Medium", "Large"]
STRUCK_ORDER = ["1", "2-10", "11-100", "100+"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
US_CODES = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split()
# One tile per state (the familiar NPR-style grid): works offline and gives small states the same visibility as big ones.
TILES = {"AK": (0, 0), "ME": (11, 0), "VT": (10, 1), "NH": (11, 1), "WA": (1, 2), "ID": (2, 2), "MT": (3, 2), "ND": (4, 2), "MN": (5, 2), "IL": (6, 2),
         "WI": (7, 2), "MI": (8, 2), "NY": (9, 2), "RI": (10, 2), "MA": (11, 2), "OR": (1, 3), "NV": (2, 3), "WY": (3, 3), "SD": (4, 3), "IA": (5, 3),
         "IN": (6, 3), "OH": (7, 3), "PA": (8, 3), "NJ": (9, 3), "CT": (10, 3), "CA": (1, 4), "UT": (2, 4), "CO": (3, 4), "NE": (4, 4), "MO": (5, 4),
         "KY": (6, 4), "WV": (7, 4), "VA": (8, 4), "MD": (9, 4), "DE": (10, 4), "AZ": (2, 5), "NM": (3, 5), "KS": (4, 5), "AR": (5, 5), "TN": (6, 5),
         "NC": (7, 5), "SC": (8, 5), "DC": (9, 5), "OK": (4, 6), "LA": (5, 6), "MS": (6, 6), "AL": (7, 6), "GA": (8, 6), "HI": (0, 7), "TX": (4, 7), "FL": (9, 7)}
TILE_CODES = list(TILES)
SEVERITY = {"N": "None", "M": "Minor", "M?": "Undetermined level", "S": "Substantial", "D": "Destroyed"}
FEATURE_NAMES = {
    "SPECIES": "Species", "HEIGHT": "Height above ground", "SIZE_CAT": "Animal size", "AIRCRAFT": "Aircraft model",
    "PHASE_OF_FLIGHT": "Phase of flight", "OPERATOR": "Operator (airline)", "AIRPORT": "Airport", "NUM_STRUCK_CAT": "Number struck",
    "SPEED": "Aircraft speed", "DISTANCE": "Distance from airport", "TYPE_ENG": "Engine type", "AMA": "Airframe make (code)",
    "EMA": "Engine make (code)", "AMO": "Airframe model (code)", "EMO": "Engine model (code)", "RUNWAY": "Runway", "STATE": "State",
    "AC_MASS": "Aircraft mass class", "NUM_ENGS": "Number of engines", "HOUR": "Hour of day", "CALCULATED_MONTH": "Month",
    "FAAREGION": "FAA region", "TIME_OF_DAY": "Time of day", "SKY": "Sky condition", "WARNED": "Pilot warned", "AC_CLASS": "Aircraft class",
    "NUM_SEEN_CAT": "Number seen", "SEASON": "Season", "HEIGHT_MISSING": "Height not reported", "SPEED_MISSING": "Speed not reported",
    "DISTANCE_MISSING": "Distance not reported",
}
CHAMP = "Gradient boosting"


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading the cleaned strike data…")
def load_strikes() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "strikes.parquet")
    d["SERIOUS"] = np.where(d["DAMAGE"].notna(), d["DAMAGE_LEVEL"].astype(str).isin(["S", "D"]).astype(float), np.nan)   # substantial or destroyed
    return d


@st.cache_data(show_spinner=False)
def load_ml():
    d = DATA / "ml"
    out = {n: pd.read_csv(d / f"{n}.csv") for n in ["model_metrics", "operating_points", "feature_importance", "pr_curve_points", "calibration_points",
                                                     "precision_at_k", "ablations", "whatif_risk_grid"]}
    out["preds"] = pd.read_parquet(d / "test_predictions.parquet")
    out["summary"] = json.loads((d / "run_summary.json").read_text())
    return out


@st.cache_data(show_spinner=False)
def load_geo():
    """US state outlines in Albers-USA coordinates (Alaska / Hawaii as insets) + a hit-test grid, so the map works offline."""
    g = json.loads((DATA / "us_states.json").read_text())
    codes, gx, gy = [], [], []
    for c, v in g.items():
        for x, y in v["grid"]:
            codes.append(c); gx.append(x); gy.append(y)
    return g, np.array(gx), np.array(gy), np.array(codes, dtype=object)


@st.cache_data(show_spinner=False)
def static_lists(_df: pd.DataFrame):
    states = _df["STATE"].value_counts()
    states = [s for s in states.index.astype(str) if s != "Unknown"] + (["Unknown"] if "Unknown" in set(states.index.astype(str)) else [])
    regions = sorted(_df["FAA_REGION"].dropna().astype(str).unique(), key=lambda x: (x == "Unknown", x))
    a = _df[_df["DAMAGE"].notna() & _df["SPECIES_KNOWN"]]
    sp = a.groupby("SPECIES", observed=True)["DAMAGE"].agg(["size", "mean"])
    sp = sp[sp["size"] >= 300].sort_values("mean", ascending=False).head(15)          # fixed order -> stable click-to-filter
    return states, regions, list(sp.index.astype(str))


df = load_strikes()
ml = load_ml()
STATE_OPTS, REGION_OPTS, SPECIES_ORDER = static_lists(df)
YMIN, YMAX = int(df["YEAR"].min()), int(df["YEAR"].max())
N_ALL, N_ASSESSED, N_DAMAGING = len(df), int(df["DAMAGE"].notna().sum()), int((df["DAMAGE"] == 1).sum())


# ---------------------------------------------------------------------------------------------------------------------
# Formatting and small stats helpers
# ---------------------------------------------------------------------------------------------------------------------
def n_fmt(x) -> str:
    return f"{int(x):,}"


def p_fmt(x, d=1) -> str:
    if x is None or pd.isna(x):
        return "–"
    if 0 < abs(x) * 100 < 0.1:                          # tiny shares: keep enough digits to be non-zero
        d = 2
    return f"{x * 100:.{d}f}%"


def k_fmt(v) -> str:
    return f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}"


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion (95% by default). Vectorised; returns (low, high)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        den = 1 + z ** 2 / n
        centre = (p + z ** 2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def rate_table(d, by, min_assessed=1):
    g = d.groupby(by, observed=True).agg(strikes=("INDEX_NR", "size"), assessed=("DAMAGE", "count"), damaging=("DAMAGE", "sum"), serious=("SERIOUS", "sum"))
    g["rate"] = np.where(g["assessed"] >= min_assessed, g["damaging"] / g["assessed"].where(g["assessed"] > 0), np.nan)
    lo, hi = wilson(g["damaging"], g["assessed"])
    g["lo"], g["hi"] = lo, hi
    return g


def rgb_parts(rgb: str):
    return [int(x) for x in rgb.strip("rgb()").split(",")]


def text_on(rgb: str) -> str:
    r, g, b = rgb_parts(rgb)
    return "#ffffff" if (0.299 * r + 0.587 * g + 0.114 * b) < 150 else INK


# ---------------------------------------------------------------------------------------------------------------------
# Layout building blocks
# ---------------------------------------------------------------------------------------------------------------------
def spark_svg(values, color=BLUE, w=120, h=40) -> str:
    v = np.asarray([x for x in values if x is not None and not pd.isna(x)], float)
    if len(v) < 3:
        return ""
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or 1.0
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 4 - (v - lo) / span * (h - 10)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"2,{h - 2} " + pts + f" {w - 2},{h - 2}"
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg">'
            f'<polygon points="{area}" fill="{color}" opacity="0.14"/><polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/><circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3.2" fill="{color}" stroke="white" stroke-width="1.5"/></svg>')


def kpi(col, label, value, sub="", dmg=False, spark=None, delta=None):
    color = ORANGE if dmg else BLUE
    sp = f'<div class="kpi-spark">{spark_svg(spark, color)}</div>' if spark is not None and len(spark) else ""
    dl = f'<span class="delta">{delta}</span>' if delta else ""
    col.markdown(f'<div class="kpi" style="--accent:{color}"><div class="kpi-label">{label}</div><div class="kpi-row"><div class="kpi-value">{value}</div>{sp}</div>'
                 f'<div class="kpi-sub">{dl}{sub}</div></div>', unsafe_allow_html=True)


def ctitle(title, sub=""):
    st.markdown(f'<div class="ctitle">{title}</div>' + (f'<div class="csub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


@contextmanager
def card(title=None, sub=None):
    """A white rounded panel (styled in app.py) with an optional title."""
    ss["_card_n"] = ss.get("_card_n", 0) + 1
    with st.container(key=f"card_{ss['_card_n']}"):
        if title:
            ctitle(title, sub)
        yield


def takeaway(text, label="Key insight"):
    st.markdown(f'<div class="takeaway"><span class="tk-label">{label}</span>{text}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def style(fig, h=340, legend=False, **kw):
    layout = dict(template="plotly_white", height=h, margin=dict(l=6, r=6, t=10, b=6), showlegend=legend,
                  font=dict(family="Inter, Segoe UI, Helvetica Neue, Arial, sans-serif", size=13, color=INK),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=GRID))
    layout.update(kw)                                   # callers may override any default (e.g. margin)
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRID, tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


_WIDTH_API = "width" in inspect.signature(st.plotly_chart).parameters           # newer Streamlit: width="stretch"
_WIDE = {"width": "stretch"} if _WIDTH_API else {"use_container_width": True}


def show(fig, key=None, on_select=None):
    kw = dict(config={"displayModeBar": False}, key=key, **_WIDE)
    if on_select is not None:
        kw.update(on_select=on_select, selection_mode="points")
    return st.plotly_chart(fig, **kw)


def table(data, **kw):
    return st.dataframe(data, hide_index=True, **_WIDE, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# Filter state and click-to-filter
# ---------------------------------------------------------------------------------------------------------------------
ss = st.session_state


def init_state():
    """Session defaults. Called from app.py on every run: this module is imported once per server, not once per browser session."""
    ss.setdefault("map_v", 0)
    ss.setdefault("x_v", 0)
    for k in ("x_phase", "x_height", "x_species"):
        ss.setdefault(k, [])


def df_has_partial(d):
    return len(d) > 0 and int(d["YEAR"].max()) == YMAX


def clear_filters():
    ss["f_years"] = (YMIN, YMAX)
    ss["f_states"], ss["f_regions"] = [], []
    for k in ("x_phase", "x_height", "x_species"):
        ss[k] = []
    ss["map_v"] += 1                                    # new widget keys reset the charts' own selection state
    ss["x_v"] += 1


def clear_cross():
    for k in ("x_phase", "x_height", "x_species"):
        ss[k] = []
    ss["x_v"] += 1


def point_labels(widget_key, axis):
    sel = ss.get(widget_key)
    pts = []
    if sel:
        pts = (sel.get("selection") or {}).get("points", []) if hasattr(sel, "get") else []
    return [p.get(axis) for p in pts if p.get(axis) is not None]


def on_map_select():
    """Click (or shift-click / lasso) on the map -> state filter. The map trace that carries the hit points is remembered in session state."""
    style_ = ss.get("map_style", "Geographic")
    sel = ss.get(f"map_{style_}_{ss['map_v']}")
    pts = ((sel.get("selection") or {}).get("points", [])) if sel else []
    curve = ss.get("_map_curve", 0)
    idx = [p.get("point_index", p.get("point_number")) for p in pts if p.get("curve_number", 0) == curve]
    if style_ == "Tile grid":
        codes = TILE_CODES
    else:
        codes = load_geo()[3]
    ss["f_states"] = sorted({str(codes[i]) for i in idx if i is not None and 0 <= i < len(codes)})


def make_cross_cb(dim, axis):
    def _cb():
        ss[f"x_{dim}"] = [str(v) for v in point_labels(f"xc_{dim}_{ss['x_v']}", axis)]
    return _cb


def apply_global(d):
    yrs = ss.get("f_years", (YMIN, YMAX))
    m = d["YEAR"].between(yrs[0], yrs[1])
    if ss.get("f_states"):
        m &= d["STATE"].isin(ss["f_states"])
    if ss.get("f_regions"):
        m &= d["FAA_REGION"].isin(ss["f_regions"])
    return d[m]


def apply_cross(d, skip=None):
    for dim, col in (("phase", "PHASE"), ("height", "HEIGHT_BAND"), ("species", "SPECIES")):
        if dim != skip and ss.get(f"x_{dim}"):
            d = d[d[col].isin(ss[f"x_{dim}"])]
    return d


def active_chips(extra=()):
    chips = []
    yrs = ss.get("f_years", (YMIN, YMAX))
    if tuple(yrs) != (YMIN, YMAX):
        chips.append(f"{yrs[0]}–{yrs[1]}")
    if ss.get("f_states"):
        chips.append("State: " + ", ".join(ss["f_states"]))
    if ss.get("f_regions"):
        chips.append("FAA region: " + ", ".join(ss["f_regions"]))
    chips += list(extra)
    if chips:
        st.markdown('<div class="chips"><b>Filters</b>' + "".join(f"<span>{c}</span>" for c in chips) + "</div>", unsafe_allow_html=True)
