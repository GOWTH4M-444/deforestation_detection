"""
Sentinel-2 Deforestation Monitor
================================
Streamlit + geemap + Google Earth Engine + Plotly dashboard.

Run:        streamlit run app.py
Data:       drop GeoTIFFs / masks / metrics into ./data (auto-detected) or use the sidebar uploader.

Earth Engine authentication (first match wins)
  1. Streamlit secrets  -> .streamlit/secrets.toml
        EE_PROJECT = "my-cloud-project"
        [gee_service_account]            # the full service-account JSON key, as TOML
        type = "service_account"
        project_id = "..."
        private_key = "-----BEGIN PRIVATE KEY-----\\n...\\n-----END PRIVATE KEY-----\\n"
        client_email = "..."
        token_uri = "https://oauth2.googleapis.com/token"
  2. EARTHENGINE_TOKEN env var (contents of a credentials file) + EE_PROJECT env var
  3. Credentials stored by `earthengine authenticate` + EE_PROJECT env var / sidebar field

If Earth Engine is unreachable the app keeps working in "Local files" mode.
"""
from __future__ import annotations

import base64
import calendar
import html as htmllib
import io
import json
import math
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("USE_FOLIUM", "1")  # geemap must use its folium backend inside Streamlit

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from folium import plugins
from plotly.subplots import make_subplots
from PIL import Image

try:
    import ee
except Exception:  # pragma: no cover
    ee = None

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    RASTERIO_OK = True
except Exception:  # pragma: no cover
    RASTERIO_OK = False

try:
    import geemap.foliumap as geemap

    GEEMAP_OK = True
except Exception:  # pragma: no cover
    geemap = None
    GEEMAP_OK = False

st.set_page_config(
    page_title="Sentinel-2 Deforestation Monitor",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════
# 1. Constants
# ════════════════════════════════════════════════════════════════════════════
DATA_DIR = Path(os.environ.get("DASHBOARD_DATA_DIR", Path(__file__).resolve().parent / "data"))
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "s2_deforestation_uploads"

S2_SR = "COPERNICUS/S2_SR_HARMONIZED"
S2_CLOUD = "COPERNICUS/S2_CLOUD_PROBABILITY"
S2_BANDS = ["B2", "B3", "B4", "B8"]

NDVI_FOREST = 0.60        # NDVI >= this counts as forest canopy (Earth Engine path)
NDVI_LOSS_SCALE = 0.50    # a drop of this much NDVI maps to loss score 1.0
GLI_FOREST = 0.12         # visible-band greenness proxy cut-off (RGB-only rasters)
GLI_LOSS_SCALE = 0.20     # a drop of this much GLI maps to loss score 1.0
LOW_COVERAGE_PCT = 40.0   # years with less valid coverage than this are flagged

RGB_VIS = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000, "gamma": 1.3}
NDVI_PALETTE = ["#7f1d1d", "#b45309", "#eab308", "#84cc16", "#22c55e", "#14532d"]

C = dict(
    bg="#0a1420", panel="#112032", panel2="#16293f", line="#223a52", text="#e5edf5",
    muted="#8ea4ba", emerald="#10b981", emerald_hi="#34d399", forest="#0b5d46",
    red="#ef4444", amber="#f59e0b", slate="#64748b", sky="#38bdf8",
)

PRESETS: dict[str, tuple[float, float, float, float] | None] = {
    "SW Colombia: Cauca, Huila, Caquetá (default)": (-76.5, 2.0, -74.0, 4.0),
    "Caquetá, Colombian Amazon": (-75.8, 0.9, -74.0, 2.2),
    "Guaviare, Colombian Amazon": (-73.5, 1.5, -71.8, 3.0),
    "Rondônia, Brazil": (-63.5, -11.5, -61.0, -9.0),
    "Mato Grosso, Brazil": (-56.5, -12.5, -54.0, -10.5),
    "Riau, Sumatra": (101.0, 0.2, 102.7, 1.6),
    "Custom": None,
}
DEFAULT_BBOX = PRESETS["SW Colombia: Cauca, Huila, Caquetá (default)"]

ROLE_BASE, ROLE_COMP = "Baseline imagery", "Comparison imagery"
ROLE_PRED, ROLE_REF, ROLE_SKIP = "Prediction mask", "Reference mask", "Ignore"
ROLES = [ROLE_BASE, ROLE_COMP, ROLE_PRED, ROLE_REF, ROLE_SKIP]

WEIGHT_EXT = {".pt", ".pth", ".h5", ".keras", ".onnx", ".ckpt"}

# ════════════════════════════════════════════════════════════════════════════
# 2. Custom CSS
# ════════════════════════════════════════════════════════════════════════════
CSS_VARS = (
    f":root{{--bg:{C['bg']};--panel:{C['panel']};--panel-2:{C['panel2']};--line:{C['line']};"
    f"--text:{C['text']};--muted:{C['muted']};--em:{C['emerald']};--em-hi:{C['emerald_hi']};"
    f"--forest:{C['forest']};--red:{C['red']};--amber:{C['amber']};--sky:{C['sky']};}}"
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"] {background: var(--bg); color: var(--text); font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.3rem; padding-bottom: 3rem; max-width: 1560px;}
h1, h2, h3, h4 {font-family: 'Fraunces', Georgia, serif; letter-spacing: -0.01em; color: var(--text);}
p, li, label, span {color: inherit;}
a {color: var(--em-hi);}
:focus-visible {outline: 2px solid var(--em-hi) !important; outline-offset: 2px;}
::selection {background: rgba(16,185,129,.35);}

/* hero banner */
.hero {position: relative; overflow: hidden; display: flex; justify-content: space-between; align-items: center; gap: 28px; padding: 28px 32px; margin-bottom: 18px; border-radius: 20px; border: 1px solid var(--line);
  background: radial-gradient(900px 260px at 100% 0%, rgba(16,185,129,.22), transparent 65%), linear-gradient(135deg, #10263b 0%, #0b1a2a 58%, #0a2b26 100%); box-shadow: 0 22px 44px rgba(0,0,0,.38);}
.hero::before {content: ""; position: absolute; inset: 0; pointer-events: none; background: repeating-radial-gradient(circle at 90% 135%, transparent 0 20px, rgba(52,211,153,.10) 20px 21px); -webkit-mask-image: linear-gradient(90deg, transparent 20%, #000 80%); mask-image: linear-gradient(90deg, transparent 20%, #000 80%);}
.hero > * {position: relative;}
.hero h1 {font-size: 2.15rem; font-weight: 600; margin: 0; line-height: 1.15;}
.hero p {color: var(--muted); margin: .45rem 0 0; max-width: 64ch; font-size: .98rem; line-height: 1.5;}
.pill {display: inline-flex; align-items: center; gap: 10px; padding: 9px 16px; border-radius: 999px; font-size: .85rem; font-weight: 500; white-space: nowrap; border: 1px solid; transition: transform .18s ease, box-shadow .18s ease; cursor: default;}
.pill:hover {transform: scale(1.04); box-shadow: 0 8px 22px rgba(0,0,0,.35);}
.pill:active {transform: scale(.97);}
.pill .dot {width: 9px; height: 9px; border-radius: 50%; background: currentColor;}
.pill.ok {color: var(--em-hi); border-color: rgba(52,211,153,.45); background: rgba(16,185,129,.12);}
.pill.ok .dot {animation: pulse 2.6s ease-out infinite;}
.pill.warn {color: var(--amber); border-color: rgba(245,158,11,.45); background: rgba(245,158,11,.10);}
@keyframes pulse {0% {box-shadow: 0 0 0 0 rgba(52,211,153,.55);} 70% {box-shadow: 0 0 0 9px rgba(52,211,153,0);} 100% {box-shadow: 0 0 0 0 rgba(52,211,153,0);}}

/* sidebar */
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0d1c2c 0%, #091320 100%); border-right: 1px solid var(--line);}
[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
.side-title {font-family: 'Fraunces', Georgia, serif; font-size: 1.12rem; font-weight: 600; color: var(--text); margin: 1.1rem 0 .4rem; padding-bottom: .35rem; border-bottom: 1px solid var(--line);}
.side-note {color: var(--muted); font-size: .8rem; line-height: 1.45; margin: .1rem 0 .5rem;}
[data-testid="stWidgetLabel"] p {color: var(--muted); font-size: .83rem; font-weight: 500;}
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {background: var(--panel) !important; border-color: var(--line) !important; border-radius: 10px !important; transition: border-color .2s ease, box-shadow .2s ease;}
div[data-baseweb="input"]:focus-within > div, div[data-baseweb="select"]:focus-within > div {border-color: var(--em) !important; box-shadow: 0 0 0 3px rgba(16,185,129,.18);}
[data-testid="stSlider"] [role="slider"] {box-shadow: 0 0 0 4px rgba(16,185,129,.2); transition: transform .15s ease;}
[data-testid="stSlider"] [role="slider"]:hover {transform: scale(1.18);}
[data-testid="stFileUploaderDropzone"] {background: var(--panel); border: 1.5px dashed #2f5272; border-radius: 14px; transition: border-color .2s ease, background .2s ease, transform .2s ease;}
[data-testid="stFileUploaderDropzone"]:hover {border-color: var(--em); background: var(--panel-2); transform: scale(1.01);}
[data-testid="stExpander"] {border: 1px solid var(--line) !important; border-radius: 12px !important; background: rgba(17,32,50,.55);}

/* buttons */
[data-testid^="stBaseButton"], .stButton > button, .stDownloadButton > button {border-radius: 11px; border: 1px solid var(--line); background: var(--panel-2); color: var(--text); font-weight: 500; transition: transform .18s ease, box-shadow .18s ease, background .18s ease, border-color .18s ease;}
[data-testid^="stBaseButton"]:hover, .stButton > button:hover, .stDownloadButton > button:hover {transform: translateY(-1px) scale(1.03); border-color: var(--em); box-shadow: 0 10px 22px rgba(16,185,129,.20); color: var(--text);}
[data-testid^="stBaseButton"]:active, .stButton > button:active, .stDownloadButton > button:active {transform: scale(.96); box-shadow: none;}
[data-testid="stBaseButton-primary"] {background: linear-gradient(135deg, #0d8f6b, #10b981); border-color: transparent; color: #04140d; font-weight: 600;}
[data-testid="stBaseButton-primary"]:hover {color: #04140d;}
.stDownloadButton > button {width: 100%;}

/* tabs */
.stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid var(--line);}
.stTabs [data-baseweb="tab"] {height: 48px; padding: 0 20px; border-radius: 12px 12px 0 0; color: var(--muted); font-weight: 500; transition: color .2s ease, background .2s ease, transform .15s ease;}
.stTabs [data-baseweb="tab"]:hover {color: var(--text); background: rgba(16,185,129,.09); transform: translateY(-1px);}
.stTabs [data-baseweb="tab"]:active {transform: scale(.97);}
.stTabs [aria-selected="true"] {color: var(--em-hi) !important; background: linear-gradient(180deg, rgba(16,185,129,.15), transparent);}
.stTabs [data-baseweb="tab-highlight"] {background: var(--em-hi); height: 3px; border-radius: 3px;}
.stTabs [data-baseweb="tab-border"] {background: transparent;}

/* KPI + chips + cards */
.kpi {position: relative; overflow: hidden; background: linear-gradient(180deg, var(--panel-2), var(--panel)); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px 16px 24px; box-shadow: 0 12px 26px rgba(0,0,0,.38), inset 0 1px 0 rgba(255,255,255,.04); transition: transform .22s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease, border-color .22s ease; cursor: default; height: 100%;}
.kpi::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--accent, var(--em));}
.kpi:hover {transform: translateY(-3px) scale(1.025); border-color: var(--accent, var(--em)); box-shadow: 0 20px 36px rgba(0,0,0,.5);}
.kpi:active {transform: scale(.985);}
.kpi-label {color: var(--muted); font-size: .84rem; font-weight: 500;}
.kpi-value {font-family: 'Fraunces', Georgia, serif; font-size: 2.15rem; font-weight: 600; line-height: 1.15; margin-top: 6px; font-feature-settings: "lnum" 1, "tnum" 1; font-variant-numeric: lining-nums tabular-nums;}
.kpi-unit {font-family: 'IBM Plex Sans', sans-serif; font-size: .9rem; color: var(--muted); margin-left: 7px; font-weight: 500;}
.kpi-sub {color: var(--muted); font-size: .8rem; margin-top: 5px; line-height: 1.4;}
.chip {display: inline-block; padding: 7px 14px; margin: 0 8px 8px 0; border-radius: 999px; background: rgba(17,32,50,.9); border: 1px solid var(--line); font-size: .84rem; color: var(--muted); transition: transform .18s ease, border-color .18s ease; cursor: default;}
.chip:hover {transform: scale(1.04); border-color: var(--em);}
.chip b {color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums;}
.badge {display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .76rem; font-weight: 600; vertical-align: middle;}
.badge.ok {background: rgba(16,185,129,.16); color: var(--em-hi);}
.badge.warn {background: rgba(245,158,11,.16); color: var(--amber);}
.badge.info {background: rgba(56,189,248,.14); color: var(--sky);}
.empty {border: 1.5px dashed #2f5272; border-radius: 16px; padding: 22px 26px; color: var(--muted); background: rgba(17,32,50,.55); line-height: 1.6;}
.empty b {color: var(--text);}
.section-h {font-family: 'Fraunces', Georgia, serif; font-size: 1.25rem; font-weight: 600; margin: 1.3rem 0 .6rem;}
[data-testid="stPlotlyChart"] {background: linear-gradient(180deg, var(--panel), #0f1d2d); border: 1px solid var(--line); border-radius: 16px; padding: 8px 8px 2px; box-shadow: 0 12px 26px rgba(0,0,0,.34); transition: transform .22s ease, box-shadow .22s ease, border-color .22s ease;}
[data-testid="stPlotlyChart"]:hover {transform: translateY(-2px) scale(1.004); border-color: #2f5272; box-shadow: 0 18px 34px rgba(0,0,0,.45);}
iframe {border-radius: 16px; border: 1px solid var(--line) !important; box-shadow: 0 14px 30px rgba(0,0,0,.4);}
[data-testid="stAlert"] {border-radius: 12px;}
@media (max-width: 900px) {.hero {flex-direction: column; align-items: flex-start; padding: 22px;} .hero h1 {font-size: 1.7rem;}}
@media (prefers-reduced-motion: reduce) {*, *::before, *::after {transition: none !important; animation: none !important;}}
"""


def inject_css() -> None:
    css = "\n".join(line for line in (CSS_VARS + "\n" + CSS).splitlines() if line.strip())
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# 3. Small helpers
# ════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Asset:
    path: str
    name: str
    kind: str            # "imagery" | "mask"
    year: int | None
    size_mb: float
    mtime: float
    res_deg: float
    bounds: tuple
    width: int
    height: int


@dataclass(frozen=True)
class Params:
    source: str          # "local" | "ee" | "none"
    bbox: tuple
    boundary: str | None
    base_range: tuple
    comp_range: tuple
    year_range: tuple
    scrub_year: int
    max_cloud: int
    conf: float
    forest_thr: float
    scale: int
    grid_px: int


def esc(s) -> str:
    return htmllib.escape(str(s))


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(x)


def fmt_int(x) -> str:
    return f"{x:,.0f}" if finite(x) else "—"


def fmt_pct(x, d: int = 1) -> str:
    return f"{x:,.{d}f}" if finite(x) else "—"


def fmt_signed(x, d: int = 0) -> str:
    if not finite(x):
        return "—"
    return ("+" if x > 0 else "−" if x < 0 else "") + f"{abs(x):,.{d}f}"


def kpi_card(label: str, value: str, unit: str = "", sub: str = "", accent: str = "var(--em)") -> str:
    unit_html = f'<span class="kpi-unit">{unit}</span>' if unit else ""
    return (f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}{unit_html}</div><div class="kpi-sub">{sub}</div></div>')


def embed_html(markup: str, height: int) -> None:
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:  # older Streamlit
        components.html(markup, height=height)


def season_of(rng: tuple) -> tuple:
    return (rng[0].month, rng[0].day, rng[1].month, rng[1].day)


def season_window(year: int, season: tuple) -> tuple[str, str]:
    """ISO (start, end-exclusive) for a recurring month/day window in `year`."""
    sm, sd, em, ed = season
    start = date(year, sm, min(sd, calendar.monthrange(year, sm)[1]))
    ey = year if (em, ed) >= (sm, sd) else year + 1
    end = date(ey, em, min(ed, calendar.monthrange(ey, em)[1]))
    return start.isoformat(), (end + timedelta(days=1)).isoformat()


def range_window(rng: tuple) -> tuple[str, str]:
    return rng[0].isoformat(), (rng[1] + timedelta(days=1)).isoformat()


def range_label(rng: tuple) -> str:
    a, b = rng
    if a.year == b.year and a.month == b.month:
        return f"{a.strftime('%b')} {a.day}–{b.day}, {a.year}"
    if a.year == b.year:
        return f"{a.strftime('%b')}–{b.strftime('%b')} {a.year}"
    return f"{a.strftime('%b %Y')} – {b.strftime('%b %Y')}"


def year_from_name(name: str) -> int | None:
    m = re.search(r"(?<!\d)(20[0-3]\d)(?!\d)", name)
    return int(m.group(1)) if m else None


def pixel_area_ha(bbox: tuple, W: int, H: int) -> np.ndarray:
    """Authalic-sphere area (ha) of every pixel row for a lon/lat grid; shape (H, 1)."""
    w, s, e, n = bbox
    R = 6371007.2
    lat = np.radians(np.linspace(n, s, H + 1))
    band = R ** 2 * math.radians(e - w) / W * (np.sin(lat[:-1]) - np.sin(lat[1:]))
    return (band / 1e4).astype("float32")[:, None]


def grid_for(bbox: tuple, grid_px: int, res_deg: float) -> tuple[int, int]:
    w, s, e, n = bbox
    dx, dy = e - w, n - s
    if dx >= dy:
        W0, H0 = grid_px, max(8, round(grid_px * dy / dx))
    else:
        W0, H0 = max(8, round(grid_px * dx / dy)), grid_px
    f = min(1.0, math.ceil(dx / res_deg) / W0, math.ceil(dy / res_deg) / H0)  # never upsample
    return max(8, int(W0 * f)), max(8, int(H0 * f))


# ════════════════════════════════════════════════════════════════════════════
# 4. Earth Engine
# ════════════════════════════════════════════════════════════════════════════
def _secret(key: str, default=None):
    try:
        return st.secrets[key]
    except Exception:
        return default


@st.cache_resource(show_spinner=False)
def init_earth_engine(project: str) -> dict:
    """Initialise Earth Engine once per process. Never raises; returns a status dict."""
    if ee is None:
        return {"ok": False, "method": "none", "project": project,
                "message": "The earthengine-api package is not installed. Run: pip install earthengine-api"}
    project = project or os.environ.get("EE_PROJECT") or _secret("EE_PROJECT") or ""
    errors: list[str] = []

    sa = _secret("gee_service_account")
    if sa:
        try:
            from google.oauth2 import service_account

            info = dict(sa)
            creds = service_account.Credentials.from_service_account_info(info, scopes=list(ee.oauth.SCOPES))
            proj = project or info.get("project_id")
            ee.Initialize(creds, project=proj)
            ee.Number(1).getInfo()
            return {"ok": True, "method": "service account", "project": proj, "message": ""}
        except Exception as exc:
            errors.append(f"Service account failed: {exc}")

    token = os.environ.get("EARTHENGINE_TOKEN")
    if token:
        try:
            cred_path = Path(ee.oauth.get_credentials_path())
            cred_path.parent.mkdir(parents=True, exist_ok=True)
            cred_path.write_text(token)
        except Exception as exc:
            errors.append(f"Could not write EARTHENGINE_TOKEN credentials: {exc}")

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
        ee.Number(1).getInfo()
        return {"ok": True, "method": "stored credentials", "project": project or "default", "message": ""}
    except Exception as exc:
        errors.append(f"Stored credentials failed: {exc}")

    hint = ("Set a Cloud project (EE_PROJECT or the sidebar field), then either run `earthengine authenticate` "
            "locally or add a service account under [gee_service_account] in .streamlit/secrets.toml.")
    return {"ok": False, "method": "none", "project": project, "message": " ".join(errors) + " " + hint}


def ee_region(bbox: tuple, boundary: str | None):
    if boundary:
        return ee.Geometry(json.loads(boundary))
    return ee.Geometry.Rectangle(list(bbox), proj="EPSG:4326", geodesic=False)


def s2_composite(region, start: str, end: str, max_cloud: int):
    """Median Sentinel-2 SR composite, clouds removed with COPERNICUS/S2_CLOUD_PROBABILITY."""
    col = (ee.ImageCollection(S2_SR).filterBounds(region).filterDate(start, end)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 90)))
    probs = ee.ImageCollection(S2_CLOUD).filterBounds(region).filterDate(start, end)
    joined = ee.Join.saveFirst("cloud_prob").apply(
        primary=col, secondary=probs,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"))

    def _mask(img):
        img = ee.Image(img)
        prob = ee.Image(img.get("cloud_prob")).select("probability")
        return img.select(S2_BANDS).updateMask(prob.lt(max_cloud)).toFloat()

    masked = ee.ImageCollection(joined).map(_mask)
    # A fully-masked placeholder keeps the collection non-empty so empty periods yield masked pixels, not errors.
    blank = ee.Image.constant([0, 0, 0, 0]).rename(S2_BANDS).toFloat().updateMask(ee.Image.constant(0))
    return masked.merge(ee.ImageCollection([blank])).median()


def ndvi_of(img):
    return img.normalizedDifference(["B8", "B4"]).rename("NDVI")


def ee_change_images(region, b0, b1, c0, c1, max_cloud, conf, forest_thr) -> dict:
    base = s2_composite(region, b0, b1, max_cloud)
    comp = s2_composite(region, c0, c1, max_cloud)
    bn, cn = ndvi_of(base), ndvi_of(comp)
    both = bn.mask().And(cn.mask())
    forest_b = bn.gte(forest_thr).updateMask(both)
    forest_c = cn.gte(forest_thr).updateMask(both)
    score = bn.subtract(cn).divide(NDVI_LOSS_SCALE).clamp(0, 1).updateMask(forest_b)
    return dict(
        base=base, comp=comp, base_ndvi=bn, comp_ndvi=cn, both=both, forest_b=forest_b, forest_c=forest_c,
        score=score, cleared=score.gte(conf), degraded=score.gte(conf / 2).And(score.lt(conf)),
        intact=score.lt(conf / 2),
    )


def _url(image) -> str:
    return image.getMapId({})["tile_fetcher"].url_format


@st.cache_data(show_spinner=False, ttl=2700, max_entries=16)
def ee_tile_urls(bbox, boundary, b0, b1, c0, c1, max_cloud, conf, forest_thr, view) -> dict:
    region = ee_region(bbox, boundary)
    im = ee_change_images(region, b0, b1, c0, c1, max_cloud, conf, forest_thr)
    nd_vis = {"min": 0.0, "max": 0.9, "palette": NDVI_PALETTE}
    if view == "NDVI":
        left, right = im["base_ndvi"].visualize(**nd_vis), im["comp_ndvi"].visualize(**nd_vis)
    elif view == "Deforestation overlay":
        tint = im["forest_b"].selfMask().visualize(palette=["#10b981", "#10b981"], opacity=0.38)
        deg = im["degraded"].selfMask().visualize(palette=["#f59e0b", "#f59e0b"], opacity=0.85)
        clr = im["cleared"].selfMask().visualize(palette=["#ef4444", "#ef4444"], opacity=0.92)
        left = im["base"].visualize(**RGB_VIS).blend(tint)
        right = im["comp"].visualize(**RGB_VIS).blend(deg).blend(clr)
    else:
        left, right = im["base"].visualize(**RGB_VIS), im["comp"].visualize(**RGB_VIS)
    return {"left": _url(left), "right": _url(right)}


def _reduce_ha(image, region, scale: int) -> dict:
    return image.reduceRegion(reducer=ee.Reducer.sum(), geometry=region, scale=scale,
                              maxPixels=1e13, bestEffort=True, tileScale=4).getInfo()


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def ee_stats(bbox, boundary, b0, b1, c0, c1, max_cloud, conf, forest_thr, scale) -> dict:
    region = ee_region(bbox, boundary)
    im = ee_change_images(region, b0, b1, c0, c1, max_cloud, conf, forest_thr)
    area = ee.Image.pixelArea().divide(1e4)
    stack = ee.Image.cat([
        area.rename("aoi"),
        area.updateMask(im["both"]).rename("analyzed"),
        area.updateMask(im["forest_b"]).rename("forest_base"),
        area.updateMask(im["forest_c"]).rename("forest_comp"),
        area.updateMask(im["cleared"]).rename("cleared"),
        area.updateMask(im["degraded"]).rename("degraded"),
        area.updateMask(im["intact"]).rename("intact"),
    ])
    r = {k: float(v or 0.0) for k, v in _reduce_ha(stack, region, scale).items()}
    return build_stats("ee", r["aoi"], r["analyzed"], r["forest_base"], r["forest_comp"],
                       r["cleared"], r["degraded"], r["intact"], has_change=True)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def ee_trend(bbox, boundary, season, y0, y1, max_cloud, conf, forest_thr, scale) -> pd.DataFrame:
    region = ee_region(bbox, boundary)
    area = ee.Image.pixelArea().divide(1e4)
    years = list(range(y0, y1 + 1))
    nd = {y: ndvi_of(s2_composite(region, *season_window(y, season), max_cloud)) for y in years}
    bands = [area.rename("aoi")]
    for y in years:
        bands.append(area.updateMask(nd[y].mask()).rename(f"valid_{y}"))
        bands.append(area.updateMask(nd[y].gte(forest_thr)).rename(f"forest_{y}"))
        if y > y0:
            p = nd[y - 1]
            score = p.subtract(nd[y]).divide(NDVI_LOSS_SCALE).clamp(0, 1).updateMask(p.gte(forest_thr))
            bands.append(area.updateMask(score.gte(conf)).rename(f"loss_{y}"))
    r = _reduce_ha(ee.Image.cat(bands), region, scale)
    aoi = float(r.get("aoi") or 0.0)
    rows = []
    for y in years:
        valid = float(r.get(f"valid_{y}") or 0.0)
        rows.append(dict(year=y, forest_ha=float(r.get(f"forest_{y}") or 0.0), valid_ha=valid,
                         coverage_pct=100 * valid / aoi if aoi else 0.0,
                         loss_ha=float(r.get(f"loss_{y}") or 0.0) if y > y0 else np.nan))
    df = pd.DataFrame(rows)
    df["low_coverage"] = df["coverage_pct"] < LOW_COVERAGE_PCT
    return df


# ════════════════════════════════════════════════════════════════════════════
# 5. Local rasters (uploaded or ./data)
# ════════════════════════════════════════════════════════════════════════════
def build_stats(source, aoi, analyzed, forest_b, forest_c, cleared, degraded, intact, has_change) -> dict:
    nan = float("nan")
    s = dict(source=source, has_change=has_change, aoi_ha=aoi, analyzed_ha=analyzed,
             coverage_pct=100 * analyzed / aoi if aoi else nan, forest_comp_ha=forest_c)
    if has_change:
        s.update(forest_base_ha=forest_b, cleared_ha=cleared, degraded_ha=degraded, intact_ha=intact,
                 nonforest_ha=max(analyzed - forest_b, 0.0),
                 loss_pct=100 * cleared / forest_b if forest_b else nan,
                 net_ha=forest_c - forest_b, net_pct=100 * (forest_c - forest_b) / forest_b if forest_b else nan)
    else:
        s.update(forest_base_ha=nan, cleared_ha=nan, degraded_ha=nan, intact_ha=forest_c,
                 nonforest_ha=max(analyzed - forest_c, 0.0), loss_pct=nan, net_ha=nan, net_pct=nan)
    return s


@st.cache_data(show_spinner=False)
def peek_raster(path: str, mtime: float) -> dict:
    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise ValueError("no coordinate reference system")
        b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        return dict(width=ds.width, height=ds.height, bounds=tuple(b),
                    res_deg=(b[2] - b[0]) / ds.width, kind="imagery" if ds.count >= 3 else "mask")


def scan_rasters(session_dir: Path) -> tuple[list[Asset], list[str]]:
    assets, problems, seen = [], [], set()
    for folder in (DATA_DIR, session_dir):
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in {".tif", ".tiff"} or not p.is_file() or str(p.resolve()) in seen:
                continue
            seen.add(str(p.resolve()))
            try:
                stt = p.stat()
                pk = peek_raster(str(p), stt.st_mtime)
                assets.append(Asset(str(p), p.name, pk["kind"], year_from_name(p.name), stt.st_size / 1e6,
                                    stt.st_mtime, pk["res_deg"], pk["bounds"], pk["width"], pk["height"]))
            except Exception as exc:
                problems.append(f"{p.name}: {exc}")
    return assets, problems


def save_uploads(files, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        dest = folder / Path(f.name).name
        if not dest.exists() or dest.stat().st_size != f.size:
            with open(dest, "wb") as fh:
                fh.write(f.getbuffer())
        out.append(dest)
    return out


@st.cache_data(show_spinner=False)
def load_boundary(path: str, mtime: float) -> dict:
    import geopandas as gpd
    from shapely.geometry import mapping

    gdf = gpd.read_file(f"zip://{path}" if path.lower().endswith(".zip") else path)
    gdf = gdf.set_crs(4326) if gdf.crs is None else gdf.to_crs(4326)
    geom = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.unary_union
    geom = geom.simplify(0.0005, preserve_topology=True)
    return dict(geojson=json.dumps(mapping(geom)), bounds=tuple(round(v, 5) for v in geom.bounds), n=len(gdf))


@st.cache_data(show_spinner=False, max_entries=8)
def boundary_mask(boundary: str | None, bbox: tuple, W: int, H: int) -> np.ndarray:
    if not boundary:
        return np.ones((H, W), dtype=bool)
    from rasterio.features import rasterize

    w, s, e, n = bbox
    return rasterize([(json.loads(boundary), 1)], out_shape=(H, W), transform=from_bounds(w, s, e, n, W, H),
                     fill=0, dtype="uint8").astype(bool)


@st.cache_resource(show_spinner=False, max_entries=24)
def read_on_grid(path: str, mtime: float, bbox: tuple, W: int, H: int, kind: str) -> np.ndarray:
    """Read any raster onto the common lon/lat analysis grid (reprojecting + resampling as needed)."""
    w, s, e, n = bbox
    tf = from_bounds(w, s, e, n, W, H)
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{Path(path).name} has no CRS. Assign one (EPSG:4326 recommended) and re-upload.")
        vrt_kw = dict(crs="EPSG:4326", transform=tf, width=W, height=H)
        if kind == "imagery":
            idx = [1, 2, 3]
            with WarpedVRT(src, resampling=Resampling.average, src_nodata=0, nodata=0, **vrt_kw) as vrt:
                arr = vrt.read(idx)          # colours averaged over valid source pixels only
            with WarpedVRT(src, resampling=Resampling.average, **vrt_kw) as vrt:
                plain = vrt.read(idx)        # zeros included -> plain/valid-only ratio = valid fraction
            frac = plain.astype("float32").sum(0) / np.maximum(arr.astype("float32").sum(0), 1.0)
            arr[:, frac < 0.5] = 0           # majority-masked pixels count as no-data (keeps area unbiased)
        else:
            with WarpedVRT(src, resampling=Resampling.bilinear, **vrt_kw) as vrt:
                arr = vrt.read([1])
        nd = src.nodata
    if kind == "imagery":
        if arr.dtype != np.uint8:  # 16-bit reflectance etc.: percentile-stretch into display range
            invalid = arr.max(0) <= 0
            v = arr[:, ~invalid]
            lo, hi = np.percentile(v, [2, 98]) if v.size else (0, 1)
            arr = (np.clip((arr.astype("float32") - lo) / max(hi - lo, 1e-6), 0, 1) * 254 + 1).astype("uint8")
            arr[:, invalid] = 0
        return arr
    arr = arr[0].astype("float32")
    if nd is not None and not np.isnan(nd):
        arr[arr == nd] = 0
    return arr


def normalise_mask(a: np.ndarray) -> np.ndarray:
    """Probability 0-1, binary 0/1 or 0-255 raster -> probability 0-1."""
    a = np.nan_to_num(a.astype("float32"))
    mx = float(a.max()) if a.size else 0.0
    if mx > 1.0 + 1e-6:
        a = a / (255.0 if mx <= 255 else mx)
    return np.clip(a, 0, 1)


def gli(rgb: np.ndarray) -> np.ndarray:
    """Green Leaf Index (2G-R-B)/(2G+R+B): visible-band greenness proxy. NaN where masked / residual cloud."""
    r, g, b = rgb.astype("float32")
    den = 2 * g + r + b
    out = np.where(den > 0, (2 * g - r - b) / np.maximum(den, 1), np.nan).astype("float32")
    out[(rgb.max(0) == 0) | (rgb.min(0) > 170)] = np.nan  # cloud-masked or still-bright cloud
    return out


def classify_local(b_idx, c_idx, prob, forest_thr, conf, inside):
    """Class codes: 0 invalid, 1 non-forest, 2 intact, 3 degraded, 4 cleared."""
    valid = np.isfinite(c_idx)
    forest_b = None
    has_change = b_idx is not None or prob is not None
    if b_idx is not None:
        valid &= np.isfinite(b_idx)
        score = np.clip((np.nan_to_num(b_idx) - np.nan_to_num(c_idx)) / GLI_LOSS_SCALE, 0, 1)
        forest_b = valid & (b_idx >= forest_thr)
        if prob is not None:
            score = prob
    elif prob is not None:
        score = prob
        forest_b = valid & ((c_idx >= forest_thr) | (prob >= conf))  # predicted loss was forest before
    valid &= inside
    forest_c = valid & (c_idx >= forest_thr)
    classes = np.zeros(c_idx.shape, np.uint8)
    classes[valid] = 1
    if has_change:
        forest_b &= valid
        classes[forest_b & (score < conf / 2)] = 2
        classes[forest_b & (score >= conf / 2) & (score < conf)] = 3
        classes[forest_b & (score >= conf)] = 4
    else:
        classes[forest_c] = 2
    return classes, valid, forest_b, forest_c, has_change


@st.cache_resource(show_spinner=False, max_entries=3)
def compute_local(base, comp, pred, ref, bbox, boundary, W, H, forest_thr, conf) -> dict:
    """base/comp/pred/ref are (path, mtime) tuples or None."""
    def rd(a, kind):
        return read_on_grid(a[0], a[1], bbox, W, H, kind) if a else None

    b_rgb, c_rgb = rd(base, "imagery"), rd(comp, "imagery")
    if c_rgb is None:
        b_rgb, c_rgb = None, b_rgb          # single image: treat it as the comparison scene
    prob = normalise_mask(rd(pred, "mask")) if pred else None
    refm = normalise_mask(rd(ref, "mask")) if ref else None
    inside = boundary_mask(boundary, bbox, W, H)
    c_idx = gli(c_rgb)
    b_idx = gli(b_rgb) if b_rgb is not None else None
    classes, valid, forest_b, forest_c, has_change = classify_local(b_idx, c_idx, prob, forest_thr, conf, inside)
    A = np.broadcast_to(pixel_area_ha(bbox, W, H), classes.shape)
    ha = lambda m: float(A[m].sum())  # noqa: E731
    forest_c_ha = ha(forest_c)
    if prob is not None and forest_b is not None:
        # Model-driven detection: keep the KPIs coherent. Forest now = baseline forest - model-detected clearing
        # + regrowth seen in the imagery, so "net change" equals regrowth minus detected deforestation.
        gain = np.zeros_like(forest_c)
        if b_idx is not None:  # regrowth needs a real increase, not just a threshold flip
            gain = forest_c & ~forest_b & ((np.nan_to_num(c_idx) - np.nan_to_num(b_idx)) / GLI_LOSS_SCALE >= conf)
        forest_c_ha = ha(forest_b) - ha(classes == 4) + ha(gain)
    stats = build_stats(
        "local", ha(inside), ha(valid), ha(forest_b) if has_change else float("nan"), forest_c_ha,
        ha(classes == 4), ha(classes == 3), ha(classes == 2), has_change)
    return dict(stats=stats, classes=classes, valid=valid, forest_b=forest_b, c_rgb=c_rgb, b_rgb=b_rgb,
                c_idx=c_idx, b_idx=b_idx, prob=prob, ref=refm, inside=inside, has_pair=b_rgb is not None)


@st.cache_data(show_spinner=False, max_entries=4)
def local_trend(series, bbox, boundary, W, H, forest_thr, conf) -> pd.DataFrame:
    """series: tuple of (year, path, mtime)."""
    inside = boundary_mask(boundary, bbox, W, H)
    A = np.broadcast_to(pixel_area_ha(bbox, W, H), (H, W))
    aoi = float(A[inside].sum())
    rows, prev_idx, prev_year = [], None, None
    for year, path, mtime in sorted(series):
        idx = gli(read_on_grid(path, mtime, bbox, W, H, "imagery"))
        idx[~inside] = np.nan
        valid = np.isfinite(idx)
        loss = np.nan
        if prev_idx is not None:
            score = np.clip((np.nan_to_num(prev_idx) - np.nan_to_num(idx)) / GLI_LOSS_SCALE, 0, 1)
            pair = np.isfinite(prev_idx) & valid & (prev_idx >= forest_thr)
            loss = float(A[pair & (score >= conf)].sum())
        rows.append(dict(year=year, forest_ha=float(A[valid & (idx >= forest_thr)].sum()),
                         valid_ha=float(A[valid].sum()), coverage_pct=100 * float(A[valid].sum()) / aoi if aoi else 0,
                         loss_ha=loss, since_year=prev_year))
        prev_idx, prev_year = idx, year
    df = pd.DataFrame(rows)
    df["low_coverage"] = df["coverage_pct"] < LOW_COVERAGE_PCT
    return df


# ── overlay rendering ───────────────────────────────────────────────────────
def to_uri(rgba: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    opts = {"quality": 86, "method": 4} if fmt == "WEBP" else {"optimize": True}
    Image.fromarray(rgba, "RGBA").save(buf, format=fmt, **opts)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def rgb_overlay(rgb: np.ndarray) -> str:
    alpha = ((rgb.max(0) > 0) * 255).astype("uint8")
    return to_uri(np.dstack([np.moveaxis(rgb, 0, -1), alpha]), "WEBP")


def greenness_overlay(idx: np.ndarray) -> str:
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    cols = np.array([(127, 29, 29), (180, 83, 9), (234, 179, 8), (132, 204, 22), (20, 83, 45)], dtype="float32")
    t = np.clip((np.nan_to_num(idx, nan=0.0) + 0.05) / 0.35, 0, 1)
    rgb = np.stack([np.interp(t, stops, cols[:, i]) for i in range(3)], -1).astype("uint8")
    alpha = (np.isfinite(idx) * 235).astype("uint8")
    return to_uri(np.dstack([rgb, alpha]), "WEBP")


def class_overlay(classes: np.ndarray, forest_only: np.ndarray | None = None) -> str:
    rgba = np.zeros(classes.shape + (4,), np.uint8)
    if forest_only is not None:
        rgba[forest_only] = (16, 185, 129, 105)
    else:
        rgba[classes == 2] = (16, 185, 129, 95)
        rgba[classes == 3] = (245, 158, 11, 205)
        rgba[classes == 4] = (239, 68, 68, 240)
    return to_uri(rgba, "PNG")


# ════════════════════════════════════════════════════════════════════════════
# 6. Maps
# ════════════════════════════════════════════════════════════════════════════
MAP_CSS = """<style>
.lg{position:absolute;left:12px;bottom:30px;z-index:1200;background:rgba(10,20,32,.92);color:#e5edf5;border:1px solid #223a52;border-radius:12px;padding:10px 14px;font:500 12px/1.9 'IBM Plex Sans',system-ui,sans-serif;box-shadow:0 8px 22px rgba(0,0,0,.45)}
.lg b{display:block;font-size:12.5px;margin-bottom:2px}
.lg i{display:inline-block;width:13px;height:13px;border-radius:3px;margin-right:8px;vertical-align:-2px;border:1px solid rgba(255,255,255,.25)}
.tag{position:absolute;top:12px;z-index:1200;background:rgba(10,20,32,.92);color:#e5edf5;border:1px solid #223a52;border-radius:10px;padding:6px 12px;font:600 12.5px 'IBM Plex Sans',system-ui,sans-serif;box-shadow:0 6px 18px rgba(0,0,0,.4)}
.tag span{color:#8ea4ba;font-weight:500}
.leaflet-container{background:#0a1420}
</style>"""


def legend_html(mode: str, proxy: bool = False, title: str = "Greenness") -> str:
    """mode: 'classes' (forest / degraded / deforestation), 'ramp' (continuous greenness or NDVI), 'none'."""
    hatch = ("repeating-linear-gradient(45deg,#0a1420 0 3px,#223a52 3px 6px)", "Cloud-masked / no data")
    row = lambda c, t: f'<div><i style="background:{c}"></i>{t}</div>'  # noqa: E731
    if mode == "classes":
        items = "".join(row(c, t) for c, t in [("#10b981", "Intact forest"), ("#f59e0b", "Degraded (moderate loss)"),
                                               ("#ef4444", "Detected deforestation"), hatch])
    elif mode == "ramp":
        ramp = "linear-gradient(90deg,#7f1d1d,#b45309,#eab308,#84cc16,#14532d)"
        items = (f'<div>{esc(title)}</div><div style="width:170px;height:10px;border-radius:5px;background:{ramp};margin:2px 0 0"></div>'
                 '<div style="display:flex;justify-content:space-between;font-size:11px;color:#8ea4ba;line-height:1.5"><span>bare / dry</span><span>dense green</span></div>'
                 + row(*hatch))
    else:
        items = row(*hatch)
    note = '<div style="color:#8ea4ba;font-size:11px;line-height:1.4;margin-top:4px">Greenness proxy: RGB-only data, no NIR</div>' if proxy else ""
    return f'<div class="lg"><b>Legend</b>{items}{note}</div>'


def tag_html(side: str, title: str, sub: str) -> str:
    pos = "left:56px" if side == "left" else "right:56px"
    return f'<div class="tag" style="{pos}">{esc(title)} <span>{esc(sub)}</span></div>'


def _add_basemaps(m, dark_first: bool = True) -> None:
    folium.TileLayer(tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", subdomains="abcd",
                     attr="© OpenStreetMap contributors © CARTO", name="Dark basemap", max_zoom=20,
                     show=dark_first).add_to(m)
    folium.TileLayer(tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri, Maxar, Earthstar Geographics", name="Esri satellite", max_zoom=19, show=False).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)


def _add_aoi(m, bbox: tuple, boundary: str | None) -> None:
    w, s, e, n = bbox
    data = json.loads(boundary) if boundary else {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}
    folium.GeoJson(data, name="Study region", style_function=lambda _: {"color": "#34d399", "weight": 2, "fillOpacity": 0, "dashArray": "6 5"}).add_to(m)


def _inject(m, markup: str) -> None:
    m.get_root().html.add_child(folium.Element(markup))


def build_ee_split_map(urls: dict, bbox: tuple, boundary: str | None, labels: tuple, legend_mode: str, height: int) -> str:
    """True swipe split-panel: geemap folium map + Leaflet side-by-side slider over two Earth Engine tile layers."""
    w, s, e, n = bbox
    kw = dict(center=[(s + n) / 2, (w + e) / 2], zoom=8, ee_initialize=False, tiles=None, plugin_Draw=False,
              search_control=False, plugin_Fullscreen=True, plugin_LayerControl=False, height=height)
    m = geemap.Map(**kw) if GEEMAP_OK else folium.Map(location=kw["center"], zoom_start=8, tiles=None)
    _add_basemaps(m)
    left = folium.TileLayer(tiles=urls["left"], attr="Google Earth Engine · Copernicus Sentinel-2", name="Baseline (left)", overlay=True, max_zoom=20)
    right = folium.TileLayer(tiles=urls["right"], attr="Google Earth Engine · Copernicus Sentinel-2", name="Comparison (right)", overlay=True, max_zoom=20)
    left.add_to(m)
    right.add_to(m)
    plugins.SideBySideLayers(layer_left=left, layer_right=right).add_to(m)
    _add_aoi(m, bbox, boundary)
    m.options["zoomSnap"] = 0.1
    m.fit_bounds([[s, w], [n, e]], padding=(8, 8))
    folium.LayerControl(collapsed=True, position="topright").add_to(m)
    _inject(m, MAP_CSS + legend_html(legend_mode, False, "NDVI") + tag_html("left", labels[0], labels[1]) + tag_html("right", labels[2], labels[3]))
    return m.get_root().render()


@st.cache_data(show_spinner=False, max_entries=6)
def build_local_map_html(base, comp, pred, ref, bbox, boundary, W, H, forest_thr, conf, labels, height) -> str:
    """Synchronised side-by-side maps for local rasters (Leaflet image overlays toggled from the layer control)."""
    d = compute_local(base, comp, pred, ref, bbox, boundary, W, H, forest_thr, conf)
    w, s, e, n = bbox
    bounds = [[s, w], [n, e]]
    dm = plugins.DualMap(location=[(s + n) / 2, (w + e) / 2], zoom_start=8, layout="horizontal", tiles=None, zoom_snap=0.1)
    for m in (dm.m1, dm.m2):
        _add_basemaps(m)

    def overlay(m, uri, name, show):
        folium.raster_layers.ImageOverlay(image=uri, bounds=bounds, name=name, opacity=1, show=show,
                                          pixelated=False, zindex=5).add_to(m)

    has_change, has_pair = d["stats"]["has_change"], d["has_pair"]
    if has_pair:                                   # left = baseline scene
        overlay(dm.m1, rgb_overlay(d["b_rgb"]), "Baseline true colour", True)
        overlay(dm.m1, greenness_overlay(d["b_idx"]), "Baseline greenness (proxy)", False)
        overlay(dm.m1, class_overlay(d["classes"], d["forest_b"]), "Baseline forest", True)
    else:                                          # left = the single scene, plain
        overlay(dm.m1, rgb_overlay(d["c_rgb"]), "True colour", True)
    overlay(dm.m2, rgb_overlay(d["c_rgb"]), "Comparison true colour", True)
    overlay(dm.m2, greenness_overlay(d["c_idx"]), "Comparison greenness (proxy)", not has_change)
    if has_change:
        overlay(dm.m2, class_overlay(d["classes"]), "Forest and deforestation classes", True)
    if d["prob"] is not None:
        a = np.zeros(d["prob"].shape + (4,), np.uint8)
        a[..., 0], a[..., 1], a[..., 2] = 56, 189, 248
        a[..., 3] = (d["prob"] * 190).astype("uint8")
        overlay(dm.m2, to_uri(a, "PNG"), "Model probability", False)
    for m in (dm.m1, dm.m2):
        _add_aoi(m, bbox, boundary)
        folium.LayerControl(collapsed=True, position="topright").add_to(m)
    dm.m1.fit_bounds(bounds, padding=(8, 8))
    dm.m2.fit_bounds(bounds, padding=(8, 8))
    _inject(dm, MAP_CSS + legend_html("classes" if has_change else "ramp", True) + tag_html("left", labels[0], labels[1]) + tag_html("right", labels[2], labels[3]))
    return dm.get_root().render()


# ════════════════════════════════════════════════════════════════════════════
# 7. Charts
# ════════════════════════════════════════════════════════════════════════════
def style_fig(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=14, r=14, t=56, b=14), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=C["muted"], size=12.5),
        title=dict(font=dict(family="Fraunces, Georgia, serif", size=18, color=C["text"]), x=0.02, xanchor="left"),
        legend=dict(orientation="h", y=-0.18, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=C["panel2"], bordercolor=C["line"], font=dict(color=C["text"])),
    )
    fig.update_xaxes(gridcolor="#1b3045", zerolinecolor="#1b3045", linecolor=C["line"])
    fig.update_yaxes(gridcolor="#1b3045", zerolinecolor="#1b3045", linecolor=C["line"])
    return fig


def trend_figure(df: pd.DataFrame, kind: str, scrub: int) -> go.Figure:
    """Two stacked panels sharing the year axis, so independent y-scales can never hide one another."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.09)
    loss = df.dropna(subset=["loss_ha"])
    if not loss.empty:
        fig.add_trace(go.Scatter(
            x=loss["year"], y=loss["loss_ha"], name="Annual forest loss (ha)", mode="lines+markers",
            line=dict(color=C["red"], width=3, shape="spline", smoothing=0.4), marker=dict(size=10, line=dict(width=2, color=C["panel"])),
            fill="tozeroy" if kind == "Area" else None, fillcolor="rgba(239,68,68,.22)", cliponaxis=False,
            hovertemplate="%{x}: %{y:,.0f} ha lost<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["year"], y=df["forest_ha"], name="Forest cover (ha)", mode="lines+markers",
        line=dict(color=C["emerald_hi"], width=3),
        marker=dict(size=10, symbol=["circle-open" if lc else "circle" for lc in df["low_coverage"]],
                    line=dict(width=2, color=C["emerald_hi"])),
        fill="tozeroy" if kind == "Area" else None, fillcolor="rgba(16,185,129,.12)", cliponaxis=False,
        hovertemplate="%{x}: %{y:,.0f} ha forest<extra></extra>"), row=2, col=1)
    if scrub in set(df["year"]):
        for r in (1, 2):
            fig.add_vline(x=scrub, line_dash="dot", line_color=C["muted"], line_width=1.5, row=r, col=1,
                          annotation_text=f"Scrub year {scrub}" if r == 1 else None,
                          annotation_font_color=C["text"], annotation_position="top")
    y0, y1 = int(df["year"].min()), int(df["year"].max())
    top = float(loss["loss_ha"].max()) if not loss.empty else 1.0
    fig.update_xaxes(dtick=1, tickformat="d", range=[y0 - 0.35, y1 + 0.35])   # pad so edge markers aren't clipped
    fig.update_yaxes(title_text="Loss (ha)", range=[0, max(top * 1.25, 1.0)], row=1, col=1)
    fig.update_yaxes(title_text="Forest (ha)", rangemode="tozero", tickformat=".3s", row=2, col=1)
    style_fig(fig, 470).update_layout(title_text="Deforestation trend")
    return fig


def landcover_figure(stats: dict, kind: str, with_nonforest: bool) -> go.Figure:
    labels = ["Intact forest", "Degraded land", "Cleared (deforested)"]
    vals = [stats["intact_ha"], stats["degraded_ha"], stats["cleared_ha"]]
    colors = [C["emerald"], C["amber"], C["red"]]
    if with_nonforest:
        labels.append("Non-forest")
        vals.append(stats["nonforest_ha"])
        colors.append(C["slate"])
    fig = go.Figure()
    if kind == "Donut":
        tot = sum(v for v in vals if finite(v)) or 1.0
        pct = [f"{v / tot:.0%}" if finite(v) and v / tot >= 0.04 else "" for v in vals]
        fig.add_trace(go.Pie(labels=labels, values=vals, hole=0.64, sort=False, direction="clockwise",
                             marker=dict(colors=colors, line=dict(color=C["panel"], width=3)),
                             text=pct, textinfo="text", textposition="inside", textfont=dict(color="#04140d", size=13),
                             hovertemplate="%{label}<br>%{value:,.0f} ha (%{percent})<extra></extra>"))
        total = sum(v for v in vals if finite(v))
        fig.add_annotation(text=f"<b>{total:,.0f}</b><br><span style='font-size:12px'>ha shown</span>",
                           showarrow=False, font=dict(size=20, color=C["text"], family="Fraunces, Georgia, serif"))
    else:
        fig.add_trace(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:,.0f}" for v in vals],
                             textposition="outside", cliponaxis=False, textfont=dict(color=C["text"]),
                             hovertemplate="%{x}<br>%{y:,.0f} ha<extra></extra>"))
        fig.update_yaxes(title_text="Area (ha)", rangemode="tozero")
    style_fig(fig, 420).update_layout(title_text="Land cover breakdown", showlegend=(kind == "Donut"))
    return fig


def confusion_figure(cm: np.ndarray) -> go.Figure:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names = ["Forest / other", "Deforested"]
    text = [[f"{cm[i, j]:,.0f}<br>({norm[i, j]:.1%} of row)" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=norm, x=["Predicted: " + n for n in names], y=["Actual: " + n for n in names],
                               text=text, texttemplate="%{text}", colorscale=[[0, "#0f2236"], [1, "#0a8a63"]], textfont=dict(color="#f8fafc", size=14),
                               showscale=False, zmin=0, zmax=1, hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    style_fig(fig, 400).update_layout(title_text="Confusion matrix (row-normalised)")
    return fig


def curves_figure(df: pd.DataFrame) -> go.Figure:
    num = [c for c in df.columns if c.lower() != "epoch" and pd.api.types.is_numeric_dtype(df[c])]
    loss_cols = [c for c in num if "loss" in c.lower()]
    score_cols = [c for c in num if c not in loss_cols]
    x = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss", "Validation / training scores"), horizontal_spacing=0.1)
    pal = [C["red"], C["amber"], C["emerald_hi"], C["sky"], "#a78bfa", "#f472b6"]
    for i, c in enumerate(loss_cols):
        fig.add_trace(go.Scatter(x=x, y=df[c], name=c, mode="lines", line=dict(color=pal[i % 6], width=2.5)), 1, 1)
    for i, c in enumerate(score_cols):
        fig.add_trace(go.Scatter(x=x, y=df[c], name=c, mode="lines", line=dict(color=pal[(i + 2) % 6], width=2.5)), 1, 2)
    fig.update_xaxes(title_text="Epoch")
    style_fig(fig, 400).update_layout(title_text="Training curves")
    fig.update_annotations(font=dict(color=C["muted"], size=12.5))
    return fig


# ════════════════════════════════════════════════════════════════════════════
# 8. Model metrics (uploaded JSON/CSV, computed from masks, or labelled sample)
# ════════════════════════════════════════════════════════════════════════════
def metrics_from_cm(cm: np.ndarray) -> dict:
    (tn, fp), (fn, tp) = np.asarray(cm, dtype=float)
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return dict(iou=div(tp, tp + fp + fn), f1=div(2 * p * r, p + r), precision=p, recall=r,
                accuracy=div(tp + tn, tp + tn + fp + fn))


def parse_metrics_json(d: dict) -> dict | None:
    src = d.get("metrics") if isinstance(d.get("metrics"), dict) else d
    flat = {str(k).lower().replace(" ", "_"): v for k, v in src.items() if isinstance(v, (int, float))}

    def pick(*names):
        for n in names:
            if n in flat:
                v = float(flat[n])
                return v / 100 if v > 1.5 else v
        return None

    out = dict(iou=pick("iou", "miou", "jaccard"), f1=pick("f1", "f1_score", "dice"), precision=pick("precision"),
               recall=pick("recall"), accuracy=pick("accuracy", "overall_accuracy", "oa", "acc"))
    cm = None
    if isinstance(d.get("confusion_matrix"), list):
        cm = np.array(d["confusion_matrix"], dtype=float)
    elif all(k in flat for k in ("tn", "fp", "fn", "tp")):
        cm = np.array([[flat["tn"], flat["fp"]], [flat["fn"], flat["tp"]]], dtype=float)
    if cm is not None and cm.shape == (2, 2):
        out = {k: (v if v is not None else metrics_from_cm(cm)[k]) for k, v in out.items()}
    if all(v is None for v in out.values()):
        return None
    return dict(metrics=out, cm=cm)


def sample_report() -> dict:
    rng = np.random.default_rng(7)
    ep = np.arange(1, 41)
    cm = np.array([[668800, 12300], [16600, 83400]], dtype=float)
    curves = pd.DataFrame({
        "epoch": ep,
        "train_loss": 0.62 * np.exp(-ep / 9) + 0.11 + rng.normal(0, 0.006, ep.size),
        "val_loss": 0.66 * np.exp(-ep / 10) + 0.15 + rng.normal(0, 0.012, ep.size),
        "train_iou": 0.80 - 0.46 * np.exp(-ep / 8) + rng.normal(0, 0.006, ep.size),
        "val_iou": 0.745 - 0.45 * np.exp(-ep / 8) + rng.normal(0, 0.012, ep.size),
    })
    return dict(metrics=metrics_from_cm(cm), cm=cm, curves=curves, source="sample")


def model_report(ctx, conf: float, params: Params) -> dict:
    """Priority: uploaded metrics file > metrics computed from prediction+reference masks > labelled sample."""
    rep = None
    if ctx["metrics_json"]:
        parsed = parse_metrics_json(ctx["metrics_json"])
        if parsed:
            rep = dict(**parsed, curves=None, source="uploaded metrics file")
    roles = ctx["roles"]
    if rep is None and roles.get(ROLE_PRED) and roles.get(ROLE_REF) and ctx["grid"]:
        W, H = ctx["grid"]
        pa, ra = roles[ROLE_PRED], roles[ROLE_REF]
        prob = normalise_mask(read_on_grid(pa.path, pa.mtime, params.bbox, W, H, "mask"))
        truth = normalise_mask(read_on_grid(ra.path, ra.mtime, params.bbox, W, H, "mask")) >= 0.5
        inside = boundary_mask(params.boundary, params.bbox, W, H)
        pred = (prob >= conf)
        tp, fp = int((pred & truth & inside).sum()), int((pred & ~truth & inside).sum())
        fn, tn = int((~pred & truth & inside).sum()), int((~pred & ~truth & inside).sum())
        cm = np.array([[tn, fp], [fn, tp]], dtype=float)
        rep = dict(metrics=metrics_from_cm(cm), cm=cm, curves=None, source=f"computed from masks at threshold {conf:.2f}")
    if rep is None:
        rep = sample_report()
    if ctx["curves"] is not None:
        rep["curves"] = ctx["curves"]
    return rep


# ════════════════════════════════════════════════════════════════════════════
# 9. Exports
# ════════════════════════════════════════════════════════════════════════════
def stats_csv(stats: dict | None, trend: pd.DataFrame | None, p: Params) -> bytes:
    rows = [("scope", "source", p.source, ""), ("scope", "bbox_w_s_e_n", ",".join(map(str, p.bbox)), "deg"),
            ("scope", "baseline_period", range_label(p.base_range), ""), ("scope", "comparison_period", range_label(p.comp_range), ""),
            ("scope", "max_cloud_probability", p.max_cloud, "%"), ("scope", "confidence_threshold", p.conf, "0-1")]
    if stats:
        for k, u in [("aoi_ha", "ha"), ("analyzed_ha", "ha"), ("coverage_pct", "%"), ("forest_base_ha", "ha"),
                     ("forest_comp_ha", "ha"), ("cleared_ha", "ha"), ("degraded_ha", "ha"), ("intact_ha", "ha"),
                     ("nonforest_ha", "ha"), ("loss_pct", "%"), ("net_ha", "ha"), ("net_pct", "%")]:
            v = stats.get(k)
            rows.append(("kpi", k, "" if not finite(v) else round(float(v), 2), u))
    if trend is not None:
        for r in trend.itertuples():
            rows.append(("trend", f"forest_ha_{r.year}", round(r.forest_ha, 2), "ha"))
            if finite(r.loss_ha):
                rows.append(("trend", f"loss_ha_{r.year}", round(r.loss_ha, 2), "ha"))
            rows.append(("trend", f"coverage_pct_{r.year}", round(r.coverage_pct, 2), "%"))
    return pd.DataFrame(rows, columns=["section", "metric", "value", "unit"]).to_csv(index=False).encode()


def summary_json(p: Params, stats, ctx, map_cfg: dict, report: dict) -> bytes:
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (date, datetime)):
            return o.isoformat()
        if isinstance(o, (np.floating, float)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o

    doc = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), app="Sentinel-2 Deforestation Monitor",
        source=p.source, study_region_bbox=dict(zip(["west", "south", "east", "north"], p.bbox)),
        boundary_clipped=bool(p.boundary), baseline_period=[d.isoformat() for d in p.base_range],
        comparison_period=[d.isoformat() for d in p.comp_range], time_series_years=list(p.year_range),
        scrub_year=p.scrub_year, max_cloud_probability_pct=p.max_cloud, confidence_threshold=p.conf,
        forest_threshold=p.forest_thr, forest_index="NDVI (Sentinel-2 B8/B4)" if p.source == "ee" else "Green Leaf Index (RGB proxy)",
        map=map_cfg, kpis=stats, model_metrics=dict(source=report["source"], **report["metrics"]),
        layers_used={k: (v.name if v else None) for k, v in ctx["roles"].items() if k != ROLE_SKIP})
    return json.dumps(clean(doc), indent=2).encode()


def mask_geotiff(classes: np.ndarray, bbox: tuple) -> bytes:
    from rasterio.io import MemoryFile

    H, W = classes.shape
    w, s, e, n = bbox
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs="EPSG:4326",
                transform=from_bounds(w, s, e, n, W, H), compress="lzw", nodata=0)
    with MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(classes, 1)
            dst.update_tags(classes="1=non-forest,2=intact forest,3=degraded,4=cleared")
        return mf.read()


# ════════════════════════════════════════════════════════════════════════════
# 10. Sidebar
# ════════════════════════════════════════════════════════════════════════════
def _date_range(label: str, default: tuple, key: str) -> tuple:
    val = st.date_input(label, value=default, min_value=date(2015, 6, 23), max_value=date.today(), key=key)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        st.session_state[f"{key}_ok"] = tuple(val)
    elif isinstance(val, (tuple, list)):
        st.caption("Pick an end date to complete the range.")
    return st.session_state.get(f"{key}_ok", default)


def _apply_preset() -> None:
    bb = PRESETS.get(st.session_state.get("preset"))
    if bb:
        for k, v in zip(("bb_w", "bb_s", "bb_e", "bb_n"), bb):
            st.session_state[k] = v


def _to_custom() -> None:
    st.session_state["preset"] = "Custom"


def render_sidebar(ee_status: dict):
    st.session_state.setdefault("sid", uuid.uuid4().hex[:10])
    session_dir = UPLOAD_ROOT / st.session_state["sid"]
    for k, v in zip(("bb_w", "bb_s", "bb_e", "bb_n"), DEFAULT_BBOX):
        st.session_state.setdefault(k, v)
    ctx: dict = dict(roles={}, assets=[], boundary=None, metrics_json=None, curves=None, weights=[], ee=ee_status,
                     grid=None, series=[], problems=[])

    with st.sidebar:
        st.markdown('<div class="side-title" style="margin-top:0">Project data</div>', unsafe_allow_html=True)
        uploads = st.file_uploader(
            "Upload GeoTIFFs, boundaries, masks or metrics",
            type=["tif", "tiff", "geojson", "json", "zip", "csv", "pt", "pth", "h5", "keras", "onnx", "ckpt"],
            accept_multiple_files=True,
            help="GeoTIFF imagery or prediction masks, GeoJSON or zipped Shapefile boundaries, metrics.json, "
                 "training_log.csv, or model weights. Files in ./data are picked up automatically.")
        for f in save_uploads(uploads or [], session_dir):
            sfx = f.suffix.lower()
            try:
                if sfx in {".geojson", ".zip"}:
                    ctx["boundary"] = load_boundary(str(f), f.stat().st_mtime)
                elif sfx == ".json":
                    doc = json.loads(f.read_text())
                    if isinstance(doc, dict) and doc.get("type") in {"FeatureCollection", "Feature", "Polygon", "MultiPolygon"}:
                        ctx["boundary"] = load_boundary(str(f), f.stat().st_mtime)
                    elif isinstance(doc, dict):
                        ctx["metrics_json"] = doc
                elif sfx == ".csv":
                    df = pd.read_csv(f)
                    if any(c.lower() == "epoch" for c in df.columns):
                        df.columns = [c.lower() if c.lower() == "epoch" else c for c in df.columns]
                        ctx["curves"] = df
                elif sfx in WEIGHT_EXT:
                    ctx["weights"].append((f.name, f.stat().st_size / 1e6))
            except Exception as exc:
                ctx["problems"].append(f"{f.name}: {exc}")

        assets, problems = scan_rasters(session_dir) if RASTERIO_OK else ([], [])
        ctx["assets"], ctx["problems"] = assets, ctx["problems"] + problems
        if not RASTERIO_OK:
            st.warning("rasterio is not installed, so local GeoTIFFs are disabled. Run: pip install rasterio")

        if assets:
            with st.expander(f"Assign layers ({len(assets)} raster{'s' if len(assets) != 1 else ''})", expanded=False):
                for a in assets:
                    is_ref = bool(re.search(r"(ref|truth|label|gt|annot)", a.name.lower()))
                    guess = ((ROLE_REF if is_ref else ROLE_PRED) if a.kind == "mask"
                             else (ROLE_BASE if (a.year and a.year <= 2020) else ROLE_COMP))
                    role = st.selectbox(f"{a.name} ({a.width}×{a.height}px)", ROLES, index=ROLES.index(guess), key=f"role::{a.path}")
                    if role != ROLE_SKIP and a.kind == "imagery" and role in (ROLE_PRED, ROLE_REF):
                        st.caption("This has 3+ bands, so it looks like imagery, not a mask.")
                    ctx["roles"].setdefault(role, a)
        for role in ROLES[:4]:
            ctx["roles"].setdefault(role, None)
        for name, sz in ctx["weights"]:
            st.caption(f"Model file registered: {name} ({sz:.1f} MB)")
        for msg in ctx["problems"]:
            st.warning(msg)

        local_ok = bool(RASTERIO_OK and (ctx["roles"][ROLE_COMP] or ctx["roles"][ROLE_BASE]))
        options = (["Local files"] if local_ok else []) + (["Earth Engine"] if ee_status["ok"] else [])
        if options:
            choice = st.radio("Analysis source", options, horizontal=True,
                              help="Local files analyse your uploaded rasters with an RGB greenness proxy. "
                                   "Earth Engine builds cloud-masked Sentinel-2 composites and real NDVI.")
            source = "ee" if choice == "Earth Engine" else "local"
        else:
            source = "none"
            st.info("Add a GeoTIFF or connect Earth Engine to begin.")

        # ── Study region ────────────────────────────────────────────────
        st.markdown('<div class="side-title">Study region</div>', unsafe_allow_html=True)
        use_boundary = False
        if ctx["boundary"]:
            use_boundary = st.checkbox(f"Use uploaded boundary ({ctx['boundary']['n']} feature"
                                       f"{'s' if ctx['boundary']['n'] != 1 else ''})", value=True)
        st.selectbox("Preset", list(PRESETS), key="preset", on_change=_apply_preset, disabled=use_boundary,
                     help="Approximate boxes for well-known deforestation fronts. Choose Custom to type your own.")
        c1, c2 = st.columns(2)
        kw = dict(min_value=-180.0, max_value=180.0, step=0.1, format="%.4f", on_change=_to_custom, disabled=use_boundary)
        west = c1.number_input("West (lon)", key="bb_w", **kw)
        south = c2.number_input("South (lat)", key="bb_s", **{**kw, "min_value": -90.0, "max_value": 90.0})
        east = c1.number_input("East (lon)", key="bb_e", **kw)
        north = c2.number_input("North (lat)", key="bb_n", **{**kw, "min_value": -90.0, "max_value": 90.0})
        bbox = tuple(round(v, 5) for v in ctx["boundary"]["bounds"]) if use_boundary else (west, south, east, north)
        if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
            st.error("West must be less than East, and South less than North.")
            st.stop()
        if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 30 and source == "ee":
            st.warning("Large region: Earth Engine may time out. Try a smaller box or a coarser analysis scale.")

        # ── Time series & comparison ────────────────────────────────────
        st.markdown('<div class="side-title">Time series and comparison</div>', unsafe_allow_html=True)
        y_max = date.today().year
        yr = st.slider("Time-series range (years)", 2017, y_max, (2018, 2024), help="Years shown in the deforestation trend chart.")
        if yr[0] == yr[1]:
            scrub = yr[0]
            st.caption("Widen the range to scrub between years.")
        else:
            st.session_state["scrub"] = min(max(st.session_state.get("scrub", yr[1]), yr[0]), yr[1])
            scrub = st.slider("Scrub year", yr[0], yr[1], key="scrub",
                              help="Highlights a year in the trend chart and can drive the map comparison.")
        base_rng = _date_range("Baseline period", (date(2019, 1, 1), date(2019, 3, 31)), "base_rng")
        comp_rng = _date_range("Comparison period", (date(2023, 1, 1), date(2023, 3, 31)), "comp_rng")
        if comp_rng[0] <= base_rng[1]:
            st.warning("The comparison period should start after the baseline period ends.")
        if base_rng[0].year < 2019 and source == "ee":
            st.caption("Sentinel-2 surface reflectance outside Europe is sparse before late 2018.")

        # ── Thresholds ──────────────────────────────────────────────────
        st.markdown('<div class="side-title">Satellite and model thresholds</div>', unsafe_allow_html=True)
        cloud = st.slider("Max cloud probability (%)", 0, 100, 65,
                          help="Pixels above this s2cloudless probability (COPERNICUS/S2_CLOUD_PROBABILITY) are masked.")
        conf = st.slider("Detection / model confidence threshold", 0.0, 1.0, 0.5, 0.05,
                         help="Loss score at or above this is flagged as deforestation. For uploaded prediction masks "
                              "this is the probability cut-off.")
        if conf < 0.1:
            st.caption("Very sensitive setting: expect many false positives.")
        with st.expander("Advanced"):
            forest_default = NDVI_FOREST if source == "ee" else GLI_FOREST
            forest_thr = st.number_input(
                "Forest cut-off (NDVI)" if source == "ee" else "Forest cut-off (greenness proxy)",
                value=forest_default, step=0.01, format="%.2f", key=f"forest_{source}")
            scale = st.select_slider("Earth Engine analysis scale (m)", [30, 60, 100, 250], value=100)
            grid_px = st.select_slider("Local raster resolution (px, longest side)", [1000, 1600, 2400], value=1600)
            proj = st.text_input("Earth Engine Cloud project", value=os.environ.get("EE_PROJECT", ""), key="ee_project")

        with st.expander("Earth Engine connection", expanded=not ee_status["ok"]):
            if ee_status["ok"]:
                st.success(f"Connected via {ee_status['method']} (project: {ee_status['project']}).")
            else:
                st.error(ee_status["message"] or "Not connected.")
            if st.button("Retry connection", key="ee_retry"):
                init_earth_engine.clear()
                st.rerun()

        live = st.toggle("Update automatically", value=True,
                         help="Turn off to batch several changes, then click Apply. Useful with Earth Engine.")

    params = Params(source=source, bbox=bbox, boundary=ctx["boundary"]["geojson"] if use_boundary else None,
                    base_range=base_rng, comp_range=comp_rng, year_range=yr, scrub_year=scrub, max_cloud=cloud,
                    conf=float(conf), forest_thr=float(forest_thr), scale=int(scale), grid_px=int(grid_px))
    if live:
        st.session_state["applied"] = params
    else:
        st.session_state.setdefault("applied", params)
        dirty = params != st.session_state["applied"]
        with st.sidebar:
            if st.button("Apply changes", type="primary", disabled=not dirty, width="stretch"):
                st.session_state["applied"] = params
                dirty = False
            if dirty:
                st.caption("You have unapplied changes.")
        params = st.session_state["applied"]

    # common raster grid (depends on which rasters are in play)
    used = [a for a in ctx["roles"].values() if a] + [a for a in assets if a.year and params.year_range[0] <= a.year <= params.year_range[1] and a.kind == "imagery"]
    if used:
        ctx["grid"] = grid_for(params.bbox, params.grid_px, min(a.res_deg for a in used))
    ctx["series"] = sorted({a.year: a for a in assets if a.kind == "imagery" and a.year and params.year_range[0] <= a.year <= params.year_range[1]}.items())
    return params, ctx


# ════════════════════════════════════════════════════════════════════════════
# 11. Analysis orchestration
# ════════════════════════════════════════════════════════════════════════════
def key_of(a) -> tuple | None:
    return (a.path, a.mtime) if a else None


def run_analysis(p: Params, ctx: dict) -> dict:
    out = dict(stats=None, trend=None, errors=[], local=None)
    r = ctx["roles"]
    if p.source == "ee":
        season = season_of(p.base_range)
        try:
            with st.spinner("Querying Earth Engine for KPIs…"):
                out["stats"] = ee_stats(p.bbox, p.boundary, *range_window(p.base_range), *range_window(p.comp_range),
                                        p.max_cloud, p.conf, p.forest_thr, p.scale)
        except Exception as exc:
            out["errors"].append(f"Earth Engine statistics failed: {exc}")
        try:
            with st.spinner("Building the multi-year trend (this can take a minute the first time)…"):
                out["trend"] = ee_trend(p.bbox, p.boundary, season, p.year_range[0], p.year_range[1],
                                        p.max_cloud, p.conf, p.forest_thr, p.scale)
        except Exception as exc:
            out["errors"].append(f"Earth Engine trend failed: {exc}")
    elif p.source == "local":
        W, H = ctx["grid"]
        try:
            with st.spinner("Reading rasters…"):
                loc = compute_local(key_of(r[ROLE_BASE]), key_of(r[ROLE_COMP]), key_of(r[ROLE_PRED]), key_of(r[ROLE_REF]),
                                    p.bbox, p.boundary, W, H, p.forest_thr, p.conf)
            out["stats"], out["local"] = loc["stats"], loc
            if len(ctx["series"]) >= 1:
                series = tuple((y, a.path, a.mtime) for y, a in ctx["series"])
                out["trend"] = local_trend(series, p.bbox, p.boundary, W, H, p.forest_thr, p.conf)
        except Exception as exc:
            out["errors"].append(f"Local raster analysis failed: {exc}")
    return out


# ════════════════════════════════════════════════════════════════════════════
# 12. UI: header + tabs
# ════════════════════════════════════════════════════════════════════════════
def render_header(ee_status: dict) -> None:
    if ee_status["ok"]:
        pill = f'<div class="pill ok"><span class="dot"></span>Earth Engine connected · {esc(ee_status["project"] or "default project")}</div>'
    else:
        pill = '<div class="pill warn"><span class="dot"></span>Earth Engine offline · local files mode</div>'
    st.markdown(
        '<div class="hero"><div><h1>Sentinel-2 deforestation monitor</h1>'
        '<p>Compare cloud-masked composites from two periods, see where canopy was lost, track it year by year, '
        'and check how well the U-Net segmentation model finds it.</p></div>' + pill + '</div>',
        unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="empty"><b>{title}</b><br>{body}</div>', unsafe_allow_html=True)


def render_map_tab(p: Params, ctx: dict, an: dict, map_cfg: dict) -> None:
    if p.source == "none":
        empty_state("Nothing to map yet", "Drop a GeoTIFF into the sidebar uploader (or the <b>data</b> folder), or connect Earth Engine.")
        return
    height = 700
    if p.source == "ee":
        c1, c2 = st.columns([1.2, 1])
        mode = c1.radio("Compare the baseline with", ["Comparison period (sidebar)", "Scrub-year window"], horizontal=True)
        view = c2.radio("Show", ["True colour", "NDVI", "Deforestation overlay"], horizontal=True, index=2)
        if mode.startswith("Scrub"):
            cw = season_window(p.scrub_year, season_of(p.base_range))
            clabel = (f"Scrub year {p.scrub_year}", f"seasonal window {cw[0][5:]} to {(date.fromisoformat(cw[1]) - timedelta(days=1)).isoformat()[5:]}")
        else:
            cw = range_window(p.comp_range)
            clabel = ("Comparison", range_label(p.comp_range))
        try:
            with st.spinner("Requesting Earth Engine tiles…"):
                urls = ee_tile_urls(p.bbox, p.boundary, *range_window(p.base_range), *cw, p.max_cloud, p.conf, p.forest_thr, view)
            embed_html(build_ee_split_map(urls, p.bbox, p.boundary, ("Baseline", range_label(p.base_range), *clabel),
                                          {"Deforestation overlay": "classes", "NDVI": "ramp"}.get(view, "none"), height), height)
            st.caption("Drag the divider to swipe between periods. Use the layers icon (top right) for basemaps and the study-region outline.")
            map_cfg.update(mode="earth_engine", view=view, compare=mode, comparison_window=list(cw))
        except Exception as exc:
            st.error(f"Could not build the Earth Engine map: {exc}")
    else:
        r, W_H = ctx["roles"], ctx["grid"]
        loc = an["local"]
        if not loc:
            st.error("The local raster analysis failed, so there is no map. See the message above.")
            return
        has_pair = loc["has_pair"]
        lbl_left = ("Baseline", r[ROLE_BASE].name) if has_pair else ("Scene", (r[ROLE_COMP] or r[ROLE_BASE]).name)
        lbl_right = ("Comparison" if loc["stats"]["has_change"] else "Greenness proxy", (r[ROLE_COMP] or r[ROLE_BASE]).name)
        html_ = build_local_map_html(key_of(r[ROLE_BASE]), key_of(r[ROLE_COMP]), key_of(r[ROLE_PRED]), key_of(r[ROLE_REF]),
                                     p.bbox, p.boundary, *W_H, p.forest_thr, p.conf, (*lbl_left, *lbl_right), height)
        embed_html(html_, height)
        st.caption("The two panels pan and zoom together. Use each panel's layers icon to toggle true colour, greenness and detection layers.")
        if not has_pair and not loc["stats"]["has_change"]:
            st.info("Only one scene is loaded, so there is no before/after. Upload a baseline raster "
                    "(e.g. S2_2019_cloud_masked.tif) or a model prediction mask to enable change detection.")
        map_cfg.update(mode="local_files", panels=[lbl_left[1], lbl_right[1]], grid_px=list(W_H))


def render_results_tab(p: Params, ctx: dict, an: dict) -> None:
    for msg in an["errors"]:
        st.error(msg)
    s, trend = an["stats"], an["trend"]
    if p.source == "none":
        empty_state("No data source", "Add a GeoTIFF in the sidebar or connect Earth Engine to see results.")
    if s is None:
        if p.source == "ee":
            st.info("Earth Engine did not return statistics. Try a smaller study region, a coarser analysis scale, or wider dates.")
        return
    if s["analyzed_ha"] <= 0:
        st.warning("No valid (cloud-free) pixels were found. Raise the cloud threshold, widen the dates, or check the region.")

    has = s["has_change"]
    nodata_sub = "Needs a baseline raster or prediction mask"
    cols = st.columns(4, gap="medium")
    cols[0].markdown(kpi_card("Total analyzed area", fmt_int(s["analyzed_ha"]), "ha",
                              f"{fmt_pct(s['coverage_pct'])}% of the region has valid pixels", "var(--em)"), unsafe_allow_html=True)
    cols[1].markdown(kpi_card("Detected deforestation", fmt_int(s["cleared_ha"]), "ha" if has else "",
                              f"plus {fmt_int(s['degraded_ha'])} ha degraded" if has else nodata_sub, "var(--red)"), unsafe_allow_html=True)
    cols[2].markdown(kpi_card("Forest loss", fmt_pct(s["loss_pct"], 2), "%" if has else "",
                              f"of {fmt_int(s['forest_base_ha'])} ha baseline forest" if has else nodata_sub, "var(--amber)"), unsafe_allow_html=True)
    net_accent = "var(--red)" if finite(s["net_ha"]) and s["net_ha"] < 0 else "var(--em-hi)"
    cols[3].markdown(kpi_card("Net canopy change", fmt_signed(s["net_ha"]), "ha" if has else "",
                              f"{fmt_signed(s['net_pct'], 1)}% vs baseline forest" if has else
                              f"Forest cover now: {fmt_int(s['forest_comp_ha'])} ha", net_accent), unsafe_allow_html=True)
    if p.source == "local":
        st.caption("Local mode uses a visible-band greenness proxy (Green Leaf Index) because the rasters have no near-infrared band. "
                   "Treat the numbers as indicative and use Earth Engine for NDVI-based figures.")

    left, right = st.columns([3, 2], gap="medium")
    with left:
        kind = st.radio("Trend style", ["Area", "Line"], horizontal=True, key="trend_kind", label_visibility="collapsed")
        if trend is not None and len(trend) >= 2:
            st.plotly_chart(trend_figure(trend, kind, p.scrub_year), width="stretch", config={"displaylogo": False})
            if trend["low_coverage"].any():
                yrs = ", ".join(str(y) for y in trend.loc[trend["low_coverage"], "year"])
                st.caption(f"Hollow markers ({yrs}) have under {LOW_COVERAGE_PCT:.0f}% valid coverage, so their values are unreliable.")
            snap = trend[trend["year"] == p.scrub_year]
            if not snap.empty:
                r0 = snap.iloc[0]
                loss_txt = f"<b>{fmt_int(r0['loss_ha'])} ha</b> lost" if finite(r0["loss_ha"]) else "no earlier year to compare"
                st.markdown(f'<span class="chip">Scrub year <b>{p.scrub_year}</b></span><span class="chip"><b>{fmt_int(r0["forest_ha"])} ha</b> forest</span>'
                            f'<span class="chip">{loss_txt}</span><span class="chip"><b>{r0["coverage_pct"]:.0f}%</b> valid coverage</span>', unsafe_allow_html=True)
        else:
            one = ""
            if trend is not None and len(trend) == 1:
                r1 = trend.iloc[0]
                one = (f"<br>So far: <b>{int(r1['year'])}</b> has <b>{fmt_int(r1['forest_ha'])} ha</b> of forest by the greenness proxy "
                       f"({r1['coverage_pct']:.0f}% valid coverage).")
            empty_state("A trend needs at least two years",
                        "Local mode builds the trend from rasters whose file names contain a year, for example "
                        "<b>S2_2019_cloud_masked.tif</b> next to <b>S2_2023_cloud_masked.tif</b>. "
                        "Earth Engine mode builds it automatically from the year range." + one)
    with right:
        if has:
            c1, c2 = st.columns([1, 1])
            kind2 = c1.radio("Breakdown style", ["Donut", "Bar"], horizontal=True, key="lc_kind", label_visibility="collapsed")
            nf = c2.toggle("Include non-forest", value=False)
            st.plotly_chart(landcover_figure(s, kind2, nf), width="stretch", config={"displaylogo": False})
            tot = s["intact_ha"] + s["degraded_ha"] + s["cleared_ha"] + (s["nonforest_ha"] if nf else 0)
            parts = [("Intact", s["intact_ha"], C["emerald"]), ("Degraded", s["degraded_ha"], C["amber"]), ("Cleared", s["cleared_ha"], C["red"])]
            if nf:
                parts.append(("Non-forest", s["nonforest_ha"], C["slate"]))
            st.markdown("".join(
                f'<span class="chip"><span style="color:{col}">●</span> {n} <b>{fmt_int(v)} ha</b> · {100 * v / tot:.2f}%</span>'
                for n, v, col in parts if tot), unsafe_allow_html=True)
            st.caption("Classes cover baseline forest only: cleared if loss score ≥ threshold, degraded between half the threshold and the threshold.")
        else:
            empty_state("Land cover breakdown needs a comparison",
                        f"Forest cover in this scene: <b>{fmt_int(s['forest_comp_ha'])} ha</b> "
                        f"({fmt_pct(100 * s['forest_comp_ha'] / s['analyzed_ha'] if s['analyzed_ha'] else float('nan'))}% of valid area). "
                        "Upload a baseline raster or a prediction mask to split it into intact, degraded and cleared.")

    with st.expander("How these numbers are calculated"):
        idx = "NDVI from Sentinel-2 B8 and B4" if p.source == "ee" else "the Green Leaf Index, (2G − R − B)/(2G + R + B), because the uploaded rasters are RGB only"
        st.markdown(
            f"- **Forest** is any valid pixel with {idx} at or above **{p.forest_thr:.2f}**.\n"
            f"- **Loss score** is the drop in that index between the two periods, scaled to 0–1 "
            f"(a drop of {NDVI_LOSS_SCALE if p.source == 'ee' else GLI_LOSS_SCALE:.2f} = 1.0). For an uploaded prediction mask, the model probability is the score.\n"
            f"- **Deforestation** = baseline forest with score ≥ **{p.conf:.2f}**; **degraded** = score between {p.conf / 2:.2f} and {p.conf:.2f}.\n"
            "- **Total analyzed area** counts only pixels that are cloud-free in both periods.\n"
            "- **Net canopy change** is forest area in the comparison period minus the baseline, so regrowth offsets loss. "
            "When an uploaded prediction mask drives detection, it is regrowth seen in the imagery minus the model-detected clearing.")


def render_model_tab(p: Params, ctx: dict, an: dict, map_cfg: dict) -> None:
    rep = model_report(ctx, p.conf, p)
    m = rep["metrics"]
    badge = ('<span class="badge warn">Sample values, not your model</span>' if rep["source"] == "sample"
             else f'<span class="badge ok">{esc(rep["source"]).capitalize()}</span>')
    st.markdown(f'<div class="section-h" style="margin-top:.4rem">U-Net segmentation performance &nbsp;{badge}</div>', unsafe_allow_html=True)
    if rep["source"] == "sample":
        st.caption("Upload metrics.json (iou, f1, precision, recall, accuracy, confusion_matrix) and training_log.csv (with an epoch column), "
                   "or assign a Prediction mask and a Reference mask in the sidebar to compute these from your own results.")
    items = [("IoU", m["iou"], "var(--em)"), ("F1-score", m["f1"], "var(--em-hi)"), ("Precision", m["precision"], "var(--sky)"),
             ("Recall", m["recall"], "var(--amber)"), ("Overall accuracy", m["accuracy"], "#a78bfa")]
    cols = st.columns(5, gap="medium")
    for col, (name, val, acc) in zip(cols, items):
        col.markdown(kpi_card(name, f"{val:.3f}" if finite(val) else "—", "", f"{val:.1%}" if finite(val) else "not provided", acc), unsafe_allow_html=True)

    st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if rep["cm"] is not None:
            st.plotly_chart(confusion_figure(rep["cm"]), width="stretch", config={"displaylogo": False})
            if rep["source"].startswith("computed"):
                st.caption("Counts are pixels on the analysis grid (not hectares) and respond to the confidence threshold.")
        else:
            empty_state("No confusion matrix", "Include a 2×2 confusion_matrix (or tn, fp, fn, tp) in metrics.json.")
    with c2:
        if rep.get("curves") is not None:
            st.plotly_chart(curves_figure(rep["curves"]), width="stretch", config={"displaylogo": False})
        else:
            empty_state("No training curves", "Upload training_log.csv with an <b>epoch</b> column plus loss and score columns.")
    if ctx["weights"]:
        st.caption("Model files registered: " + ", ".join(f"{n} ({s:.1f} MB)" for n, s in ctx["weights"]) +
                   ". Weights are not executed in the app; export predictions as a GeoTIFF mask and upload it as a Prediction mask.")

    st.markdown('<div class="section-h">Export</div>', unsafe_allow_html=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    b = st.columns(4, gap="medium")
    b[0].download_button("Statistics (CSV)", stats_csv(an["stats"], an["trend"], p), f"deforestation_stats_{stamp}.csv",
                         "text/csv", icon=":material/table:", key="dl_stats")
    b[1].download_button("Map summary (JSON)", summary_json(p, an["stats"], ctx, map_cfg, rep), f"map_summary_{stamp}.json",
                         "application/json", icon=":material/map:", key="dl_summary")
    if an["trend"] is not None:
        b[2].download_button("Trend table (CSV)", an["trend"].to_csv(index=False).encode(), f"deforestation_trend_{stamp}.csv",
                             "text/csv", icon=":material/show_chart:", key="dl_trend")
    if an["local"] is not None and an["local"]["stats"]["has_change"]:
        b[3].download_button("Detection mask (GeoTIFF)", mask_geotiff(an["local"]["classes"], p.bbox),
                             f"deforestation_classes_{stamp}.tif", "image/tiff", icon=":material/layers:", key="dl_mask")


# ════════════════════════════════════════════════════════════════════════════
# 13. Main
# ════════════════════════════════════════════════════════════════════════════
def main() -> None:
    inject_css()
    ee_status = init_earth_engine(st.session_state.get("ee_project", os.environ.get("EE_PROJECT", "")))
    render_header(ee_status)
    params, ctx = render_sidebar(ee_status)
    if not GEEMAP_OK and params.source == "ee":
        st.warning("geemap could not be imported, so the plain folium fallback is used for the Earth Engine map.")
    an = run_analysis(params, ctx)
    map_cfg: dict = {}
    t1, t2, t3 = st.tabs(["Interactive map", "Analytical results", "Model performance and export"])
    with t1:
        render_map_tab(params, ctx, an, map_cfg)
    with t2:
        render_results_tab(params, ctx, an)
    with t3:
        render_model_tab(params, ctx, an, map_cfg)


main()
