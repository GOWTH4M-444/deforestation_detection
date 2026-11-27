"""Quick health check: python check_env.py  (or: make check)

Verifies the Python packages import, then tries Earth Engine and runs two tiny queries
against the exact collections the dashboard uses, so you find auth/project problems here
rather than inside the app.
"""
import os
import sys

os.environ.setdefault("USE_FOLIUM", "1")  # geemap needs this before import

ok = True


def step(label, fn):
    global ok
    try:
        print(f"  ok    {label}" + (f"  ({r})" if (r := fn()) else ""))
        return True
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  FAIL  {label}: {exc}")
        return False


print(f"Python {sys.version.split()[0]}  (needs 3.10+)")
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is required.")

print("\nPackages")
for mod in ["streamlit", "plotly", "folium", "rasterio", "geopandas", "PIL", "pandas", "numpy", "ee", "geemap.foliumap"]:
    step(mod, lambda m=mod: getattr(__import__(m, fromlist=["x"]), "__version__", ""))

print("\nEarth Engine")
import ee  # noqa: E402

project = os.environ.get("EE_PROJECT", "")
if not project:
    try:  # fall back to .streamlit/secrets.toml
        import tomllib
        with open(os.path.join(os.path.dirname(__file__), ".streamlit", "secrets.toml"), "rb") as fh:
            project = tomllib.load(fh).get("EE_PROJECT", "")
    except Exception:  # noqa: BLE001
        pass


def init():
    ee.Initialize(project=project) if project else ee.Initialize()
    return f"project: {project or 'default'}"


if step("authenticate + initialise", init):
    aoi = ee.Geometry.Rectangle([-76.5, 2.0, -74.0, 4.0])
    for name in ("COPERNICUS/S2_SR_HARMONIZED", "COPERNICUS/S2_CLOUD_PROBABILITY"):
        step(f"{name}: scenes for Jan-Mar 2023",
             lambda n=name: ee.ImageCollection(n).filterBounds(aoi).filterDate("2023-01-01", "2023-04-01").size().getInfo())
else:
    print("\n  Fix: set EE_PROJECT (or put it in .streamlit/secrets.toml), then run `make auth`.")

print("\nAll checks passed." if ok else "\nSome checks failed (see above). The dashboard still runs in local-files mode.")
sys.exit(0 if ok else 1)
