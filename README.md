# Sentinel-2 Deforestation Monitor

Streamlit dashboard for detecting canopy loss with Sentinel-2: cloud-masked before/after maps,
yearly trend, land-cover breakdown, U-Net model metrics, and CSV/JSON/GeoTIFF exports.
Works on your own GeoTIFFs, on live Google Earth Engine data, or both.

```
s2-deforestation-dashboard/
├── app.py                      the whole dashboard
├── requirements.txt
├── run.sh / run.bat            one-command launchers (macOS-Linux / Windows)
├── Makefile                    make setup | run | auth | check | docker-*
├── check_env.py                verifies packages + Earth Engine access
├── Dockerfile
├── .streamlit/
│   ├── config.toml             dark-slate / emerald theme, 2 GB upload limit
│   └── secrets.toml.example    Earth Engine project + optional service account
└── data/                       drop your GeoTIFFs, masks, metrics here
```

## Quick start

Needs **Python 3.10+**. The first run installs dependencies (a few minutes); later runs start in seconds.

| Platform | Command |
|---|---|
| macOS / Linux | `bash run.sh` |
| Windows | `run.bat` |
| Anywhere with `make` | `make run` |

Then open **http://localhost:8501**. Use another port with `PORT=8600 bash run.sh` or `make run PORT=8600`.

Manual equivalent:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Your data

Copy files into `data/` (or upload them in the sidebar). See `data/README.txt`.

| File | Used for |
|---|---|
| `S2_2023_cloud_masked.tif` | Comparison imagery. A 4-digit year in the name places it on the time series |
| `S2_2019_cloud_masked.tif` | Baseline imagery, which turns on change detection |
| `pred_*.tif` | Model prediction mask (probability 0-1, 0/1 or 0-255) |
| `ref_*.tif` / `*truth*` / `*label*` | Reference mask, used to compute IoU, F1, precision, recall |
| `metrics.json`, `training_log.csv` | Tab 3 metrics, confusion matrix and training curves |
| `.geojson` / zipped shapefile | Study-region boundary (clips every analysis) |

Role per raster can be changed in the sidebar under **Assign layers**.

> **RGB-only rasters have no near-infrared band**, so they cannot give true NDVI. In local mode the app uses the
> Green Leaf Index as a labelled proxy. Real NDVI is used in Earth Engine mode.

## Earth Engine (optional, enables live NDVI and the swipe map)

1. Create or pick a Google Cloud project with the **Earth Engine API** enabled and registered for EE access.
2. Tell the app the project, either way:
   - `export EE_PROJECT=your-project-id` (Windows: `set EE_PROJECT=your-project-id`), or
   - copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in `EE_PROJECT`.
3. Log in once: `make auth` (or `.venv/bin/earthengine authenticate`).
4. Check it works: `make check` (runs two small queries on the collections the dashboard uses).

For servers or Streamlit Community Cloud, use a service account instead: paste its key fields under
`[gee_service_account]` in `secrets.toml` (template included).

Without Earth Engine the header shows **offline** and the app runs on your local files.

## Docker

```bash
make docker-build
make docker-run EE_PROJECT=your-project-id      # mounts ./data and ~/.config/earthengine
# or by hand:
docker build -t s2-deforestation .
docker run --rm -p 8501:8501 -v "$PWD/data:/app/data" \
  -v "$HOME/.config/earthengine:/root/.config/earthengine:ro" -e EE_PROJECT=your-project-id s2-deforestation
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| First load takes 30-60 s with a large GeoTIFF | Normal: it is decoded once, then cached. Faster on a local SSD than a network drive |
| "Earth Engine offline" | Run `make check`; set `EE_PROJECT`; run `make auth` |
| Map is blank | The map libraries load from public CDNs, so check your network or proxy |
| Upload rejected as too large | Raise `maxUploadSize` in `.streamlit/config.toml` |
| Earth Engine timeout on a big region | Shrink the box, or set a coarser *Earth Engine analysis scale* under Advanced |
| `pip` fails on `rasterio` / `geopandas` | Use Python 3.10-3.12 on a 64-bit OS so prebuilt wheels are available |
