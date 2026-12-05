# Multimodal Rail Defect Localisation

A Python research prototype that estimates defect chainage on a simulated 50 km rail loop using GPS traces, proximity imagery and synthetic inspection metadata.

![Held-out benchmark playback with a track map, simulated proximity frame and per-sample error](screenshot-segment-00.png)

[Demo video](demo.mp4) · [Second screenshot](screenshot-segment-17.png) · [Architecture diagram](architecture.md) · [Evaluation notebook](evaluation.ipynb) · [Full metrics](metrics.json)

## Run locally

Use Python 3.10–3.12 in a fresh environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rail.py --out metrics.json --predictions predictions.geojson
python demo.py --output .
```

Open `evaluation.ipynb` with a Jupyter-compatible editor, or execute it from the project root with `python -c 'import nbformat as n; from nbclient import NotebookClient; p="evaluation.ipynb"; b=n.read(p,4); NotebookClient(b, timeout=180).execute(); n.write(b,p)'`. Run `python demo.py --show` to generate and play the clip in an OpenCV window. Press Q or Escape to exit playback.

Each GeoJSON feature contains the inferred WGS84 location, predicted chainage, GPS anchor and evaluation error.

## Benchmark

The simulator generates 1,600 labelled captures in twenty contiguous 2.5 km segments. Segments 0, 8 and 17 contribute 240 held-out captures. The other 1,360 captures train the model. Seed 2026 controls simulation and model initialisation.

GeoPandas transforms three synchronized WGS84 fixes to UTM and the pipeline projects each fix to the known track. OpenCV estimates the bright marker centroid inside a central crop and converts vertical displacement to a signed along-track offset using 0.9 m per pixel. A PyTorch network fuses those image features with trace spread, simulated HDOP, inspection grade and a coarse inspection offset. Its predicted residual is added to the GPS chainage and wrapped to the loop. Simulator truth supplies supervised targets and evaluation labels.

Plain chainage MAE averages absolute differences between chainages in [0, 50,000). Circular MAE and circular P95 use the shortest distance along the loop. GPS-only and calibrated GPS-plus-image serve as baselines.

## Held-out results

| Method | MAE (m) | Circular MAE (m) | Circular P95 (m) |
|---|---:|---:|---:|
| GPS only | 13.03 | 13.03 | 26.50 |
| Calibrated image + GPS | 4.10 | 4.10 | 10.07 |
| Learned fusion | 4.23 | 4.23 | 10.48 |

Learned fusion meets the 8 m MAE target on the simulated split. Calibrated image + GPS has slightly lower error on this run.

## Assumptions and failure modes

- The track is known and consists of a single loop. Branches, crossings and parallel lines would need a track-selection step and route-aware error metrics.
- GPS traces, camera frames and inspection records share capture IDs and a known direction of travel. Clock drift, incorrect travel direction and mistaken record joins can shift the prediction systematically.
- The synthetic image places a bright marker using known linear calibration. Real perspective, vibration, occlusion and competing bright objects can break this alignment. Missing markers are encoded with zero area and zero displacement. Missing modalities were not benchmarked.
- The simulated inspection record is generated from a noisy relative offset. A field benchmark would need an independently collected proxy with comparable availability and error.
- Every example contains a defect. This benchmark measures localisation conditional on an observed defect. It supplies no evidence about field accuracy or defect detection.

Projection reference: [GeoPandas coordinate reference systems](https://geopandas.org/en/stable/docs/user_guide/projections.html).
