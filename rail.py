"""Reproducible synthetic single-track defect localisation benchmark."""
import argparse
import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
from shapely.geometry import LineString
import torch
from torch import nn

LENGTH = 50_000
CRS = "EPSG:32643"
TEST_SEGMENTS = (0, 8, 17)


def signed_error(estimate, truth):
    return (estimate - truth + LENGTH / 2) % LENGTH - LENGTH / 2


def simulate(seed):
    rng = np.random.default_rng(seed)
    angle = np.linspace(0, 2 * np.pi, 721)
    vertices = np.column_stack((9000 * np.cos(angle), 5700 * np.sin(angle)))
    vertices[-1] = vertices[0]
    vertices *= LENGTH / LineString(vertices).length
    track = LineString(vertices + [500_000, 2_100_000])
    segment = np.repeat(np.arange(20), 80)
    truth = segment * 2500 + rng.uniform(30, 2470, len(segment))
    offset = rng.uniform(-24, 24, len(segment))
    camera = (truth - offset) % LENGTH
    points = np.array([track.interpolate(s).coords[0] for s in camera])

    # A three-fix trace in travel order, with common drift and independent jitter.
    fix_offsets = np.array([-5, 0, 5])
    fix_chainage = (camera[:, None] + fix_offsets) % LENGTH
    fixes = np.array([track.interpolate(s).coords[0] for s in fix_chainage.ravel()])
    hdop = rng.uniform(0.7, 2.4, len(segment))
    drift = rng.normal(size=points.shape) * (hdop[:, None] * 3.2)
    fixes += np.repeat(drift, 3, axis=0) + rng.normal(0, 2.6, fixes.shape)
    wgs = gpd.GeoSeries(gpd.points_from_xy(*fixes.T), crs=CRS).to_crs(4326)
    gps = wgs.to_crs(CRS).map(track.project).to_numpy().reshape(-1, 3)
    corrections = signed_error(gps, gps[:, 1:2]) - fix_offsets
    anchor = (gps[:, 1] + corrections.mean(axis=1)) % LENGTH

    frames = []
    for displacement in offset:
        frame = np.clip(rng.normal(68, 12, (64, 112)), 0, 255).astype(np.uint8)
        for row in range(4, 64, 10):
            cv2.rectangle(frame, (16, row), (95, row + 2), 97, -1)
        for col in (32, 79):
            cv2.line(frame, (col, 0), (col, 63), 151, 4)
        y = int(round(32 - displacement / 0.9 + rng.normal(0, 1.3)))
        cv2.line(frame, (46, y), (65, y + int(rng.integers(-2, 3))), 238, 2)
        frames.append(frame)
    # Synthetic inspection metadata contains a noisy coarse offset and a quality flag.
    grade = rng.integers(0, 2, len(segment))
    record = 10 * np.round((offset + rng.normal(0, 8 + 5 * grade)) / 10)
    return track, segment, truth, anchor, np.stack(frames), hdop, corrections.std(1), grade, record


def visual_features(frames):
    features = []
    for frame in frames:
        _, mask = cv2.threshold(frame[:, 42:70], 200, 255, cv2.THRESH_BINARY)
        moments = cv2.moments(mask, binaryImage=True)
        area = moments["m00"]
        row = moments["m01"] / area if area else 32
        features.append(((32 - row) * 0.9 / 25, area / 60))
    return np.asarray(features)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.position = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
        self.vision = nn.Sequential(nn.Linear(2, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, position, vision):
        fused = torch.cat((self.position(position), self.vision(vision)), dim=1)
        return self.head(fused).squeeze(1)


def metrics(estimate, truth):
    error = np.abs(estimate - truth)
    circular = np.abs(signed_error(estimate, truth))
    return {"mae_m": float(error.mean()), "circular_mae_m": float(circular.mean()),
            "circular_p95_m": float(np.percentile(circular, 95))}


def evaluate(seed=2026):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    track, segment, truth, anchor, frames, hdop, spread, grade, record = simulate(seed)
    test = np.isin(segment, TEST_SEGMENTS)
    position = torch.tensor(np.column_stack((hdop, spread / 10, grade, record / 25)),
                            dtype=torch.float32)
    vision = torch.tensor(visual_features(frames), dtype=torch.float32)
    target = torch.tensor(signed_error(truth, anchor) / 25, dtype=torch.float32)
    model = Fusion()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.008)
    model.train()
    for _ in range(500):
        optimiser.zero_grad()
        loss = nn.functional.smooth_l1_loss(model(position[~test], vision[~test]), target[~test])
        loss.backward()
        optimiser.step()
    model.eval()
    with torch.no_grad():
        prediction = (anchor + 25 * model(position, vision).numpy()) % LENGTH
    image_only = (anchor + 25 * vision[:, 0].numpy()) % LENGTH
    report = {
        "seed": seed, "track_length_m": round(track.length, 6), "test_segments": list(TEST_SEGMENTS),
        "train_samples": int((~test).sum()), "test_samples": int(test.sum()),
        "gps_only": metrics(anchor[test], truth[test]),
        "calibrated_image_plus_gps": metrics(image_only[test], truth[test]),
        "learned_fusion": metrics(prediction[test], truth[test]),
        "per_test_segment": {
            str(s): metrics(prediction[segment == s], truth[segment == s]) for s in TEST_SEGMENTS
        },
    }
    return report, track, segment[test], truth[test], anchor[test], prediction[test], frames[test]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, help="Write the benchmark metrics as JSON")
    parser.add_argument("--predictions", type=Path, help="Write held-out predictions as WGS84 GeoJSON")
    args = parser.parse_args()
    report, track, segment, truth, anchor, prediction, _ = evaluate(args.seed)
    result = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    if args.predictions:
        points = gpd.GeoDataFrame(
            {"segment": segment, "predicted_chainage_m": prediction,
             "gps_chainage_m": anchor, "truth_chainage_m": truth,
             "circular_error_m": np.abs(signed_error(prediction, truth))},
            geometry=[track.interpolate(s) for s in prediction], crs=CRS,
        ).to_crs(4326)
        args.predictions.write_text(points.to_json(drop_id=True) + "\n", encoding="utf-8")
    print(result)
