"""Capture the benchmark's live Matplotlib views and an H.264 playback."""
import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from rail import LENGTH, TEST_SEGMENTS, evaluate, signed_error


def capture(destination):
    destination.mkdir(parents=True, exist_ok=True)
    report, track, segments, truth, gps, predicted, images = evaluate()
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#101a2b")
    grid = fig.add_gridspec(2, 2, left=.075, right=.94, bottom=.13, top=.79,
                           width_ratios=[1.25, 1], wspace=.34, hspace=.72)
    network = fig.add_subplot(grid[:, 0])
    camera = fig.add_subplot(grid[0, 1])
    detail = fig.add_subplot(grid[1, 1])
    fig.text(.075, .925, "Rail defect localisation", size=28, weight="bold")
    fig.text(.075, .865, "SYNTHETIC BENCHMARK  /  50 KM LOOP  /  HELD-OUT PLAYBACK",
             color="#9bb1cc", size=12)
    fig.text(.075, .045, "Held-out circular MAE", color="#9bb1cc")
    for x, label, name in [(0.31, "GPS", "gps_only"),
                           (0.48, "GPS + image", "calibrated_image_plus_gps"),
                           (0.73, "Fusion", "learned_fusion")]:
        value = report[name]["circular_mae_m"]
        fig.text(x, .045, f"{label}   {value:.2f} m", weight="bold")

    def coords(positions):
        return (np.array([track.interpolate(float(s)).coords[0] for s in positions])
                - [500_000, 2_100_000]) / 1000

    route = coords(np.linspace(0, LENGTH, 801))
    colors = ["#f3bc69", "#f9faff", "#52ddca"]
    writer = imageio_ffmpeg.write_frames(
        str(destination / "demo.mp4"), (1280, 720), fps=12, codec="libx264",
        macro_block_size=1, output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for number, segment in enumerate(TEST_SEGMENTS):
            subset = np.flatnonzero(segments == segment)
            ordered = subset[np.argsort(truth[subset])]
            for sample, row in enumerate(ordered[5::10][:7]):
                for axis in (network, camera, detail):
                    axis.clear()
                    axis.set_facecolor("#17253a")
                network.plot(*route.T, color="#526783", lw=2)
                for held in TEST_SEGMENTS:
                    block = coords(np.linspace(held * 2500, (held + 1) * 2500, 51))
                    network.plot(*block.T, color="#52ddca", lw=3, alpha=.7)
                network.scatter(*coords([truth[row]]).T, s=125, color="#52ddca",
                                edgecolors="white", zorder=3)
                network.set_title(f"Track map  ·  held-out segment {segment:02}", loc="left")
                network.set(xlabel="Local easting (km)", ylabel="Local northing (km)",
                            aspect="equal", xlim=(-11, 11), ylim=(-8, 8))
                network.grid(alpha=.16)
                camera.imshow(images[row], cmap="gray", vmin=0, vmax=255, aspect="auto")
                camera.set_title("Synthetic proximity frame", loc="left")
                camera.set(xticks=[], yticks=[])
                gps_delta = float(signed_error(gps[row], truth[row]))
                model_delta = float(signed_error(predicted[row], truth[row]))
                detail.scatter([gps_delta, 0, model_delta], [2, 1, 0], color=colors, s=85)
                detail.axvline(0, lw=1, color="#8397b1", alpha=.6)
                limit = max(40, abs(gps_delta) + 5, abs(model_delta) + 5)
                detail.set(yticks=[0, 1, 2], yticklabels=["Fusion", "Truth", "GPS"],
                           xlim=(-limit, limit), ylim=(-.6, 2.6), xlabel="Offset from truth (m)")
                detail.set_title(f"Chainage {truth[row] / 1000:.3f} km  ·  error {abs(model_delta):.1f} m",
                                 loc="left")
                detail.grid(axis="x", alpha=.18)
                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba())
                frame = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
                if sample == 3 and number in (0, 2):
                    fig.savefig(destination / f"screenshot-segment-{segment:02}.png", dpi=100)
                for _ in range(15):
                    writer.send(frame.tobytes())
    finally:
        writer.close()
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--show", action="store_true", help="Play the generated video using OpenCV")
    args = parser.parse_args()
    matplotlib.use("Agg")
    capture(args.output)
    if args.show:
        video = cv2.VideoCapture(str(args.output / "demo.mp4"))
        try:
            while True:
                success, frame = video.read()
                if not success:
                    break
                cv2.imshow("Rail defect localisation", frame)
                if cv2.waitKey(83) & 0xFF in (27, ord("q")):
                    break
        finally:
            video.release()
            cv2.destroyAllWindows()
