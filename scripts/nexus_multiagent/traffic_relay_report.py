"""Summarize the matched replay intervention and plot purple-car speeds."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PURPLE = "629900ac7e1057e7"


def kmh(run):
    return [frame[PURPLE][3] * 3.6 for frame in run["frames"]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    idm = json.loads((args.data / "relay_idm.json").read_text())
    nx = json.loads((args.data / "relay_nexus.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for occupied, record in idm.items():
        for seed, result in record["intervention"].items():
            rows.append(
                dict(
                    policy="IDM",
                    occupied=occupied,
                    seed=seed,
                    vx_reference_kmh=kmh(record["baseline"])[-1],
                    **result["stats"],
                )
            )
    for seed, record in nx.items():
        rows.append(
            dict(
                policy="Nexus",
                occupied="0",
                seed=seed,
                vx_reference_kmh=kmh(record["baseline"])[-1],
                **record["stats"],
            )
        )
    with (args.output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(
        1, len(nx), figsize=(5.5 * len(nx), 3.5), layout="constrained"
    )
    for plot, (seed, record) in zip(axes, nx.items()):
        idm_pair = idm["0"]
        pairs = [
            ("IDM", "#345d9d", idm_pair["baseline"], idm_pair["intervention"][seed]),
            ("Nexus controller", "#9a3973", record["baseline"], record["intervention"]),
        ]
        for title, color, baseline, intervention in pairs:
            time = [i / 2 for i in range(len(baseline["frames"]))]
            plot.plot(
                time,
                kmh(baseline),
                color=color,
                linestyle="--",
                label=f"{title} · green stays",
            )
            plot.plot(
                time,
                kmh(intervention),
                color=color,
                linewidth=2,
                label=f"{title} · green merges",
            )
        plot.axvline(record["stats"]["merge_s"], linewidth=1, color="#626d76")
        plot.set(
            title=f"Replay {seed}",
            xlabel="Time (s)",
            ylabel="Purple car speed (km/h)",
            ylim=(0, 43),
        )
        plot.grid(axis="y", alpha=0.2)
        plot.legend(fontsize=8, loc="lower left")
    figure.savefig(args.output / "purple_speed.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
