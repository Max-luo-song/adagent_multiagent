"""Build the side-by-side replay from the recorded seed-three case."""

import argparse
from pathlib import Path

from cascade_check import json, measure, root, traj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    nexus = json.loads((root / "3_16_3.4.json").read_text())
    idm = json.loads((root / "idm_16_3.4.json").read_text())
    stats = measure(nexus)
    assert stats["pass_chain"]

    def track_pair(recording, left, right):
        return [
            [traj(recording, arm, car).round(5).tolist() for car in ("ego", "B", "C")]
            for arm in (left, right)
        ]

    data = {
        "direct": track_pair(nexus, "base", "brake"),
        "relay": track_pair(nexus, "hold", "transfer"),
        "idm": track_pair(idm, "base", "brake"),
        "times": [stats["B_sec"], stats["C_sec"], stats["replay_sec"]],
    }
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    args.output.write_text(template.replace("__REPLAY_DATA__", json.dumps(data)), encoding="utf-8")


if __name__ == "__main__":
    main()
