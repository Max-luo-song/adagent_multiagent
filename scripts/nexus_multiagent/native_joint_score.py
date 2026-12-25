"""Run Tool07 on completed native evaluation results."""

from closed_loop import *

setup()
from tools.tool07_failure_case_filter.real import run

tag = sys.argv[1] if len(sys.argv) > 1 else "livev5"
assert tag in ("livev5", "livev6", "livev7","livev8")
for mode in ["nx"]:
    d = D / tag / "chain"
    if not (d / (mode + ".json")).exists():
        continue
    result = d / (mode + "_07.json")
    if result.exists():
        continue
    a = json.loads((d / (mode + ".json")).read_text())["result"]
    z = run(
        dict(
            result_dir=a["result_dir"],
            scenario_pkl=str(d / "scene.pkl"),
            python=str(E / "simengine/bin/python"),
        )
    )
    print(tag, mode, z["status"], flush=True)
    assert z["status"] == "success"
    result.write_text(json.dumps(z, default=str, indent=2))
