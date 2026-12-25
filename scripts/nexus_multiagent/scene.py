import os
from pathlib import Path
import json, pickle, sys

N = Path(__file__).resolve().parents[2]
H = N
D = N / "artifacts/nexus_multiagent"
RUN = os.getenv("NEXUS_RUN", "")
if RUN:
    assert RUN.isalnum()
    D = D / RUN
catalog = Path(os.environ.get("NEXUS_SCENE_CATALOG", H / "multiagent/navtest288_multivehicle.html"))
rows = json.JSONDecoder().raw_decode(
    catalog
    .read_text()
    .split("const DATA = ")[1]
)[0] if catalog.is_file() else []


def row(i):
    return next(
        r
        for r in rows
        if r["short_token"] == ["557a287c11cc5960", "1786ef7edac65502"][i]
    )


if __name__ == "__main__":
    i = int(sys.argv[1])
    r = row(i)
    d = D / str(i)
    assert not (d / "A.pkl").exists(), "Use a fresh NEXUS_RUN directory"
    d.mkdir(exist_ok=True)
    (d / "index.json").write_text(json.dumps(r, indent=2))
    a = pickle.loads(Path(r["scenario_path"]).read_bytes())[r["token"]]
    (d / "A.pkl").write_bytes(pickle.dumps({r["token"]: a}, 4))
    print(a.keys(), a["metadata"].keys())
    for k, v in a.items():
        print(k, str(v)[:160] if k not in ["metadata", "map_features"] else len(v))
    b = pickle.loads(Path(r["pkl_path"]).read_bytes())
    print(type(b), str(b)[:300])
