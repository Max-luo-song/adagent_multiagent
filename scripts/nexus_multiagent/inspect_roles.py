from infer import *

d = D / sys.argv[1]
g = sys.argv[2]
assets = {
    k
    for l in (d / (g + ".render")).read_text().splitlines()
    for _, k, ok, _ in [json.loads(l)]
    if ok
}
for k, r in json.loads((d / "roles.json").read_text()).items():
    if r.get("role") == "background" or k in assets:
        print(
            k,
            k in assets,
            r["role"],
            round(r.get("distance", 0)),
            round(r.get("speed", 0), 1),
            r.get("reject", ""),
            r.get("control"),
        )
