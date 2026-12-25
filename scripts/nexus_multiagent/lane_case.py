from scene import *
from infer import build

dest = D / "chain"
dest.mkdir(parents=True)
token, a = next(
    (t, x)
    for t, x in pickle.load(open(rows[0]["scenario_path"], "rb")).items()
    if t.endswith("8fb11d5808355072")
)
roles = build(a)[4]
keys = [k for k, r in roles.items() if r["role"] == "key"]
print(token, keys, roles["8c90b8341c6c58dd"])
assert roles["8c90b8341c6c58dd"]["role"] == "background"
pickle.dump({token: a}, open(dest / "scene.pkl", "wb"), 4)
(dest / "config.json").write_text(
    json.dumps(dict(keys=keys, asset_path=rows[0]["asset_path"]))
)
