from interaction_eval import *
from collections import defaultdict


def summarize():
    results = read(OUT / "results.json")
    assert len(results) == 6
    allpairs = [p for r in results for p in r["pairs"]]
    cases = ["nx", "idm", "cv"]

    def stats(ps):
        return {
            g: {k: float(np.mean([p[g][k] for p in ps])) for k in ps[0][g]}
            for g in cases
        }

    subsets = {
        "全部": allpairs,
        "前三场": [p for r in results[:3] for p in r["pairs"]],
        "后三场": [p for r in results[3:] for p in r["pairs"]],
        "跟驰候选": [p for p in allpairs if p["kind"] == "follow"],
        "汇入候选": [p for p in allpairs if p["kind"] == "merge"],
        "完整四秒": [p for p in allpairs if p["n"] == 8],
        "无重叠": [p for p in allpairs if not p["touch"]],
    }
    for r in results:
        subsets[r["scene"]] = r["pairs"]
    rows = []
    for k, ps in subsets.items():
        if not ps:
            continue
        m = stats(ps)
        win = sum(p["nx"]["relative_m"] < p["idm"]["relative_m"] for p in ps)
        rows.append(
            "|"
            + k
            + "|"
            + str(len(ps))
            + "|"
            + str(win)
            + "|"
            + "|".join(f"{m[g]['relative_m']:.3f}" for g in cases)
            + "|"
        )
    m = stats(allpairs)
    report = [
        "# Nexus 与 WorldEngine IDM 的多车对照",
        "",
        f"同一批 {sum(len(r['ids']) for r in results)} 辆背景车，{len(allpairs)} 对满足共同可见要求。每对先按时间平均，再等权汇总。以下误差越小越好。",
        "",
        "|样本|车对数|Nexus 优于 IDM 的对数|Nexus 相对位置误差 m|IDM|匀速外推|",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "|指标|Nexus|IDM|匀速外推|相对 IDM 降幅|",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("relative_m", "两车相对位置 m"),
        ("gap_mae_m", "中心距 m"),
        ("closing_mae_mps", "中心距变化率 m/s"),
        ("ade_m", "车对内单车位置 m"),
    ]:
        report.append(
            "|"
            + label
            + "|"
            + "|".join(f"{m[g][key]:.3f}" for g in cases)
            + f"|{1-m['nx'][key]/m['idm'][key]:.1%}|"
        )
    report += [
        "",
        "## 重叠检查",
        "包围框交集超过 0.01 平方米且涉及接管车，每组按车对去重。与记录中出现过重叠的相同车对分开统计。几何重叠不等同于定责碰撞。",
    ]
    for g in ["ref", "nx", "idm"]:
        report.append(
            f"- {g} 共 {sum(len(r['contacts'][g]) for r in results)} 对，记录中未出现过的有 {sum(len(set(r['contacts'][g])-set(r['contacts']['ref'])) for r in results)} 对。"
        )
    report += [
        "",
        "## 前车干预",
        "对跟驰候选仅更改前车，保持槽位和其他输入一致，使用 0、1、2 三个随机种子。每对先跨种子平均。",
    ]
    for name in ["probe", "ablation"]:
        data = read(I / (name + ".json"))
        (OUT / (name + ".json")).write_text(json.dumps(data, indent=2))
        bypair = defaultdict(list)
        for v in data:
            bypair[v["scene"], v["follower"], v["lead"]].append(v)
        assert all(len(vals) == 3 for vals in bypair.values())

        def agg(fn):
            return np.array(
                [np.mean([fn(x) for x in vals]) for vals in bypair.values()]
            )

        if name == "probe":
            y = agg(lambda v: v["delta"])
            report.append(
                f"- 前三场 {len(y)} 对。前车历史末速度降低 2 m/s 后，{(y<0).sum()} 对的后车在一秒后纵向速度降低，整体平均变化 {y.mean():.3f} m/s。"
            )
        else:
            y = agg(lambda v: v["full"]["ade"])
            w = agg(lambda v: v["hidden"]["ade"])
            e = agg(lambda v: v["effect_m"])
            report.append(
                f"- 六场 {len(y)} 对。保留和屏蔽前车时，后车下一秒两帧平均位置误差为 {y.mean():.4f} 和 {w.mean():.4f} m，保留前车时 {sum(y<w)} 对更准。两种输入下后车一秒后位置平均相差 {e.mean():.4f} m。"
            )
    report += [
        "",
        "## 口径与限制",
        "从 HTML 索引 30 个场景按前四帧候选车对数降序选六场。前三场跑完后按原排序追加三场，参数不变。全程使用未编辑场景，没有合成攻击车。筛选基于朝向、横向距离和恒速最近接近距离，属于潜在交互，没有人工确认让行。原生引擎还按完整轨迹的位移离散程度划分动静，影响可接管集合。Nexus 模型仅接收地图和滚动历史。",
        "每次只取两步，评测八步，每步 0.5 秒。两车均接管且至少有两步连续共同记录才计入。相对位置误差是两车位移向量与记录向量之差的模。匀速外推固定接管前末速度，作为离线参照。重叠后仍有轨迹的，主表保留，另报从未发生重叠的样本。不同车对可能共用同一辆车，不能视为独立重复。",
        "视频 comparison.mp4 选完整跟驰候选中车距误差差值的两端及中位样本，蓝色为后车，橙色为前车。首次涉及高亮车的重叠即定格。所有数值见 results.json。",
    ]
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report[:12] + report[19:33]))


if __name__ == "__main__":
    summarize()
