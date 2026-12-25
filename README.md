# Nexus · ADAgent · WorldEngine

多智能体交通场景生成与闭环仿真实验。Nexus 沿用仓库根目录，ADAgent 和独立 WorldEngine 分目录维护。

| 组件 | 源码与入口 |
|---|---|
| Nexus | [模型](nuplan_extent/planning/training/modeling/models/nexus.py) · [多车交互](scripts/nexus_multiagent/) · [交互图与采样研究](scripts/nexus_interaction/) |
| ADAgent | [主程序](adagent/agent/main.py) · [工具](adagent/tools/) · [Tool06](adagent/tools/tool06_policy_runner/real.py) |
| WorldEngine | [独立版本](WorldEngine/) · [ADAgent 内置版本](adagent/mcp_servers/worldengine/core/) · [NexusPolicy](adagent/mcp_servers/worldengine/core/projects/SimEngine/worldengine/components/agents/policy/nexus_policy.py) |

## 闭环接入

ADAgent 通过 Tool06 调用内置 WorldEngine。启用 Nexus 后，AgentManager 收集历史状态并向独立 Python 进程请求联合轨迹。自车和指定攻击车保留各自策略。独立 WorldEngine 保留原有目录，两个版本有差异。

[启动示例](scripts/nexus_multiagent/run_agent.sh) 会设置 ADAGENT_BACKGROUND_POLICY=nexus_policy。自动切换要求 native 模式、存在 collision_target_track 且未开启 collision_only。真实运行会调用外部模型服务，需配置本地认证、服务、场景、资产、仿真环境和权重。

- 根目录记为 NEXUS_ROOT，默认从 adagent 的父目录定位。按需设置 NEXUS_PYTHON，默认路径为 ../envs/nexus/bin/python。准备 ../checkpoints/nuplan.ckpt 和 artifacts/nuplan_evaluation/multicity128_official_v2/config.yaml。
- 在 adagent/environments 下按组件准备独立环境。参考 [依赖](adagent/requirements.txt)、[AlgEngine](WorldEngine/projects/AlgEngine/requirements.txt) 和 [SimEngine](WorldEngine/projects/SimEngine/requirements.txt)。本地填写 [API 配置](adagent/configs/api.json) 中的占位地址，密钥只通过环境变量或 adagent/.env 提供。检查各适配器 settings.json、backend_settings.json 中的 /opt 示例路径。
- 将 ADAGENT_SIMULATION 指向可用的评测目录。示例指定了历史场景 token，迁移时需匹配本地数据。旧版离线脚本可设置 NEXUS_SCENE_CATALOG 指向本地场景列表。仿真与回放数据、navsim_splits 场景清单、编译扩展、环境和模型权重均需另行准备。

## 研究进展

- [总体路线](docs/nexus_interaction_roadmap.md) 与 [交互图实施计划](docs/nexus_interaction_graph_plan.md)
- [风险驱动多车生成 V1–V6](results/nexus_multiagent/) 与 [轻量风险控制](results/nexus_multiagent/risk_control_v6/实验报告.md)
- [原始基线](results/nexus_interaction/baseline_v1/实验报告.md) · [平滑与裁剪消融](results/nexus_interaction/ablation_v2/实验报告.md) · [第三轮采样与事件挖掘](results/nexus_interaction/parallel_v3/实验报告.md) · [汇总指标](results/metrics/)

采样改进与交互挖掘仍为独立实验。第三轮筛出的 13 个车对通过规则方案换序及日志回放检查。Nexus 的自然采样尚未在同一候选事件中生成两种都满足质量要求的顺序。

## 本地检查

在已安装依赖的 Nexus 环境，从仓库根目录执行以下命令。

```bash
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_interaction:$PWD/third_party/nuplan-devkit"
python -B -m unittest discover -s scripts/nexus_interaction -p 'test*.py'
```

第三轮脚本 [run_v3.sh](scripts/nexus_interaction/run_v3.sh) 复用前两轮缓存及 nuPlan 数据，地图路径可设 NUPLAN_MAPS_ROOT。报告中的交互式页面需在本地生成。此源码快照不包含原始数据、API 认证、运行日志和独立 3DGS 构建工程。

[上游 Nexus 说明](README_UPSTREAM.md) · [原有交互工作](docs/NEXUS_HISTORY.md) · [依赖记录](DEPENDENCIES.lock.json) · [验证记录](VALIDATION.json) · [安全检查范围](SECURITY_AUDIT.json)

各组件和第三方代码沿用对应目录中的许可证。参见 [Nexus](LICENSE)、[ADAgent](adagent/LICENSE) 和 [WorldEngine](WorldEngine/LICENSE)。
