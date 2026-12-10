> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 草甘膦连续结晶釜母液粒度分布微批分片聚合与重排等价 (`glycryst_align`)

面向草甘膦连续结晶生产装置（多级串联/并联结晶釜群）的母液粒度分布（PSD）与中位粒径 D50 微批聚合、有理数筛分级直方图融合及重排等价校准服务。项目严格采用 Python 3.11 纯标准库实现，不依赖任何第三方包，支持五种执行形态（单条、微批、整批、乱序重排、空槽填充）的严格数值一致，并通过 SQLite WAL 提供政策版本乐观锁、幂等去重、检查点快照与迟到分片撤回能力。

## 快速开始（本机 Python 3.11 直跑）

在项目根目录即可直接运行全量单元测试与命令行诊断程序：

```bash
# 使用标准库 unittest 执行全部测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若已安装 pytest，也可一键回归
PYTHONPATH=src pytest -q

# 运行连续结晶釜样本演示
PYTHONPATH=src python3 -m glycryst_align.cli demo

# 运行五态重排等价、大偏移与乐观锁故障回放
PYTHONPATH=src python3 -m glycryst_align.cli fault-replay

# 回放政策切换回滚、同版改尺度与发布闸门校准全流程
PYTHONPATH=src python3 -m glycryst_align.cli gate-replay

# 运行 O(N) 粒度折叠吞吐与内存峰值基准
PYTHONPATH=src python3 -m glycryst_align.cli bench --items 1500 --batches 15

# 启动内置 HTTP 诊断与结晶聚合接口
PYTHONPATH=src python3 -m glycryst_align.cli serve --host 127.0.0.1 --port 8000
```

## 模块划分与有向无环拓扑

工程按单向依赖图组织为 7 个独立子包（`M6 -> M1 -> M2 -> M3 -> M4 -> M5 -> M7`），跨子包交互仅限公开 `contracts` 与 `service` 接口：

| 子包 | 核心能力 |
| --- | --- |
| `glycryst_align.batch_vault` (M6) | SQLite WAL 结晶政策修订表、检查点快照、幂等键登记、乐观锁提交、迟到撤回、政策回滚与同版改尺度闸门状态 |
| `glycryst_align.mother_intake` (M1) | 多釜母液采样微批切分、空槽/冲洗釜零权重掩码与未来时间窗越界隔离 |
| `glycryst_align.sieve_scale` (M2) | 过饱和度/搅拌转速/母液 pH 版本化有理缩放、缺失哨兵屏蔽、零方差防除零与改尺度权重解析重定基 |
| `glycryst_align.kettle_fold` (M3) | 精确 `Fraction` 有理数筛分级直方图折叠与重排不变高阶矩融合 |
| `glycryst_align.granule_accum` (M4) | 粒度分布 D50 模型微批参数累积、指数安全梯度裁剪、版本代次强绑定与预测发布闸门裁决 |
| `glycryst_align.fines_arbiter` (M5) | 细晶爆发离群釜位降权与隔离裁决，同时保护晶种投加爬坡阶段的正常工艺波动 |
| `glycryst_align.crystal_check` (M7) | 批前批后粒度分布对账、五态等价对拍、故障回放及 O(N) 性能基准 |

## HTTP 诊断路由

- `GET /healthz`：服务就绪探针与当前政策修订号。
- `GET /routes`：查看全部可用 HTTP 端点。
- `GET /cryst/v1/policy`：读取当前生效的连续结晶政策参数。
- `GET /cryst/v1/policy/gate`：查看当前政策的预测发布闸门状态与裁决依据。
- `GET /cryst/v1/quarantine`：查看因细晶爆发被隔离的结晶釜分片。
- `POST /cryst/v1/policy/rollback`：政策切换失败后回滚至原政策，模型参数自原检查点接续。
- `POST /cryst/v1/policy/rescale`：同修订号改筛分尺度，权重解析重定基并重开校准发布闸门。
- `POST /cryst/v1/kettles/fold`：提交多釜母液采样批次，执行粒度直方图折叠、参数更新与检查点提交。
- `POST /cryst/v1/kettles/verify`：对输入批次执行批前批后粒度分布对账与五态等价验证。
- `POST /cryst/v1/kettles/retract`：撤回迟到异常生产批次并恢复至上一稳定检查点。

更多契约与演进边界说明请查阅 `docs/SPEC.md` 与 `docs/DESIGN.md`。

## 可选容器部署

项目提供单服务容器配置（宿主机端口 `18518` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18518/healthz
docker compose down --remove-orphans
```
