# `glycryst_align` 数据契约与接口规范

## 1. 核心数据结构

### 1.1 `CrystalPolicyRev` (`batch_vault.contracts`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `policy_id` | `str` | 结晶工艺政策标识（如 `cryst-p1`） |
| `revision_no` | `int` | 乐观锁单调递增修订号 |
| `supersat_center` | `float` | 过饱和度参考中心 |
| `rpm_center` | `float` | 搅拌转速参考中心（rpm） |
| `ph_center` | `float` | 母液 pH 参考中心 |
| `scale_widths` | `tuple[float, float, float]` | 三个特征对应的缩放跨度 |
| `zero_spread_floor` | `float` | 零方差保护阈值 |
| `step_size` | `float` | D50 线性模型梯度更新步长 |
| `grad_cap` | `float` | 梯度范数裁剪上限 |
| `fines_limit_pct` | `float` | `<50um` 细晶爆发告警比例阈值（0 ~ 1） |
| `d50_residual_limit` | `float` | D50 粒径残差告警阈值（um） |
| `init_params` | `tuple[float, float, float]` | 初始模型特征权重 |
| `init_intercept` | `float` | 初始 D50 截距（um） |

### 1.2 `KettleSnapshot` (`mother_intake.contracts`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `snap_id` | `str` | 采样帧全局唯一标识 |
| `kettle_code` | `str` | 结晶釜编号（空槽可标 `RINSE`/`VACANT`） |
| `event_ts` | `int` | 采样 Unix 秒级时间戳 |
| `supersat_ratio` | `float` | 过饱和度比值 |
| `agitator_rpm` | `float` | 搅拌桨转速（rpm） |
| `mother_ph` | `float` | 母液 pH |
| `sieve_bins` | `tuple[float, float, float, float, float]` | 五档粒度筛分质量占比（<50, 50-100, 100-200, 200-400, >400 um） |
| `d50_micron` | `float` | 实测中位粒径 D50（um） |
| `vacant_tank` | `bool` | 是否为空槽或批对齐填充槽 |
| `seeding_stage` | `bool` | 是否处于晶种投加爬坡阶段 |
| `campaign_lot` | `str` | 生产批次分片号 |

### 1.3 `FoldedPsdMetrics` (`kettle_fold.contracts`)

记录经定分母有理数折叠后的五档规范直方图（`normalized_sieve_bins`）、细晶占比（`fines_fraction`）、特征均值/方差、D50 均值/方差、精确梯度向量与加权均方误差。

## 2. SQLite WAL 表清单 (`batch_vault`)

- `cryst_policy_revs`：存储政策修订 JSON、激活状态与 `revision_no` 乐观锁列。
- `cryst_vault_ckpts`：存储按单调序号索引的模型参数、截距、累积样本数及提交/撤回状态。
- `cryst_dedup_keys`：存储幂等键、载荷摘要与缓存响应，防重复提交。
- `cryst_quarantined_kettles`：存储细晶爆发隔离或降权釜位记录。
- `cryst_trace_entries`：存储版本发布、检查点提交、撤回回滚、政策回滚、同版改尺度与发布闸门裁决的追踪事件。
- `cryst_publish_gates`：按 `policy_id` 存储预测发布闸门状态（`CALIBRATING`/`PUBLISHED`）、最少校准批数、已校准批数、最近偏差与裁决依据。

## 3. HTTP 接口契约

- `GET /healthz` -> `200 {"ok": true, "policy_id": "...", "revision_no": N, "ckpt_key": "...", "publish_state": "..."}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /cryst/v1/policy` -> `200 {CrystalPolicyRev JSON}`
- `GET /cryst/v1/policy/gate` -> `200 {"policy_id": "...", "revision_no": N, "state": "...", "gate": {PublishGateRow JSON} | null}`
- `GET /cryst/v1/quarantine` -> `200 {"count": N, "records": [...]}`
- `POST /cryst/v1/policy/rollback` -> 接收 `policy_id`, `note`；将生效政策回滚至指定政策并返回其原检查点参数。
- `POST /cryst/v1/policy/rescale` -> 接收 `scale_widths`，可选 `centers`, `note`, `min_calib_batches`；同修订号改筛分尺度、解析重定基权重并重开发布闸门。
- `POST /cryst/v1/kettles/fold` -> 接收 `dedup_key`, `window_floor_ts`, `window_ceil_ts`, `snapshots`；返回折叠 PSD、更新参数、检查点键与 `publish` 发布裁决。
- `POST /cryst/v1/kettles/verify` -> 接收 `window_floor_ts`, `window_ceil_ts`, `snapshots`；返回批前批后对账与五态等价报告。
- `POST /cryst/v1/kettles/retract` -> 接收 `campaign_lot`, `note`；撤回指定生产批次并返回回滚后检查点。

## 4. 版本回滚、同版改尺度与发布闸门语义

- **政策回滚**：`rollback_policy` 不新建修订号，仅将 `current_flag` 切回目标政策；目标政策的 LIVE 检查点链保持原样，后续折叠与下游校验（`verify`、`healthz` 等默认按生效政策走）自动接续原参数。回滚动作写入 `POLICY_ROLLBACK` 追踪事件。
- **同版改尺度**：`rescale_policy` 保持 `revision_no` 不变，原地更新政策 JSON；旧权重按 `p'_i = p_i·w'_i/w_i`、`b' = b + Σ p_i(c'_i−c_i)/w_i` 解析重定基（零方差死通道权重归零并标记），新检查点链接在原基准之上（`prev_ckpt_key` 链与 `seen_kettles` 均保留），同时写入 `POLICY_RESCALED` 事件并重开发布闸门。跨越改尺度检查点的批次撤回会被拒绝，须先反向改回尺度。
- **发布闸门**：改尺度后闸门进入 `CALIBRATING`，首批预测默认不发布；每批仅以当批加权残差偏差评估（O(1)，不做全量重算），须累计不少于 `min_batches` 个校准批且偏差不超过 `d50_residual_limit` 才转为 `PUBLISHED`。每次裁决（`PREDICTION_PUBLISHED`/`PREDICTION_DEFERRED`）连同批数、偏差与限值写入追踪表作为发布依据。激活同政策的新修订号会清除其旧闸门状态。
