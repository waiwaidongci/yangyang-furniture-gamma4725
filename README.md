# 二手布面家具清洁耗量配给

南樟社区循环中心三人家具翻新工位的纯后端工作流。每张布面椅或软垫登记面积、吸水性、前次测试残痕及污染评分。固定一杯用量常造成小垫剩液、大椅中途取液，工作台没有分次领用记录。向配料岗交接每件预估水基清洁液用量和补给优先级，按量杯刻度与当班可领毫升数分配。

## 本机启动

```bash
cp .env.example .env
python3 -c 'import pathlib,secrets; p=pathlib.Path(".env"); s=p.read_text(); p.write_text(s.replace("replace-with-a-random-string-of-32-or-more-characters",secrets.token_hex(32))); p.chmod(0o600)'
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18309/healthz
curl --fail http://127.0.0.1:18309/api/workflow
```

直接访问 API 使用端口 19309，通过网关使用 18309，PostgreSQL 映射至 17809。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `nanzhang-upholstery-fluid-F11.csv` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-furniture-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/upholstery-cleaning-logs` 定位 `nanzhang-upholstery-fluid-F11.csv`。自有批次通过 `POST /api/upholstery-cleaning-logs` 以名称和 JSON 行导入。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。该结果的 `handoff.review_ids` 列出待复核项。
5. 审核员检查 Gamma 广义线性回归 指标 `holdout_gamma_deviance`。门槛为 ≤ 0.065，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18309/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-furniture-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 容量约束交接

审批通过后，`GET /api/runs/{id}/release/upholstery-station-allocation?capacity=5` 生成本班次计划。
容量接受 0–500 的整数。容量为 0 时交接项为空，同时保留本批的需求摘要。下游可用返回的输入 SHA-256 定位源批次。

### 配料间交接

用 `nanzhang-upholstery-fluid-F11.csv` 将以往软垫和布面椅的实测用量与本周等待工单合并录入。输入面积、吸水百分比、污渍等级及是否需要二次测试。训练部分至少有 30 个严格正值，候排工单用量填零。队龄和布类用于配给汇总。

Gamma 回归使用对数链接函数和面积的 `log1p` 变换，固定切分留出四分之一历史，按 Gamma 偏差及毫升绝对误差评估。留出实绩与估计的比分位数换算整杯余量，向上取整到 25 mL。超出模型可见测量范围的家具进入小块试用队列，工位仍可读取模型估计作复核参考。

配料包含现成的水基液体耗量与台账分配。排程优先较早进件，整杯配给。为了方便在容量限制内做小范围试配，`capacity` 的每单位代表 25 mL 刻度；容量 5 即 125 mL。返回剩余毫升、按布类汇总、试用和延期编号。

### 共用量杯与补称改差

获批 Gamma 产物中的 `expected_fluid_ml` 是逐椅估量。配料/值班台可登记“杯—椅”使用图：每个量杯有当期实耗总量，每条边表示某椅从该杯取用的非负毫升数；一把椅可连接多个杯，一个杯也可服务多把椅。领域模块 `backend/src/domain/cup_reconciliation.py` 将图拆成相连杯组，并求解：

- 每个杯的边用量之和等于该杯实耗；
- 补称过的椅，其所有杯边用量之和等于实测值；
- 所有用量非负；
- 其余椅的最终总量与获批 Gamma 估量的平方误差之和最小。

求解使用 HiGHS 线性可行性检查与 SLSQP 凸二次规划；约束冲突时返回 `409 cup_group_infeasible`，该组保持/进入 `blocked`，结班被暂停。

HTTP 流程（写操作需要 `analyst`，读操作任意已登录角色）：

```bash
# 1) 登记杯组。给 run_id 时，估量必须来自已审批发布的 Gamma 产物；
#    也可以在无 run_id 的独立试算中直接提交 estimates。
curl --fail http://127.0.0.1:18309/api/cup/reconciliations \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{
    "station_id":"station-1", "shift_key":"F11-AM",
    "run_id":"<approved-run-uuid>",
    "cups":[{"cup_id":"CUP-01","volume_ml":125.0}],
    "usages":[
      {"cup_id":"CUP-01","chair_id":"cloth-001"},
      {"cup_id":"CUP-01","chair_id":"cloth-002"}
    ],
    "measurements":[]
  }'

# 2) 按返回的 group_id 结班；重试使用同一个 Idempotency-Key。
curl --fail -X POST \
  http://127.0.0.1:18309/api/cup/groups/<group_id>/close \
  -H "Authorization: Bearer $TOKEN" -H 'Idempotency-Key: close-F11-AM-01'

# 3) 晚到补称。未结杯组直接用新量重算并在结班时生效；
#    已结杯组保留 original_allocation 原数，只把逐椅改差记入 current_shift_key，
#    调整行的 station_id 仍是原工位。相同 record_key 重试只回放首次结果。
curl --fail -X POST http://127.0.0.1:18309/api/cup/reweighs \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{
    "record_key":"reweigh-F11-0001",
    "chair_id":"cloth-001",
    "measured_ml":82.5,
    "current_shift_key":"F11-PM"
  }'

# 4) 按椅号回读原摊、当前摊、累计改差和每条调整记录。
curl --fail http://127.0.0.1:18309/api/cup/chairs/cloth-001/ledger \
  -H "Authorization: Bearer $TOKEN"
```

补称与结班在同一进程内由杯组账本锁串行化，并写入单调 `journal` 序号；谁先提交落账，另一操作就按 `open → close` 或 `closed → adjustment` 路径处理。`record_key`、关闭幂等键和调整行唯一键保证重试不重复记差。需要关闭整班时调用 `POST /api/cup/shifts/{shift_key}/close`；不可行的相连杯组会在 `blocked_groups` 中返回，其余可结组照常关闭。

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `fabric` | 类别字符串 |
| `area_m2` | 0.05–25 |
| `absorbency_pct` | 0–100 |
| `soil_grade` | 1–5 |
| `retest_needed` | 0–1 |
| `queue_hours` | 0–72 |
| `used_ml` | 0–8000 |
| `observed` | 0–1 |

调优字段为 `reserve_quantile`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛、样本和共用量杯对账求解/账本。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询。
- `backend/tests/` 覆盖杯组 QP、连通分量、补称/结班顺序、幂等、并发和 HTTP 流程；在 `backend/` 执行 `python -m pytest`。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发使用 Python 3.11.2，容器构建时验证补丁版本。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
