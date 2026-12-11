> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 消防云梯车液压支腿地形跨距择优微批梯度累积与数值对齐 (`outrigger_span_r`)

面向消防中队多云梯车协同出警的地形承载勘察与液压支腿展开构型排序引擎。纯 Python 3.11 标准库实现，零第三方依赖，支持本机 0 秒直跑测试、微批梯度确定性归约、高危塌陷分片隔离与 SQLite WAL 撤回回滚。

## 本机快速验证与 CLI 探测

无需安装任何第三方包，直接在项目根目录执行单元测试与命令行探测：

```bash
# 运行全量单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本机已装 pytest，亦可直接运行
PYTHONPATH=src pytest -q

# 端到端演示（含单条/微批/合批/乱序/分片五态一致性校验）
PYTHONPATH=src python3 -m outrigger_span_r demo

# 吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m outrigger_span_r bench --sites 600 --batch-size 32

# 暗井塌陷、哨兵缺失、窄巷长尾保留与迟到分片撤回回放
PYTHONPATH=src python3 -m outrigger_span_r fault-replay

# 启动纯标准库 HTTP 服务（默认监听 8080）
PYTHONPATH=src python3 -m outrigger_span_r serve --host 127.0.0.1 --port 8080
```

## 核心子系统架构

代码位于 `src/outrigger_span_r/`，按有向无环依赖划分为七个独立子包：

| 子包目录 | 职责概要 |
| --- | --- |
| `terrain_intake` | 消防中队地形勘察候选接入、半开时间窗裁剪、空支腿槽位掩码过滤与规范键微批切分 |
| `load_normal` | 版本化地基承载压应力/地面倾角/风载力矩/展开跨距比缩放、缺失哨兵隔离、极端量纲稳健映射与零方差保护 |
| `jack_combiner` | 多消防分队分片确定性归约，基于规范排序与有理数锚点平移二阶矩合并，保证五种执行拓扑结果严格一致 |
| `tilt_veto` | 地下暗井塌陷与倾角尖峰硬否决、传感尖峰平滑降权，同时保留老旧窄巷单侧不对称展开长尾救援构型 |
| `span_scorer` | 安全规则代次锁定的支腿跨距排序模型、换版强制清零微批缓存、L2 正则与梯度范数裁剪步进 |
| `truck_journal` | SQLite WAL 持久化日志，提供批次幂等去重回执、乐观锁版本号冲突校验与迟到分队分片撤回回滚 |
| `chassis_audit` | 批前/批后候选排序残差对账、五态数值等价验证器与线性吞吐/P95/内存基准 |

## HTTP API 路由

`serve` 模式基于标准库 `http.server.ThreadingHTTPServer` 提供以下 JSON 接口：

- `GET /healthz`：服务存活与 SQLite WAL 状态检查
- `GET /routes`：查询已注册路由清单
- `POST /ladder/outriggers/rank`：提交多中队候选支腿构型批次，执行微批梯度更新并返回排序与对账结果
- `GET /ladder/journal`：查看安全规则代次、幂等回执与权重检查点历史
- `POST /ladder/shards/retract`：撤回迟到或误报消防分队分片，并从锚点检查点确定性重放剩余有效分片
- `POST /ladder/rules`：注册或基于乐观锁更新安全规则代次权重

更多架构说明与契约细节请参阅 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## 可选容器部署（Docker Compose）

如需以单容器方式在宿主机 `18561` 端口暴露服务，可执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18561/healthz
```
