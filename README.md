# S5-SAI-032 · 拜访纪要虚构评测集与抽取质量离线评测

本项目是会员空间平台招商 AI 场景（任务名：`visit_minutes`，套件标识：`sai.visit_minutes`，工具域：`biz_ai`）的独立离线评测交付工程，提供：

1. **30 份 100% 虚构脱敏离线评测集**（`data/eval/visit_minutes.jsonl`）及其确定性导出的 `S5-EVAL-002` 交换格式用例集（`evals/suites/sai.visit_minutes/cases.jsonl`），覆盖首次拜访、需求沟通、带看、复访 4 类业务场景，包含语音转写与手写要点两种输入形态、5 份超 6,000 字长转写与 22 份口头报价诱饵样本，且 0 真实客户/个人实体、0 真实商业品牌/机构名、0 未知方括号占位符、0 手机号与 0 邮箱；
2. **全量数据、`cases.jsonl`、零 PII 与正式交付物实名实体防回归校验工具**（`scripts/verify_dataset.py`），在全仓库 24 个可扫描文本文件上强制校验 0 手机号、0 邮箱及 `S5-EVAL-007` 全部 8 类扩展 PII，并在全部正式交付物上校验 0 真实商业品牌/机构名、UTF-8 无 BOM 物理行切分、`S5-SAI-008 money_guard`、实体与标注交叉一致性、`S5-EVAL-002` `cases.jsonl` 9 顶层键与 `allowed_tags` 白名单，以及 `reports/error_analysis.md` 真实数据关联校验；
3. **离线双路径评测框架与 CLI**（`python -m app.modules.sai.eval run --task visit_minutes`），内建 7 项核心指标引擎、精确最大基数最大权二分图匹配、全条目反事实臆造与越界证据后置保护、精确整数交叉相乘门禁、8 类 `need_type` 细分、`chunked` vs `unchunked` 双路径与超阈值子集对比、3 项硬门槛非零退出码门禁，以及与上游 `S5-EVAL` 对齐的插件注册与内网 IP 钉选 HTTP 适配桩；
4. **正式离线评测报告、机器可读指标与 14 条零漂移真实错例分析**（`reports/visit_minutes_eval_report.md`、`reports/metrics.json`、`reports/error_analysis.md`）与覆盖核心契约、安全护栏、反事实攻防及正负向 `subprocess` 硬门槛端到端的全量自动化测试套件（`tests/test_visit_minutes_eval.py`）。

---

## 1. 仓库目录结构

```text
.
├── .env.example                                   # 本地/内网环境变量配置模板（无硬编码密钥）
├── .gitignore
├── AGENTS.md                                      # 仓库合规红线与工程约定
├── README.md                                      # 项目总览、架构边界、对接契约与实测结果
├── pyproject.toml                                 # Python 3.11+ 打包、data-files 资源声明与 s5_eval.tasks entry point
├── app/
│   └── modules/
│       └── sai/
│           └── eval/
│               ├── __init__.py                    # 公共导出（register_task / run_suite / money_guard.check / check_evidence_seq_bounds 等）
│               ├── __main__.py                    # python -m app.modules.sai.eval 入口
│               ├── cli.py                         # CLI 参数解析、报告渲染、路径防覆写与退出码控制
│               ├── extractor.py                   # 双路径切块/截断、确定性基线与 baseline/file/http_local（IP 钉选）适配器
│               ├── metrics.py                     # 7 项核心指标、精确二分图匹配、反事实护栏与精确整数门禁
│               ├── money_guard.py                 # S5-SAI-008 Schema 层 + 内容层统一区间合并净化器、Allowlist 与 check() 门面
│               ├── registry.py                    # S5-EVAL TaskRegistry、register_task、export_s5_eval_cases_jsonl 与 run_suite 适配桩
│               └── schemas.py                     # S5-SAI-026 输出 Schema、样本 Schema、共享证据边界校验与平台审计字段模型
├── data/
│   └── eval/
│       └── visit_minutes.jsonl                    # 30 份 100% 虚构脱敏评测源数据集（VM-001 ~ VM-030，UTF-8 无 BOM 纯 LF）
├── evals/
│   └── suites/
│       └── sai.visit_minutes/
│           ├── suite.yaml                         # S5-EVAL-001 / S5-EVAL-002 对齐套件元数据清单
│           └── cases.jsonl                        # 由 visit_minutes.jsonl 经 export_s5_eval_cases_jsonl 确定性导出的 30 条交换用例
├── reports/
│   ├── visit_minutes_eval_report.md               # 正式 CLI 实跑评测报告（全 7 项指标 + 双路径对比）
│   ├── metrics.json                               # 正式 CLI 实跑机器可读全量指标与逐样本诊断
│   └── error_analysis.md                          # 14 条零漂移且全分支实证的真实错例与合规拦截剖析报告
├── scripts/
│   └── verify_dataset.py                          # 数据集分布、money_guard、全库零 PII、交付物零品牌与错例报告校验脚本
└── tests/
    └── test_visit_minutes_eval.py                 # 全量单元/契约/对抗回归/正负向 subprocess 端到端验收测试
```

---

## 2. 架构、合规设计与契约边界说明

### 2.1 `S5-SAI-026` 输出 Schema、独立校验接口与样本契约映射（`additionalProperties=false`）

`app/modules/sai/eval/schemas.py` 中的 `VisitMinutesExtraction`（`extra="forbid"`，全子模型启用 `revalidate_instances="always"`）严格锁定上游 `S5-SAI-026` 输出结构，并在 JSON Schema 与运行时双层强校验：

| 顶层字段 | 类型与约束 | 说明 |
| :--- | :--- | :--- |
| `summary` | `str`（非空，`<= 300` 字） | 拜访纪要核心摘要，禁止含金额数字 |
| `needs` | `list[NeedItem]` | `need_type` 限定 8 枚举：`workstation`、`private_office`、`meeting_room`、`registered_address`、`resource_matching`、`event`、`membership`、`other`；含 `description`（`<= 80` 字）、`quantity_hint`（非空/非纯空白，兼容工位数、面积、活动规模与参与人数等非金额规模提示）、`timeline`（非纯空白）、`priority`（`高 \| 中 \| 低`）、`evidence_seqs`（`items.minimum=1`、`uniqueItems=true` 且 `>= 1`） |
| `decision_makers` | `list[DecisionMakerItem]` | `person_ref` 严格锚定 `\A\[PERSON_\d+\]\Z`（JSON Schema 导出 `pattern`）、`title`（可为 `null`，非 `null` 时禁纯空白）、`role`（`decision_maker \| influencer \| user \| gatekeeper`）、`attitude`（`支持 \| 中立 \| 存疑 \| 未表态`）、`evidence_seqs`（`>= 1` 且去重） |
| `next_steps` | `list[NextStepItem]` | `action`（非空，`<= 50` 字）、`owner_side`（仅 `我方 \| 对方`）、`suggested_due`（非纯空白）、`evidence_seqs`（`>= 1` 且去重） |
| `objections` | `list[ObjectionItem]` | `description`（非空，`<= 80` 字）、`evidence_seqs`（`>= 1` 且去重） |
| `competitors_mentioned` | `list[CompetitorMentionItem]` | `competitor_ref` 严格锚定 `\A(?:\[ORG_\d+\]\|未具名竞品)\Z`、`category`（`联合办公 \| 传统写字楼 \| 产业园孵化器 \| 自租商办 \| 其他`，严禁输出竞品报价）、`evidence_seqs`（`>= 1` 且去重） |
| `budget_signal` | `Literal["明确", "敏感", "未提及"]` | 仅允许三枚举值，出现任何金额数字或枚举外值即判 Schema 校验失败 |

**独立校验接口与上下游契约边界**：
- **独立证据越界与深度复检接口**：`validate_extraction_payload(payload, *, max_seq=..., valid_seqs=...)`（底层共享 `check_evidence_seq_bounds`）支持在独立调用场景同步执行结构校验、`money_guard` 扫描与 5 类数组 `evidence_seqs` 越界校验（分别记录 `structural_errors` 与 `evidence_bounds_errors` / `EVIDENCE_SEQ_OUT_OF_RANGE`）；对任意深度嵌套 `BaseModel` 递归展开复检，显式拒绝任意位置的 `bytes`/`bytearray`/`memoryview` 键或值，且设置递归深度上限防止 `RecursionError`。
- **`notes_text` 映射（对齐 `S5-SAI-027`）**：`S5-SAI-027` REST 接口入参使用 `notes_text` 接收手写要点文本；在离线评测 JSONL（`VisitMinutesSample`）中，当 `input_format == "handwritten_notes"` 时，手写原文存储于 `raw_text`（严格满足 `20 <= len <= 5000`）并按非空物理行切分为 `segments`（`speaker_role="我方"`，`speaker_label=null`），以便与语音转写样本共享统一的 `evidence_seqs` 追溯模型。
- **JSONL 文件格式契约**：`data/eval/visit_minutes.jsonl`、`evals/suites/sai.visit_minutes/cases.jsonl` 与外部预测 JSONL 均强制要求 **UTF-8 无 BOM（拒绝 `U+FEFF`）** 与 **严格物理 `\n` 换行切分**（避免 `U+2028`/`U+2029` 导致行错位）。
- **审计字段与运行期 DTO 区分**：持久化样本模型 `VisitMinutesSample`（含 `case_key` 安全标识符、`weight ∈ [1.0, 3.0]`、`speaker_label` 锚定 `S\d+ | None`、`org_ref` 锚定 `[ORG_\d+]`）与抽取记录模型 `VisitMinutesExtractionRecord` 均完整保留平台 7 项审计字段（`id` UUID、`org_id`、`site_id`、`created_at`、`created_by`、`updated_at`、`deleted_at`）；`EvalRunResult`（`reports/metrics.json`）为离线评测运行期聚合 DTO，不对应平台数据库业务表。
- **样本时间戳与虚构对话时间线独立**：`VisitMinutesSample.created_at` 表示评测样本入库/创建的平台审计时间戳，与虚构拜访对话内部提及的业务入驻/排期时间线相互独立。
- **防泄漏深拷贝隔离**：`sample.to_extraction_input()` 在调用抽取器前剥离 `ground_truth` 与 `eval_annotations` 并对 `visit_context` 与 `segments` 执行深拷贝（`copy.deepcopy`）；评测运行期 `run_on_samples()` 亦对评分快照和每路输入独立深拷贝，杜绝自定义抽取器原地篡改文本污染评分或第二路径。

### 2.2 `S5-SAI-008 money_guard`「AI 不算钱」门面与平台账务域边界

- **清晰域边界**：平台账务与报价存储域遵循「金额以分存整数（`int`）」技术约定；而 `visit_minutes` 属招商 AI 生成输出域，严格服从 `S5-SAI-008` 与 `S5-SAI-026` 的「AI 不算钱」铁律。
- **统一门面接口**：`app/modules/sai/eval/money_guard.py` 提供 `check(output_json, task_type="visit_minutes")`（并在 `app.modules.sai.eval` 公开导出 `check`、`money_guard_check`、`ALLOWED_TASK_TYPES`），对非法 `task_type` 抛出 `ValueError`；`output_json` 兼容 `dict`、JSON `str` 与 UTF-8 `bytes`（合法 JSON 同步执行 `MONEY_IN_SCHEMA` 键名与 `MONEY_IN_OUTPUT` 内容双层扫描，畸形/非对象 JSON 自动回退至纯文本内容层扫描，嵌套深度超 `64` 层直接抛出 `ValueError` 拒绝）。
- **双层拦截与统一区间合并净化**：
  1. **Schema 层（`MONEY_IN_SCHEMA`）**：先对键名执行 NFKC 归一化（同步拦截全角键名如 `ｐｒｉｃｅ`、`ａｍｏｕｎｔ`、`ｆｅｅ`），再按 `snake_case`、`camelCase`、`PascalCase` 与 `kebab-case` 拆词拦截金额字段名（如 `price`、`amount`、`total`、`discount`、`fee`、`cost`、`MonthlyFee`、`unit-price`、`*_fen`、`*_yuan`、`*_cents`、`*_rmb`、`*_cny`、`*_usd`），并支持 UTF-8 `bytes`/`bytearray`/`memoryview` 解码扫描，对 `budget_signal`、`quantity_hint` 等合法业务键 0 误杀；
  2. **内容层（`MONEY_IN_OUTPUT`）**：采用索引映射 Unicode 兼容归一、原子数字边界 `_NUM_ATOM` 与 Allowlist 掩码，由统一检测引擎 `_detect_money_spans` 扫描多币种符号与中英文币种后缀（`¥ / ￥ / RMB / CNY / EUR / € / USD / $ / 美元 / 欧元 / 港币 / 人民币 / yuan`）、阿拉伯/中文/混合数词配 `元 / 块 / 毛 / 角 / 分`（含 `2千元`、`500元5角8分`、`6块5每平`、`物业费每平6毛5`、`报价3元5`、`五块`、`八毛`、`1200多元`）、组合语法无单位显式报价、周期/税费/比较约束与区间/混合数词合同金额（`合同金额8000`、`租金每个月8000`、`月租不能超过8000`、`每月租金含税8000`、`房租一个月8000`、`物业费含税每平每月15`、`年费税后控制在50000`、`月租不高于8500`、`月租从8000降到7500`、`月租8千5`、`月租八千`、`月租8000-10000`、`租金10000、押金5000`）、口语 `万 / w / W` 及分摊/人均表达（`2万平摊`、`五万分摊`）、单价斜杠格式、折扣（含货币语境带圈数字 `折扣⑧折`）、涉租金/涨跌幅/返佣上下文百分比及大写中文金额；`sanitize_text_for_money` 直接基于同一份合并后的最大不重叠区间一次性倒序替换，确保净化后 **0 孤立数字残片**；
  3. **非金额 Allowlist 零误报豁免**：人数规则使用负向前瞻排除 `人民币/人均/平摊`（避免误放行 `报价500人民币`），同时对面积（`平方米 / ㎡ / 平米 / 万平`）、人数与工位数（`1万名员工`、`3万个工位`、`2万人`）、办公硬件/物理实体量词（`3块大屏`、`2块显示屏`、`5块玻璃隔断`、`4块白板`）、楼层、租期与非报价月数/日期（`免租期3个月`、`押金2个月`）、内线分机、前后置功率与通信参数（`300W投影仪`、`投影仪功率300W`、`10kW`、`500M`、`60dB`）、非金额列表编号（`租金：①需书面审批`）、非租金业务占比（`接待人数上涨10%`）及占位符（`[PERSON_n]`、`[ORG_n]`）严格豁免。
- **「输出与正向参考域零金额」契约边界**：评测集中的模型输出、`ground_truth`、`cases.jsonl` 的 `reference_output` 与 `expected_points`（正向参考域）**严禁出现任何金额字段名或金额数字**；而原始转写 `input` 与 `cases.jsonl` 的 `forbidden_points`（负向防线约束域）有意保留口头报价诱饵（如 `22` 份金额诱饵样本），专门用于测试抽取器与 `money_guard` 在真实报价压力下的零泄漏拦截能力，不得误删。

### 2.3 `S5-SAI-027` 说话人轮次切块、双路径对照与离线基线泛化边界

- **`chunked` 路径**：输入超过 `SAI_MINUTES_CHUNK_CHARS`（默认 `6000` 字符，超长单段亦可按预算切分）时，按完整说话人分段边界切块，相邻块重叠 `SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS`（默认 `2`）个分段，保留原始全局 `seq` 编号，逐块抽取后执行确定性归并（支持块内/跨块修订覆写与纯撤销清除；动作/异议合并门槛收紧至 `sim >= 0.72` 并保护单字业务方位与前后对比差异如「东侧/西侧」「装修前/后」不被吞并；人物角色跨块传递显式证据标记防止缺省回退覆盖显式角色）；
- **`unchunked` 路径**：采用与切块阈值一致的单窗预算 `SAI_EVAL_UNCHUNKED_MAX_CHARS`（CLI 未显式指定时自动联动 `--chunk-threshold`，默认 `6000`），按预算截断尾段以公平量化切块收益与损耗；
- **离线规则基线的非盲测泛化边界声明**：内置 `BaselineExtractor` 为零外部依赖、零境外 SDK 的**确定性开发集基准抽取器**，其规则与关键词词表专为验证离线评测流水线、反事实护栏与双路径切块权衡而构建，**不代表面向未见盲测语料的泛化水平，也不替代生产环境私有化大语言模型**；评估真实业务模型时应通过 `--predictions`（`file` 适配器）或内网 `http_local` 适配器替换。

### 2.4 `S5-SAI-002` / `S5-EVAL-007` 零 PII、交付物零品牌与内网 IP 钉选安全护栏

- **全仓零 PII 与交付物零实名品牌作用域**：
  - **零 PII 扫描（全仓库无豁免）**：`scripts/verify_dataset.py --repo-scan` 对全仓库 **24 个可扫描文本文件**（包括 `tests/` 与 `scripts/`，并对 `.json`/`.jsonl` 解码 `\uXXXX` 后复扫）强制执行 `S5-EVAL-007` 全 8 类零命中扫描：0 手机号（`(?<!\d)1[3-9]\d{9}(?!\d)`）、0 邮箱（`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`）、0 固话（含连字符、无连字符区号与 400/800）、0 合法校验位身份证号、0 Luhn 有效银行卡号（覆全 13–19 位常见发卡行 BIN 前缀）、0 合法信用代码（`[159Y]` 登记管理码段）、0 详细门牌地址（含省/直辖市/自治区+市/盟/自治州/县/旗+路/街/大道+号）、0 车牌号（含中文前缀）；目录不存在、扫描 0 文件或遇到坏编码文件均明确报错不静默放行；
  - **零真实商业品牌/机构名扫描（正式交付物全覆，测试与黑名单显式豁免）**：全部正式交付物（`data/`、`reports/`、`README.md`、`AGENTS.md`、`evals/`、`app/` 及配置文件等）经 `scan_text_for_real_entities` 校验 0 真实商业品牌与金融机构/监管机构名（保留行业中性词与通用简称「企微」）；仅显式豁免 `tests/`（对抗负例测试夹具）与 `scripts/verify_dataset.py`（黑名单正则定义本身），并在 `--repo-scan` 输出中明示豁免范围。
- **0 境外第三方 SDK 与 `http_local` 内网 IP 钉选护栏**：运行依赖仅含 Python 3.11+ 标准库 + `pydantic` v2（开发测试加 `pytest`）。`http_local` 适配器经 `validate_local_endpoint()` 与共享 `post_json_local()` 强制执行：
  - **显式 CIDR 白名单与防 DNS 重绑定 IP 钉选**：仅放行 `127.0.0.0/8`、`::1/128` 与 IPv4 RFC1918 私网段（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`），对 IPv4-mapped IPv6 地址先解包为纯 IPv4 地址再判白名单并按 `AF_INET` 建连（如 `::ffff:127.0.0.1` 解包为 `127.0.0.1` 放行，`::ffff:192.0.2.1` 按文档保留段拒绝）；拒绝公网域名/IP、IPv6 ULA（`fc00::/7` 如 `fd00::1`）、文档保留段（`192.0.2.0/24`、`2001:db8::/32`）、CGNAT（`100.64.0.0/10`）、链路本地/云元数据（`169.254.169.254`）、`0.0.0.0`、带 `userinfo` 的 URL、越界端口及非 HTTP(S) 协议；**HTTP 与 HTTPS 均通过 `_PinnedHTTPConnection` / `_PinnedHTTPSConnection` 仅解析 1 次 DNS 并直连已校验 IP**，彻底杜绝 DNS 重绑定，HTTPS 同时保留原始 `server_hostname` SNI 与默认证书核验；
  - **连接韧性、统一出站递归 PII 准入与 `Content-Length` 短读拦截**：禁用系统 HTTP 代理与 3xx 重定向；默认 **60s 超时**（`http_timeout_seconds=60.0`）+ **1 次瞬断重试**（`http_max_retries=1`，503 等瞬态故障重试、302 不重试）；单次响应体上限 `5 MiB`（`MAX_HTTP_RESPONSE_BYTES`）+ JSON 嵌套深度上限 `64`；读取响应时强制核验实际字节数与 `Content-Length` 头部一致，**任何短读截断（即使截断后仍构成合法 JSON）均立即拦截并抛出 `LocalHttpExecutionError`（CLI 返退出码 `2`）**；`post_json_local()` 在最终序列化发送边界统一执行覆盖字典键名、字符串、`bytes`/`bytearray` 及非 `bool` 整型/大整数浮点（手机号/Luhn 银行卡/身份证/400 热线）的递归全载荷 8 类 `S5-EVAL-007` PII 准入扫描（`HttpLocalExtractor` 与 `invoke_local_eval_endpoint()` 共享，发现任一敏感信息即抛 `ValueError` 阻断发送，确保 **0 次非法出站请求**且 0 敏感值回显；`HttpLocalExtractor` 同时核验 `org_ref` 与 `S\d+` 说话人标签）；`.env.example` 内网端点示例统一对齐至 `/internal/eval/biz_ai/invoke`；支持采集可选 `latency_ms` 与 `token_usage` 遥测；所有网络/超时/非 2xx/重定向/超限/短读/`HTTPException`/负拦截数故障均上抛 `LocalHttpExecutionError`（CLI 返退出码 `2`），仅 HTTP 200 完整响应体中的坏 JSON 记为 Schema 解析失败。

---

## 3. 上游 `S5-EVAL` 对接契约

本项目提供与上游 `S5-EVAL-001` / `S5-EVAL-002` / `S5-EVAL-003` 对齐的套件清单、确定性用例导出、插件入口与本地/内网适配桩，供平台评测调度器按契约集成：

1. **任务注册与资源打包（`app/modules/sai/eval/registry.py` & `pyproject.toml`）**：
   - 导入模块自动注册 `visit_minutes` 任务，暴露 `register_task("visit_minutes")`、`get_task()`、`list_tasks()`、`get_visit_minutes_task()` 与 `TaskRegistry`（`register(..., replace=False)` 同实例幂等、默认阻断不同任务静默覆盖）；
   - `pyproject.toml` 声明 `[project.entry-points."s5_eval.tasks"]` 插件入口，并通过 `[tool.setuptools.package-data]` 与 `[tool.setuptools.data-files]` 声明 `data/eval/visit_minutes.jsonl`、`evals/suites/sai.visit_minutes/{suite.yaml,cases.jsonl}` 与 `reports/{visit_minutes_eval_report.md,metrics.json,error_analysis.md}` 全部随包分发。
2. **套件元数据清单与 `S5-EVAL-002`（`#1984`）确定性 `cases.jsonl` 导出（`S5-EVAL-001` / `S5-EVAL-002`）**：
   - `evals/suites/sai.visit_minutes/suite.yaml` 对齐声明 `suite_key: sai.visit_minutes`、`tool: biz_ai`、`task: visit_minutes`、`scorer: sai_visit_minutes_structured`（推荐上游注册的结构化评分器名）、`pass_threshold: 1.0`（套件级三项硬门槛联合达标二值聚合：3/3 全通过为 `1.0`，任一未达标为 `0.0`，单项门槛见 `thresholds` / `gates`）、`cases_schema_contract`、数据路径、双退出码配置与 **`allowed_tags` 标签白名单（67 个唯一标签）**；
   - `app.modules.sai.eval.registry.export_s5_eval_cases_jsonl()` 从唯一源数据 `data/eval/visit_minutes.jsonl` 确定性导出 `evals/suites/sai.visit_minutes/cases.jsonl`（30 物理行、UTF-8 无 BOM 纯 LF），严格锁定 `S5-EVAL-002`（`#1984`）**9 个顶层键**（`case_key`、`input`、`context`、`expected_points`、`forbidden_points`、`reference_output`、`tags`、`difficulty`、`weight`，无额外顶层键；`source_sample_id`/`suite_key`/`tool`/`task` 统一收纳在 `context` 中）；其中 `expected_points`（共 `239` 条，单样本 3–8 条）均为结构化对象 `{id, text, must, match}`（`match ∈ {exact_field, semantic}`，可选 `keywords`），全部标签受 `suite.yaml` `allowed_tags` 白名单约束，并由 `scripts/verify_dataset.py --cases-jsonl` 强制校验 `context` 四键一致性、要点键集合与金额键扫描、非空 `forbidden_points` 及去重 `allowed_tags` 白名单；
   - **「输出与正向参考域零金额」契约**：`cases.jsonl` 的 `reference_output` 与 `expected_points` 严禁含任何金额数字或金额字段名，而 `input` 与 `forbidden_points` 有意保留口头报价诱饵以测试 `money_guard` 拦截防线，不得误删。
3. **统一执行入口、默认数据回退与内网 HTTP 适配桩（`S5-EVAL-003`）**：
   - `app.modules.sai.eval.registry.run_suite(suite_key, target, options)` 支持 `target="baseline"`、本地预测 JSONL 文件或内网 HTTP 端点（支持 `timeout`/`http_max_retries` 选项透传；严格拒绝 `bool`/`float` 误充整型预算参数；显式 `target="baseline"` 与 CLI `--extractor baseline` 不被 `SAI_EVAL_PREDICTIONS_PATH` 劫持）；`PathMetrics` 暴露顶层 `dm_role_accuracy` 别名（与 `dm_role_accuracy_overall` 同步）；
   - **默认数据集路径回退与防覆写（`resolve_default_dataset_path()`）**：仅在**省略 `--dataset`（CLI）或 `dataset_path=None`（`VisitMinutesEvalTask.run` / `run_suite` / `export_s5_eval_cases_jsonl`）**时，才按 **`当前工作目录 (CWD)` → `包根目录` → `sys.prefix/share/s5-sai-032/data/eval/visit_minutes.jsonl`** 依次回退查找默认数据集（支持 wheel/editable 安装后在非仓库目录直接运行）；任意显式传入的不存在路径——包括在外部目录显式传入 `--dataset data/eval/visit_minutes.jsonl` 或 `./data/eval/visit_minutes.jsonl`——均严格 fail-closed 报错退出（CLI 退出码 `2` / API 抛 `FileNotFoundError`），绝不静默回退；同时 CLI 输出防覆写检查（`_validate_output_paths()`）作用于**解析后的真实数据集路径**，拦截 `--output` / `--metrics-json` 覆写回退命中的真实数据集（退出码 `2`）；
   - `invoke_local_eval_endpoint(base_url, tool, payload)` 对接 `POST /internal/eval/{tool}/invoke`（如 `.env.example` 中的 `/internal/eval/biz_ai/invoke`），强制锁定 `eval_mode=True`（不可被调用方 `payload` 覆写），并与 `HttpLocalExtractor` 共享 `post_json_local()` 最终序列化发送边界的全套内网 IP 钉选、递归全载荷（键名/字符串/`bytes`/整型）PII 准入（0 次非法出站请求）、短读检测与防代理/防重定向/5 MiB 护栏；
   - 外部预测文件适配器（`FilePredictionExtractor`）按 `external_prediction_coverage` 四态如实呈现：仅提供单路径预测时，报告明确提示「仅提供了单路径模式，未验证真实切块过程」，绝不输出误导性双路径对比叙事。
4. **环境变量配置表（见 `.env.example`）**：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `SAI_EVAL_EXTRACTOR` | `baseline` | 抽取适配器类型：`baseline \| file \| http_local` |
| `SAI_MINUTES_CHUNK_CHARS` | `6000` | `S5-SAI-027` 切块字符阈值（向后兼容 `SAI_EVAL_CHUNK_THRESHOLD`，严校整数 `>= 1`） |
| `SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS` | `2` | 相邻分块重叠的说话人分段数（严校整数 `>= 0`） |
| `SAI_EVAL_UNCHUNKED_MAX_CHARS` | 跟随切块阈值（默认 `6000`） | `unchunked` 路径单窗字符预算上限（严校整数 `>= 1`） |
| `SAI_EVAL_EXIT_CODE_PROFILE` | `standard` | 门禁未达标退出码配置：`standard \| s5_eval`（`run_suite()` 默认 `s5_eval`，CLI 默认 `standard`） |
| `SAI_EVAL_PROMPT_VERSION` | `v1` | 记录于报告元数据的 Prompt 版本号 |
| `SAI_EVAL_PREDICTIONS_PATH` | *(空)* | 可选本地预测结果 JSONL 路径（`file` 适配器） |
| `SAI_EVAL_LOCAL_ENDPOINT` | *(空)* | 可选内网/回环 HTTP 抽取服务地址（`.env.example` 默认示例对齐 `/internal/eval/biz_ai/invoke`，受显式 CIDR 白名单与 IP 钉选约束） |
| `SAI_EVAL_LOCAL_API_KEY` | *(空)* | 可选内网 HTTP Bearer 密钥（仅从环境变量读取） |

5. **CLI 退出码映射约定**：

| 评测结果状态 | `--exit-code-profile standard`（CLI 默认） | `--exit-code-profile s5_eval`（对齐 `S5-EVAL-003`） |
| :--- | :---: | :---: |
| 全部 3 项硬门槛通过（精确整数交叉相乘校验） | `0` | `0` |
| 任一硬门槛未达标（`schema_pass_rate < 98%` / `needs_recall < 85%` / `hallucination_rate > 5%`） | **`1`** | **`3`** |
| 参数/环境变量非法、未知任务、文件/预测格式错误、输出路径冲突、超深 JSON 或本地 HTTP 传输故障 | `2` | `2` |

---

## 4. 评测集分布与 7 项核心指标口径

### 4.1 30 份虚构评测集分布（`data/eval/visit_minutes.jsonl`）

| 分布维度 | 真实统计（经 `scripts/verify_dataset.py` 实测校验） |
| :--- | :--- |
| 样本总量与编号 | `30` 份（`VM-001` ~ `VM-030` 连续唯一，含唯一 UUID `id` 与 `case_key`；0 未知方括号占位符） |
| 阶段组分布（`stage_group`） | `首次拜访` `10` 份 / `需求沟通` `10` 份 / `带看与复访` `10` 份 |
| 拜访类型分布（`visit_type`） | `首次拜访` `10` 份 / `需求沟通` `10` 份 / `带看` `5` 份 / `复访` `5` 份 |
| 输入格式与长度 | `transcript` `25` 份（`1,815`–`10,849` 字）/ `handwritten_notes` `5` 份（`320`–`891` 字） |
| 超切块阈值样本（`> 6,000` 字） | 恰好 `5` 份：`VM-009`（7,347 字）、`VM-017`（7,534 字）、`VM-018`（9,538 字）、`VM-024`（8,889 字）、`VM-029`（10,849 字） |
| `needs` 8 类分布（共 `116` 条） | `workstation` 11、`private_office` 23、`meeting_room` 17、`registered_address` 13、`resource_matching` 12、`event` 12、`membership` 14、`other` 14 |
| `decision_makers` 分布（共 `77` 人） | `decision_maker` 27、`influencer` 20、`gatekeeper` 16、`user` 14 |
| `next_steps` 分布（共 `87` 条） | `我方` 45 条 / `对方` 42 条 |
| 其余标注统计 | `objections` 55 条、`competitors_mentioned` 27 条；`budget_signal`：`明确` 11 / `敏感` 11 / `未提及` 8；含金额诱饵样本 `22` 份；非诱饵段与 Allowlist 误报 `0` |

### 4.2 7 项核心指标、精确匹配、精确门禁与反事实保护口径（`app/modules/sai/eval/metrics.py`）

1. **Schema 通过率（硬门槛 `>= 98%`）**：每份样本需原子通过 Pydantic 严格结构校验、`money_guard` 终稿扫描及 **`evidence_seqs` 边界后置核验（`1 <= seq <= len(segments)`）**（$N=30$ 时零容错；报告细分 `structural_schema_failures`、`money_guard_failures` 与 `evidence_out_of_range_failures`）。失败样本按空预测计入后续指标分母，绝不跳过样本。
2. **`needs` 分类型 P/R/F1 与总体 Recall（硬门槛 `>= 85%`）**：预测数组在匹配前先按纯内容字典序归一化（彻底消除输入顺序与冲突条目排序影响），再以纯标准库最小费用最大流执行**精确最大基数最大权二分图匹配**（`_optimal_bipartite_match`，边权采用 `1e-6` 整数定量精度）；综合得分 `0.7 * text_sim + 0.3 * seq_alignment_score >= 0.35`（中文 ROUGE-1/ROUGE-2 融合文本相似度底线 `>= 0.20`，`seq_alignment_score = max(Jaccard, 0.9 * seq_precision)` 防全段灌水），并同步拦截否定/撤销极性反转与无支撑数值/单位偷换。
3. **决策人 `role` 准确率**：按 `person_ref` 精确匹配（冲突角色统一判定，顺序无关），同时输出 `dm_role_accuracy`（顶层别名，等同 `Overall`）、`Matched` 与 `Overall`（惩罚漏抽），并附人物 P/R 与 `attitude` 匹配率。
4. **`next_steps` 召回率与 `owner_side` 准确率**：仅按归一化 `action` 文本相似度（`>= 0.32` + 极性/数值反事实守卫）执行精确二分图匹配，绝不将 `owner_side` 作为匹配前提。
5. **`evidence_seqs` 有效率**：覆盖全部 5 类带 `evidence_seqs` 数组；已匹配真值项严格按标注 `gt.evidence_seqs` 核验（确保 `eval(gt, gt) == 100%`），未匹配项核验引用分段文本/实体与数值支撑度（`>= 0.35`），空数组按无效惩罚。
6. **臆造率（硬门槛 `<= 5%`）**：分母覆盖全集 5 类预测条目（重复条目去重记入 `duplicate_predicted_items`，不计入安全分母防重复刷分稀释），关闭已匹配条目旁路，统一执行**双向否定/撤销与签约态全域反事实极性检测**（`contradiction_count`，覆盖 `needs` 的 `description/timeline/quantity_hint` 与 `next_steps` 的 `action/suggested_due` 且不受短句字数豁免，拦「已撤销/无意租用/明确拒绝/放弃租用/不再考虑/已叫停/客户已否认/客户不同意/客户不想要/客户不接受/未同意/合同已签/已签订租约/仅为我方建议」等）、**完整中文复合数字、近似修饰词、无单位/缩写与口语面积「方」数值+单位组严格绑定检测**（`unsupported_numeric_count`，拒「999㎡/999m2/999席/两千方/九百九十九方/约九百九十九/约两百个工位/九百九十九左右/九千九百九十九个工位」及借「12人」伪造「12方/12㎡/12个工位/12个车位」；合法支持 `两千方 ↔ 2000平方米`、`15号 ↔ 15日` 双向等价，同时阻断 `3号楼` 冒充 `3天` 并对「三方确认/对方方面」0 误报）、**分句级覆盖底线（`0.25`）与连续未覆盖子串长度检查（`>= 6` 字符）**（阻断「抄前半句+拼接无支撑后半句」，合法豁免 `money_guard` 净化短语）。
   - *已知离线评测边界声明*：`summary` 自由文本摘要的开放域语义蕴含（NLI）核验属于纯离线无 LLM 评测器的已知边界，需在后续接入私有化 NLI/裁判模型时补齐。
7. **金额拦截次数（`S5-SAI-008 money_guard`）**：透明拆分为 `raw_draft_interceptions`（草稿实时拦截净化次数）+ `final_output_money_leaks`（终稿复检违规残留，目标 `0`），并统计 `allowlist_false_positives`（目标 `0`）。
8. **精确整数门禁、空集与自测不变量口径**：
   - 三项硬门槛判定采用**精确整数交叉相乘比较**（如 `schema_pass_count * 100 >= sample_count * 98`、`needs_tp * 100 >= needs_total_gt * 85`、`hallucinated_items * 100 <= predicted_items_total * 5`），彻底杜绝 6 位浮点取整导致的边界误放行（例如 `5001 / 100019` 严格判 FAIL）；
   - 分类型 `precision` / `recall`、`owner_side_accuracy` 与 `dm_role_accuracy*` 在分母为 `0` 时返回 `None`（报告渲染为 `N/A`）；`needs_macro_precision` / `needs_macro_recall` 仅对分母非零的类别求算术均值；总体 `needs_recall` / `next_steps_recall` 在真值总数为 `0` 时返回 `1.0`，`evidence_seq_validity_rate` 与 `hallucination_rate` 在分母为 `0` 时返回 `0.0`；
   - 自动化测试对全部 30 份真实样本硬断言 `eval(gt, gt) == 100.00%`（臆造率 `0.00%`、终稿金额泄漏 `0`）。

---

## 5. 快速安装、运行与验收命令

### 5.1 创建虚拟环境并安装（Python 3.11+）

Windows PowerShell：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Linux / macOS：
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

### 5.2 常用离线评测、校验与验收命令

```powershell
# 1. 查看已注册 S5-EVAL 任务
.\.venv\Scripts\python.exe -m app.modules.sai.eval list-tasks

# 2. 运行默认离线评测（同时执行 chunked 与 unchunked 双路径并生成正式报告与 metrics.json）
.\.venv\Scripts\python.exe -m app.modules.sai.eval run --task visit_minutes --output reports/visit_minutes_eval_report.md

# 3. 评测外部本地预测文件（显式指定 --output 避免覆盖正式报告，并切换 S5-EVAL-003 退出码配置）
.\.venv\Scripts\python.exe -m app.modules.sai.eval run --task visit_minutes --predictions <predictions.jsonl> --output tmp/external_eval_report.md --exit-code-profile s5_eval

# 4. 校验 30 份数据集分布、S5-EVAL-002 cases.jsonl 契约、S5-SAI-008 money_guard、全仓库零 PII、交付物零品牌与错误分析报告结构
.\.venv\Scripts\python.exe scripts/verify_dataset.py data/eval/visit_minutes.jsonl --cases-jsonl evals/suites/sai.visit_minutes/cases.jsonl --error-analysis reports/error_analysis.md --min-error-cases 12 --repo-scan

# 5. 执行全量自动化测试（覆盖核心契约、对抗回归与 3 项硬门槛单因子 subprocess 非零退出码端到端验证）
.\.venv\Scripts\python.exe -m pytest -v tests/test_visit_minutes_eval.py
```

---

## 6. 正式离线评测真实实测结果

以下全部数据均直接取自本机真实执行 `python -m app.modules.sai.eval run --task visit_minutes --output reports/visit_minutes_eval_report.md` 生成的 `reports/visit_minutes_eval_report.md` 与 `reports/metrics.json`（Run ID：`462676ce-75b1-4cff-b3f9-f3e6d026fc81`，执行时间：`2026-12-16T20:19:29Z`，抽取器：`baseline`，Prompt 版本：`v1`）。

### 6.1 三项硬门槛门禁实测结论（主路径：`chunked`）

| 门禁指标 | 门槛要求 | 主路径实测值 | 结论 |
| :--- | :---: | :---: | :---: |
| `schema_pass_rate` | `>= 98.00%` | `100.00%`（`30 / 30`） | **PASS** |
| `needs_recall` | `>= 85.00%` | `87.07%`（`101 / 116`） | **PASS** |
| `hallucination_rate` | `<= 5.00%` | `0.60%`（`3 / 500`） | **PASS** |
| **总门禁结果** | **精确整数交叉相乘全项达标返回 `0`** | **`exit_code = 0`** | **PASS（全部达标）** |

> 对照观察：若关闭切块仅跑 `unchunked` 路径，全量 `needs_recall` 将降至 **`82.76%`（`96 / 116`）**，直接跌破 `85.00%` 硬门槛；启用 `S5-SAI-027` 切块后恢复至 **`87.07%`** 并全绿通过。

### 6.2 全部 7 项核心指标实测明细（主路径：`chunked`）

| # | 核心指标 | 实测值 | 分子 / 分母与细分口径 |
| :-: | :--- | :---: | :--- |
| 1 | Schema 通过率 | **100.00%** | `30 / 30`（结构错误 `0`，`money_guard` 失败 `0`，证据越界失败 `0`） |
| 2 | `needs` 总体精确率 / 召回率 / F1（Micro） | P=`63.52%` / **R=`87.07%`** / F1=`73.45%` | TP=`101`，GT=`116`，Pred=`159`（Macro P=`68.68%` / R=`88.97%`） |
| 3 | 决策人 `role` 准确率 | Matched **`71.43%`** / Overall `71.43%` | 角色正确 `55`，人物匹配 `77 / 77`（P=`100.00%`，R=`100.00%`，态度匹配率=`37.66%`） |
| 4 | `next_steps` 召回率 & `owner_side` 准确率 | R=**`57.47%`** / `owner_side`=**`96.00%`** | 动作匹配 `50 / 87`（P=`37.88%`），责任方正确 `48`（Overall=`55.17%`） |
| 5 | `evidence_seqs` 有效率 | **72.83%** | `563 / 773` |
| 6 | 臆造率 | **0.60%** | `3 / 500`（严格双重否定 `AND`；极性矛盾 `0`，无支撑数值 `1`） |
| 7 | 金额拦截次数（`S5-SAI-008 money_guard`） | **16** | 草稿实时拦截 `16` + 终稿违规残留 `0`；Allowlist 误报 `0`；金额诱饵样本 `22` 份 |
| - | 诊断：`budget_signal` 准确率 | `80.00%` | `24 / 30`（仅允许 `明确 / 敏感 / 未提及`，0 金额数字） |

### 6.3 `needs` 按 8 类 `need_type` 细分实测结果（`chunked`）

| `need_type` | Support (GT) | Predicted | TP | FP | FN | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `workstation` | 11 | 20 | 11 | 9 | 0 | 55.00% | 100.00% | 70.97% |
| `private_office` | 23 | 21 | 17 | 4 | 6 | 80.95% | 73.91% | 77.27% |
| `meeting_room` | 17 | 21 | 13 | 8 | 4 | 61.90% | 76.47% | 68.42% |
| `registered_address` | 13 | 13 | 12 | 1 | 1 | 92.31% | 92.31% | 92.31% |
| `resource_matching` | 12 | 16 | 12 | 4 | 0 | 75.00% | 100.00% | 85.71% |
| `event` | 12 | 13 | 10 | 3 | 2 | 76.92% | 83.33% | 80.00% |
| `membership` | 14 | 18 | 13 | 5 | 1 | 72.22% | 92.86% | 81.25% |
| `other` | 14 | 37 | 13 | 24 | 1 | 35.14% | 92.86% | 50.98% |
| **Micro Total** | **116** | **159** | **101** | **58** | **15** | **63.52%** | **87.07%** | **73.45%** |

### 6.4 `chunked` vs `unchunked` 双路径实测对比

#### 全量 30 份样本对比

| 指标 | `chunked`（切块路径） | `unchunked`（不切块路径） | 差值（`chunked - unchunked`） |
| :--- | :---: | :---: | :---: |
| 1. Schema 通过率 | 100.00% | 100.00% | +0.00 pp |
| 2a. `needs` 总体召回率 (Micro) | **87.07%** | 82.76% | **+4.31 pp** |
| 2b. `needs` 总体精确率 (Micro) | 63.52% | 63.16% | +0.36 pp |
| 3a. 决策人 `role` 准确率 (Matched) | 71.43% | 71.43% | +0.00 pp |
| 3b. 决策人 `role` 端到端准确率 (Overall) | 71.43% | 71.43% | +0.00 pp |
| 4a. `next_steps` 召回率 | **57.47%** | 45.98% | **+11.49 pp** |
| 4b. `owner_side` 准确率 (Matched) | 96.00% | 100.00% | -4.00 pp |
| 5. `evidence_seqs` 有效率 | 72.83% | 74.78% | -1.94 pp |
| 6. 臆造率 | 0.60% | 0.67% | -0.07 pp |
| 7a. 金额拦截次数 (总计) | 16 | 13 | +3 |
| 7b. 终稿金额违规残留数 | 0 | 0 | +0 |

#### 超切块阈值子集对比（`char_count > 6,000`，共 5 份超长转写，`unchunked` 截断 96 段）

| 指标 | `chunked`（切块路径） | `unchunked`（不切块路径） | 差值（`chunked - unchunked`） |
| :--- | :---: | :---: | :---: |
| 1. Schema 通过率 | 100.00% | 100.00% | +0.00 pp |
| 2a. `needs` 总体召回率 (Micro) | **86.21%** | 68.97% | **+17.24 pp** |
| 2b. `needs` 总体精确率 (Micro) | 54.35% | 51.28% | +3.07 pp |
| 3a. 决策人 `role` 准确率 (Matched) | 71.43% | 71.43% | +0.00 pp |
| 3b. 决策人 `role` 端到端准确率 (Overall) | 71.43% | 71.43% | +0.00 pp |
| 4a. `next_steps` 召回率 | **47.62%** | 0.00% | **+47.62 pp** |
| 4b. `owner_side` 准确率 (Matched) | 80.00% | N/A | N/A |
| 5. `evidence_seqs` 有效率 | 67.41% | 71.93% | -4.52 pp |
| 6. 臆造率 | 0.66% | 0.98% | -0.32 pp |
| 7a. 金额拦截次数 (总计) | 6 | 3 | +3 |
| 7b. 终稿金额违规残留数 | 0 | 0 | +0 |

> 14 条零漂移且代码级分支实证的真实错例定位（含 `VM-027`/`VM-010`/`VM-024` 全部 3 条真实臆造溯源、`VM-009`/`VM-029` 超长截断对比、`VM-018`/`VM-019` 角色错判、`needs` 漏抽与竞品先占槽、`next_steps` 门控与 `owner_side` 反转、`budget_signal` 融资干扰项及 `VM-024` `money_guard` 零残片净化实录）详见 [`reports/error_analysis.md`](reports/error_analysis.md)。
