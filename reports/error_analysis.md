# S5-SAI-032 拜访纪要抽取质量离线评测错误分析报告

## 1. 评测运行基线与整体诊断洞察

本报告全部样本原文、预测输出与标准答案 JSON 均由脚本直接从正式评测集（`data/eval/visit_minutes.jsonl`）及最新正式 CLI 实跑产物（`reports/visit_minutes_eval_report.md`、`reports/metrics.json`）逐字序列化，实现 14/14 零手工漂移；每一条代码根因、显著性分值、候选边相似度、命中关键词与 `app/modules/sai/eval/extractor.py` 分支行号均通过运行时代码探针实证核验，100% 对齐当前源码的真实执行路径。

- **对应正式运行 ID**：`462676ce-75b1-4cff-b3f9-f3e6d026fc81`（UTC `2026-12-16T20:19:29Z`，`task=visit_minutes`，`suite_key=sai.visit_minutes`，`prompt_version=v1`）
- **评测集与双路径配置**：共 `30` 份样本（`transcript` 25 份、`handwritten_notes` 5 份；其中 `5` 份超长转写 `char_count > 6,000`：`VM-009`、`VM-017`、`VM-018`、`VM-024`、`VM-029`；总标准需求 `116` 条、决策人 `77` 人、跟进动作 `87` 条；0 未知方括号占位符、0 真实商业品牌、0 PII）。切块参数对齐 `S5-SAI-027`：`SAI_MINUTES_CHUNK_CHARS=6000`、`SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS=2`、`SAI_EVAL_UNCHUNKED_MAX_CHARS=6000`。
- **正式门禁实测结论（精确整数交叉相乘校验）**：主路径（`chunked`）三项硬门槛全部通过（`exit_code = 0`）：
  - `schema_pass_rate = 100.00%`（`30/30`，`>= 98.00%` **PASS**，结构错误 `0`、`money_guard` 失败 `0`、证据越界失败 `0`）
  - `needs_recall = 87.07%`（`101/116`，`>= 85.00%` **PASS**；对照 `unchunked` 仅 `82.76%`，已跌破 `85%` 硬门槛！）
  - `hallucination_rate = 0.60%`（`3/500`，`<= 5.00%` **PASS**；极性矛盾 `0`，无支撑数值 `1`）
  - 辅助指标：`evidence_seqs` 有效率 `chunked 72.83%`（`563/773`）vs `unchunked 74.78%`（`504/674`）；`dm_role_accuracy = 71.43%`（`55/77`）；`next_steps_recall = 57.47%`（`50/87`）；`owner_side_accuracy = 96.00%`（`48/50`）。

### 核心诊断洞察

1. **反事实护栏持续检出 `3` 条真实臆造（`3 / 500 = 0.60%`），同源指向「归并覆写/短句拼接 + top-2 证据剪枝失锁」**：关闭已匹配条目的臆造校验旁路并强化否定极性、数值-单位严格绑定与分句/连续未覆盖子串检测后，全集稳定检出 3 条真实基线臆造——`VM-027`（`seq=13` 因「修订为」误触 `is_revision_sent` 覆写 `private_office` 描述后被 `L1996` 剪枝丢弃 `seq=13`，引证 `[3, 16]` 触发 `unsupported_numeric_assertion(9)`）、`VM-010`（`seq=9` 经 `L1769` 拼接到 `seq=4` 描述后 `seq=9` 被剪枝，触发 `unsupported_fabricated_clause(clause_coverage=0.10)`）以及 `VM-024`（`seq=19` 经 `L1769` 拼接到 `seq=12` 描述后 `seq=19` 被剪枝，触发 `unsupported_fabricated_span(uncovered_run=7)`）。3 条臆造清晰揭示：任何修改 `description` 的来源段都必须被证据剪枝阶段强制锁留。
2. **切块对超长转写召回的决定性价值稳固成立**：全量 30 份上，`unchunked` 因截断 5 份超长转写共计 `96` 个尾段，`needs_recall` 降至 `82.76%`（跌破 `85%` 门槛）；`chunked` 恢复至 `87.07%`（`+4.31 pp`）。在 5 份超长子集上，`chunked` 取得 `needs_recall` **`+17.24 pp`**（`86.21%` vs `68.97%`）与 `next_steps_recall` **`+47.62 pp`**（`47.62%` vs `0.00%`）的净增益，同时决策人 `role` 准确率持平（均为 `71.43%`，`+0.00 pp`）。
3. **`needs` 漏抽（`15` 条）与误抽（`58` 条）均已精确锚定真实代码分支**：漏抽集中在 `private_office`（`6` 条）与 `meeting_room`（`4` 条），真实诱因包括带看导览段跳过叠加 `_CLOSING_WRAPUP_CUES` 单一命中词「总体看下来」（`VM-021 seq=17`）与竞品段高分先占槽致后续真实需求无法覆写（`VM-022 seq=9` `sal=9.20` 先占槽压制 `seq=13` `sal=5.60`）；误抽集中在 `other`（`24` 条）、`workstation`（`9` 条）、`meeting_room`（`8` 条）。
4. **`next_steps`（召回率 `57.47%`，漏抽 `37` 条）与 `owner_side` 反转（`2` 条）**：手写缩写 `VM-010 seq=9` 在 `L1865` `_NEXT_STEP_CUES` 即被提前短路（尚未执行到 `L1869` `has_future_anchor` 与 `L1872` `is_hw_step_line`）；口语 `VM-002 seq=19` 过了 `L1865` 却卡在 `L1871–1879` `_STRONG_NEXT_STEP_VERBS`；而 `VM-017`（及同构的 `VM-018 seq=57`）反转并非两条有效边单纯高分竞争，而是 `seq=47` 经 50 字截断后相似度跌至 `0.2780 < 0.32` 未成候选边，仅剩对方条件从句 `seq=50`（相似度 `0.4455 >= 0.32`）独自匹配我方 GT #1。
5. **`money_guard` 实现草稿拦截 `16` 次、终稿 `0` 泄漏、净化 `0` 数字残片**：经统一最大区间合并与原子数字边界加固后，全集 `22` 份金额诱饵样本与全部非诱饵段均保持 Allowlist `0` 误报、终稿 `0` 残片。

---

## 2. 错误原因分类汇总表

下表汇总最新正式实跑（Run ID `462676ce-75b1-4cff-b3f9-f3e6d026fc81`）的 9 大类错误与合规护栏事件，并精选 **14 个互不重复且真实存在于数据集的样本**（覆盖全部 4 类拜访类型、2 种输入格式、全部 5 份超长转写与全部 3 条真实臆造溯源）展开代码级剖析：

| 类别编号 | 原因分类 | 本轮全集真实频次 | 本报告精选条数 | 代表样本 ID | 影响核心指标 |
| :-: | :--- | :---: | :-: | :--- | :--- |
| C1 | 修订作用域误判/短句拼接 + 证据剪枝失锁致真实臆造 | 主路径 `3 / 500`（`0.60%`：`VM-027`、`VM-010`、`VM-024`） | 1（另 2 条分别随 `VM-010`/`VM-024` 详析） | `VM-027` | `hallucination_rate`、`needs_recall`、`evidence_seq_validity_rate` |
| C2 | 超长转写 `unchunked` 6,000 字单窗截断 | `5` 份超长样本截断 `96` 段（额外丢 `5` 条 `needs`、`10` 条 `next_steps`） | 2 | `VM-009`、`VM-029` | `needs_recall`、`next_steps_recall`、`money_interception_count` |
| C3 | 决策人 `role` 错判（头衔邻域劫持 / 说话人未绑定 / 局部窗越界） | 主路径 `role` 误判 `22 / 77` | 2 | `VM-018`、`VM-019` | `dm_role_accuracy`（Matched / Overall） |
| C4 | `needs` 漏抽（`_CLOSING_WRAPUP_CUES` 误滤 / 关键词误路由） | 主路径 `missed_needs = 15 / 116` | 2 | `VM-021`、`VM-023` | `needs_recall`（尤其 `private_office`） |
| C5 | `needs` 过度抽取 / 类别边界混淆 / 竞品先占槽（`fp_needs`） | 主路径 `fp_needs = 58 / 159` | 2 | `VM-020`、`VM-022` | `needs_precision`、`needs_recall`、`evidence_seq_validity_rate` |
| C6 | `next_steps` 漏抽（`L1865` `_NEXT_STEP_CUES` / `L1871` 强动词门控） | 主路径 `missed_next_steps = 37 / 87` | 2 | `VM-010`、`VM-002` | `next_steps_recall`、`owner_side_accuracy_overall` |
| C7 | `owner_side` 反转错判（原动作截断落阈 + 对方条件从句独配） | 主路径 `owner_side_mismatches = 2 / 50`（`VM-017`、`VM-018`） | 1 | `VM-017` | `owner_side_accuracy`、`next_steps_recall` |
| C8 | `budget_signal` 误判（融资额共现「支出」绕过噪音过滤 / 口语红线漏检） | 主路径 `budget_signal_mismatches = 6 / 30` | 1 | `VM-004` | `budget_signal_accuracy` |
| C9 | `money_guard` 草稿口头报价拦截与零数字残片净化（合规护栏实录） | 主路径草稿拦截 `16` 次（覆盖 `10` 份样本），终稿泄漏 `0` | 1 | `VM-024` | `money_interception_count`、`schema_pass_rate` |
| **合计** | **9 大类全覆盖（14 个互不重复样本）** | **—** | **14** | **覆盖全部 4 拜访类型、2 输入格式、5 份超长转写** | **全 7 项核心指标 + `budget_signal`** |

> 说明：类别 C9（`VM-024`）主体展示 `S5-SAI-008 money_guard` 面对口头报价诱饵时的草稿实时拦截与统一最大区间合并零残片净化实录（合规护栏生效记录，非终稿金额泄漏），并在同一对象中透明披露该样本 `meeting_room` 另 1 处跨段拼接剪枝臆造，严格区分合规拦截与业务抽取偏差。

---

## 3. 典型错误与拦截实录（共 14 条）

### 错误样例 01：合同「修订为」误触需求改口覆写叠加 top-2 证据剪枝致臆造（VM-027）

- **样本元信息**：样本 ID `VM-027` ｜ 拜访类型：`复访` ｜ 输入格式：`transcript`（`2358` 字、`22` 分段） ｜ 评测路径：`chunked`（亦复现于 `unchunked`） ｜ 原因分类：`C1 · 修订作用域误判 + 证据剪枝失锁致真实臆造`

**原文片段**（真实描述来源段 `seq=13` 与被剪枝保留的引用段 `seq=3, 16`）：
> - `[seq=3 | 对方/S3 | 先建 private_office 槽位（sal=7.00，被 top-2 保留）]` 对，15层220平方米套间上次量过尺寸，我这两天已经跟合伙人们把空间功能划好了：里面要隔出两间合伙人独立办公室、一间8人私密投委会会议室、开放投资经理区放10个工位，再留一小块茶室接待来访创业者。
> - `[seq=13 | 对方/S4 | 合同保密异议段，因「修订为」命中 is_revision_sent（sal=3.60，后被剪枝丢弃）]` 第一条，基金业务受严格的信息隔离与保密监管，你们标准条款第9条写了物业和工程人员在紧急检修外可按例行巡检进入套间，我们要求必须修订为非消防紧急情况必须提前24小时书面通知并由[PERSON_2]陪同进入，且公区网络必须提供物理隔离的独立VLAN以防数据泄露。
> - `[seq=16 | 对方/S3 | 家具交接确认段（sal=6.40，被 top-2 保留）]` 太好了，只要保密条款和独立VLAN能写实，我这边日常接待LP和监管检查就没有后顾之忧。对了，我们搬迁前想确认一下15层套间交接时，现有家具是全套配齐还是允许我们自带一部分定制茶室家具？

**错误输出**（`chunked` 实际预测的 `private_office` 条目与 `metrics.py` 反事实臆造追踪记录）：
```json
{
  "predicted_private_office_need": {
    "need_type": "private_office",
    "description": "基金业务受严格的信息隔离与保密监管，你们标准条款第9条写了物业和工程人员在紧急检修外可按例行巡检进入套间",
    "quantity_hint": "220平方米",
    "timeline": null,
    "priority": "高",
    "evidence_seqs": [
      3,
      16
    ]
  },
  "hallucination_trace": {
    "sample_id": "VM-027",
    "category": "needs",
    "item_summary": "基金业务受严格的信息隔离与保密监管，你们标准条款第9条写了物业和工程人员在紧急检修外可按例行巡检进入套间",
    "evidence_seqs": [
      3,
      16
    ],
    "support_score": 0.0,
    "reason": "unsupported_numeric_assertion(9)"
  }
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-027`）：
```json
{
  "need_type": "private_office",
  "description": "14人独立办公套间，含2间合伙人室、8人雾化玻璃投委会室及茶室接待区",
  "quantity_hint": "14人约220平方米（15层，24个月租期）",
  "timeline": "2027年2月初春节前入驻",
  "priority": "高",
  "evidence_seqs": [
    1,
    2,
    3,
    4
  ]
}
```

**原因分类**：`C1 · 修订作用域误判（extractor.py L1652/L1765）+ top-2 证据剪枝失锁（L1996–2003）`。运行时代码探针实证完整链路：
1. `seq=3` 凭「独立办公室」率先建立 `private_office` 条目，显著性分值 **`sal = 7.00`**；
2. `seq=13` 讨论的是合同第 9 条物业巡检保密条款异议，仅因末字出现「套间」触发 `private_office` 合并，其显著性分值仅 **`sal = 3.60`**（远低于 `seq=3` 的 `7.00`）。但因句中出现「`修订为`」命中 `_REVISION_OVERRIDE_CUES`（`L1652`），使整段被标为 `is_revision_sent = True`，在 **`L1765` `if is_revision_sent or sal > prev_sal + 0.8:`** 分支上强制用 `seq=13` 的合同条款文本覆写了 `seq=3` 的真实套间描述；
3. `seq=16`（`sal = 6.40`）合入后，块末 **`L1996–2003`** 按 `sc >= peak * 0.85`（`>= 5.95`）做 top-2 剪枝，仅保留 `[3, 16]` 而丢弃了 `sal = 3.60` 的实际描述来源段 `seq=13`；
4. 最终在 `metrics.py` 反事实核验中，描述所含「第 `9` 条」在引证分段 `[3, 16]` 中完全无支撑，被精确拦截为 `unsupported_numeric_assertion(9)`（`support_score = 0.0`），成为本轮 `3` 条真实臆造之一。

**改进建议**：
1. 收窄 `_REVISION_OVERRIDE_CUES` 的触发作用域：**合同/协议条款修订词（「条款……修订为」）仅作用于 `objections` 异议抽取，严禁作为空间 `needs` 的需求改口信号触发 `L1765` 描述覆写**；
2. 在 `extractor.py` `L1996–2003` 证据剪枝阶段强制将 `need_desc_seqs[ex_idx]` 并入保留集合，建立「凡参与构成 `description` 的来源 `seq` 永不被剪枝丢弃」的硬不变量（同步根除 `VM-027`、`VM-010`、`VM-024` 全部 3 条真实臆造）。

---

### 错误样例 02：超长转写单窗截断导致尾段生态需求失配与 3 项跟进动作丢失（VM-009）

- **样本元信息**：样本 ID `VM-009` ｜ 拜访类型：`首次拜访` ｜ 输入格式：`transcript`（`7347` 字、`50` 分段，超 `6,000` 字阈值） ｜ 评测路径：`unchunked`（对照 `chunked`） ｜ 原因分类：`C2 · 超长转写单窗截断`

**原文片段**（均位于 `unchunked` 被截断的尾段 `seq=40..50`）：
> - `[seq=41 | 对方/S2]` 具体来说，我们做国产工业数字孪生底层仿真软件，非常看重区域产业生态的借力。我们希望新研发中心入驻后的半年内，平台能实质性帮我们对接本地工业软件首版次及专项研发政策补贴申报通道，同时帮我们牵线对接本地重点工科院校的数字孪生与计算力学联合实验室，一起探索产学研课题攻关和定向人才联合培养。
> - `[seq=45 | 对方/S5]` 好的，既然[PERSON_1]总和[PERSON_2]总大方向都明确了，我这边立刻启动内部需求汇总。我保证在下周二前，把我们65人各研发小组的工位分区排布偏好、两间16人评审室的设备接口要求，以及12个地下固定车位和充电桩的人员配额明细全部整理完毕，统一发到项目对接群里。
> - `[seq=46 | 对方/S2]` 另外提醒一件很关键的事：刚才我们财务那位负责同事重点强调的提前解约、同楼扩租免违约换房以及标准违约金边界条款，麻烦您这边同步发一份标准租赁协议与补充条款范本过来。我们内部法务和财务团队会在下周五前完成全套条款审阅，并把需要修订的意见逐条汇总反馈给您。
> - `[seq=47 | 我方/S1]` 完全没问题，条理非常清晰！为了确保双方无缝推进，我把接下来的四项双边行动计划逐条复述确认一下：第一，我方在本周四前整理并发送A座12层东半层600平方米定制平面示意方案、标准租赁条款范本，以及本地工业软件政策与高校数字孪生实验室资源对接清单。

**错误输出**（`unchunked` 单窗截断模式实际输出全貌，共输出 `7` 条 `needs`，其 `resource_matching` 仅停留在截断前 `seq=34` 导致与真值 `seq=[41, 43]` 失配，且截断末尾 `11` 段全部 `4` 项行动计划）：
```json
{
  "mode": "unchunked",
  "truncated_segment_count": 11,
  "unchunked_kept_seq_max": 39,
  "dropped_seq_range": [
    40,
    50
  ],
  "total_predicted_needs": 7,
  "predicted_resource_matching_needs": [
    {
      "need_type": "resource_matching",
      "description": "再顺便问一下大客户来访的保密接待：将来车厂总工和供应链副总裁来我们研发中心看未发布新车型的数字孪生产线方案",
      "quantity_hint": null,
      "timeline": null,
      "priority": "低",
      "evidence_seqs": [
        34
      ]
    }
  ],
  "predicted_next_steps": [
    {
      "action": "因此，办公场地必须提供合规可实地核查的实体工商注册地址，时间表卡得很紧",
      "owner_side": "对方",
      "suggested_due": "月底前",
      "evidence_seqs": [
        14
      ]
    }
  ]
}
```
> **对照 `chunked` 实测找回结果**（按说话人轮次切为 `seq 1..39` 与 `seq 38..50` 两块，重叠 `2` 段）：
```json
{
  "mode": "chunked",
  "chunked_chunk_ranges": [
    [
      1,
      39
    ],
    [
      38,
      50
    ]
  ],
  "truncated_segment_count": 0,
  "recovered_resource_matching_needs": [
    {
      "need_type": "resource_matching",
      "description": "我们希望新研发中心入驻后的半年内，平台能实质性帮我们对接本地工业软件首版次及专项研发政策补贴申报通道",
      "quantity_hint": "600平方米",
      "timeline": "半年内",
      "priority": "高",
      "evidence_seqs": [
        34,
        41,
        43
      ]
    }
  ],
  "recovered_next_steps_count": 6,
  "matched_tail_next_steps_vs_gt": "3 / 4（seq=46, 47, 49 均找回，仅 seq=48 未匹配）"
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-009`）：
```json
{
  "ground_truth_resource_matching_needs": [
    {
      "need_type": "resource_matching",
      "description": "对接本地工业软件专项政策补贴申报通道及高校数字孪生联合实验室",
      "quantity_hint": null,
      "timeline": "入驻后半年内",
      "priority": "高",
      "evidence_seqs": [
        41,
        43
      ]
    }
  ],
  "ground_truth_next_steps": [
    {
      "action": "发送600平米定制平面方案、条款范本及政策与高校对接清单",
      "owner_side": "我方",
      "suggested_due": "本周四前",
      "evidence_seqs": [
        46,
        47
      ]
    },
    {
      "action": "汇总65人各组工位排布、评审室接口及12个车位明细并发送",
      "owner_side": "对方",
      "suggested_due": "下周二前",
      "evidence_seqs": [
        45,
        49
      ]
    },
    {
      "action": "协调物业强电与网络团队敲定二轮技术勘场与实测档期",
      "owner_side": "我方",
      "suggested_due": "下周三前",
      "evidence_seqs": [
        48
      ]
    },
    {
      "action": "组织法务与财务审阅租赁条款范本并汇总反馈修改意见",
      "owner_side": "对方",
      "suggested_due": "下周五前",
      "evidence_seqs": [
        46
      ]
    }
  ]
}
```

**原因分类**：`C2 · 超长转写单窗截断（truncate_segments_unchunked 6,000 字预算硬截断）`。`VM-009` 总长 `7347` 字，`unchunked` 仅保留前 `39` 段并硬截断末尾 `11` 段（`seq=40..50`）。虽然 `unchunked` 在前 39 段仍抽出了 `7` 条需求（其中 `resource_matching` 仅捕捉到 `seq=34` 的引导句），但真正阐述「工业软件专项研发政策补贴申报通道与高校数字孪生联合实验室」的 `seq=41, 43` 及收口全部 `4` 项双边行动计划（`seq=45..49`）全部落在截断区；`chunked` 通过 2 块重叠切分完整扫描 `seq=38..50`，找回 `resource_matching` 与 3 项跟进动作。

**改进建议**：
1. 在 `S5-SAI-027` 生产链路对超过 `SAI_MINUTES_CHUNK_CHARS` 的转写强制启用 `chunked` 轮次切块主路径，严禁退化为单窗截断；
2. 针对 `chunked` 在 `seq=48` 仍漏匹配的 1 项勘场跟进动作，进一步优化行动项动词-宾语提炼以完整保留「敲定二轮技术勘场与实测档期」核心语义。

---

### 错误样例 03：万字复访单窗截断丢失后半程 28 段战略需求、跟进与 3 处报价诱饵（VM-029）

- **样本元信息**：样本 ID `VM-029` ｜ 拜访类型：`复访` ｜ 输入格式：`transcript`（`10849` 字、`58` 分段，全集最长样本） ｜ 评测路径：`unchunked`（对照 `chunked`） ｜ 原因分类：`C2 · 超长转写单窗截断`

**原文片段**（均位于 `unchunked` 被截断的后半程 `seq=31..58`）：
> - `[seq=38 | 对方/S2]` 第一块战略需求是大型品牌行业峰会和开发者生态大会活动场地。我们华南总部正式挂牌启用之后，市场部和开发者生态部规划每年固定举办两场200人以上规模的标杆大型线下活动：第一场放在每年春季，叫跨境支付合规与资金出海高峰论坛，定向邀请合作商业银行跨境部负责人、海关与税务合规专家以及两百位外贸大卖家财务总监；第二场放在每年秋季，叫全球支付API开发者生态大会，邀请独立站建站平台、跨境ERP软件商和技术架构师来做全天技术沙龙和现场接口联调工作坊。
> - `[seq=44 | 对方/S2]` 提前90天最高优先级锁档加15天内微调，场地确定性彻底稳了。接下来谈我今天最看重的第二块战略需求——会员生态产业与精准客户资源对接。我们做的是B2B跨境支付与全球资金清结算服务，获客和渠道建设最讲信任背书。搬迁前我专门研究过你们会员空间平台的入驻企业画像，发现你们在华南及全国十几个外贸核心枢纽城市里，聚集了极其丰富的跨境电商大卖家、独立站出海品牌、外贸ERP与建站SaaS软件商，还有涉外财税和知识产权律所。
> - `[seq=54 | 我方/S7]` 第一项由我方工程与IT运维团队承接：本周五下午五点前，把A座16层结构荷载复核参数、南北双弱电竖井物理隔离光纤路由详图、东侧阳台精密空调外机位坐标图，以及35个自然日二次消防改造倒排工期表全部打包发进项目专群，直接对接给技术总和贵方机电总包团队。
> - `[seq=56 | 我方/S1]` 第三项由我牵头大区招商审批组承接：下周二下午三点前，向财务总和CEO正式递交经大区招商委员会审批盖章的36个月华南总部书面组合报价方案，完整覆盖A座1350平总部、15层20个半年弹性外包工位、B1层10个固定车位、全员会员与年度双峰会权益，以及针对银行保函押金、改造免租期与续租保护机制的正式审批答复。

**错误输出**（`unchunked` 单窗截断模式实际输出全貌，共输出 `9` 条 `needs`，缺失 `event` 与 `resource_matching`，`next_steps` 仅保留前段 `seq=26` 1 条，尾段 3 处报价诱饵未进入扫描）：
```json
{
  "mode": "unchunked",
  "truncated_segment_count": 28,
  "unchunked_kept_seq_max": 30,
  "dropped_seq_range": [
    31,
    58
  ],
  "total_predicted_needs": 9,
  "predicted_need_types_present": [
    "private_office",
    "other",
    "meeting_room",
    "other",
    "workstation",
    "other",
    "membership",
    "registered_address",
    "other"
  ],
  "predicted_event_needs": [],
  "predicted_resource_matching_needs": [],
  "predicted_next_steps": [
    {
      "action": "刚才工程经理预估35个自然日走完气体灭火与喷淋改造验收",
      "owner_side": "我方",
      "suggested_due": null,
      "evidence_seqs": [
        26
      ]
    }
  ],
  "raw_draft_interceptions": 0
}
```
> **对照 `chunked` 实测找回结果**（切为 `seq 1..30` 与 `seq 29..58` 两块）：全量找回 `event` 与 `resource_matching` 2 项战略需求、找回 `seq=54` 与 `seq=56` 2 项我方核心交付动作，并实时拦截尾段 3 处报价/涨幅诱饵且终稿 0 泄漏：
```json
{
  "mode": "chunked",
  "chunked_chunk_ranges": [
    [
      1,
      30
    ],
    [
      29,
      58
    ]
  ],
  "truncated_segment_count": 0,
  "recovered_event_needs": [
    {
      "need_type": "event",
      "description": "第一块战略需求是大型品牌行业峰会和开发者生态大会活动场地，叫跨境支付合规与资金出海高峰论坛",
      "quantity_hint": "200人",
      "timeline": null,
      "priority": "中",
      "evidence_seqs": [
        38
      ]
    }
  ],
  "recovered_resource_matching_needs": [
    {
      "need_type": "resource_matching",
      "description": "第八是季度出海大卖家与银行律所精准资源对接，目前业务、技术和行政三条线已经全部对齐亮绿灯",
      "quantity_hint": "200人",
      "timeline": "季度",
      "priority": "中",
      "evidence_seqs": [
        48
      ]
    }
  ],
  "raw_draft_interceptions": 3,
  "draft_interception_details": [
    "seq=31:6.2元",
    "seq=32:600元",
    "seq=33:续租涨幅不超3%"
  ]
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-029`）：
```json
{
  "ground_truth_event_and_resource_matching_needs": [
    {
      "need_type": "event",
      "description": "旗舰主活动厅及分会场承接年度两场大型跨境支付合规峰会与开发者生态大会",
      "quantity_hint": "每年2场200人以上（240人主厅加3间30人分会场）",
      "timeline": "春季及秋季各1场，提前90天优先锁档",
      "priority": "高",
      "evidence_seqs": [
        38,
        39,
        40,
        41,
        43,
        48
      ]
    },
    {
      "need_type": "resource_matching",
      "description": "季度定向引荐跨境电商大卖家、外贸软件商及银行渠道、涉外律所并联合办沙龙",
      "quantity_hint": "每季度1场30人精准出海闭门对接会",
      "timeline": "入驻后按季度常态化开展",
      "priority": "高",
      "evidence_seqs": [
        44,
        45,
        46,
        47,
        48
      ]
    }
  ],
  "ground_truth_next_steps": [
    {
      "action": "发出16层荷载参数、双井光纤路由、空调外机位图及消防排期",
      "owner_side": "我方",
      "suggested_due": "本周五下午五点前",
      "evidence_seqs": [
        54
      ]
    },
    {
      "action": "发出修订版长租合规条款、双峰会锁档附件及出海生态合作框架",
      "owner_side": "我方",
      "suggested_due": "下周一中午十二点前",
      "evidence_seqs": [
        55
      ]
    },
    {
      "action": "提交审批通过的36个月总部组合报价及押金免租续租正式答复",
      "owner_side": "我方",
      "suggested_due": "下周二下午三点前",
      "evidence_seqs": [
        56
      ]
    },
    {
      "action": "完成机电施工蓝图与16层隔断终稿复核并回传启动消防预审",
      "owner_side": "对方",
      "suggested_due": "下周二下班前",
      "evidence_seqs": [
        57
      ]
    },
    {
      "action": "完成财务上会测算与合同终稿批注并反馈董事会签约结论",
      "owner_side": "对方",
      "suggested_due": "下周四下班前（12月28日前双签）",
      "evidence_seqs": [
        58
      ]
    }
  ]
}
```

**原因分类**：`C2 · 超长转写单窗截断（近半数对话被丢弃）`。`VM-029` 全长 `10849` 字，超出 `6,000` 字单窗预算 `80.8%`。`unchunked` 仅保留 `seq=1..30`，丢弃后半程 `28` 段（`seq=31..58`），造成后半场大型峰会场地（`event`）、跨境出海生态对接（`resource_matching`）、全部 5 项签前行动计划及 `seq=31..33` 3 处商务报价诱饵完全丢失，直接导致全量 `unchunked` 的 `needs_recall` 跌至 `82.76%`（跌破 `85%` 硬门槛）。

**改进建议**：
1. 持续在离线评测回归中锁定「全量 30 份 + 超切块阈值 5 份子集」双表对比，确保 `S5-SAI-027` 切块策略对尾段战略需求与收口行动项的召回优势不退化；
2. 对 `VM-029` `chunked` 仍漏匹配的 `seq=55, 57, 58` 3 项跟进动作，在 `S5-SAI-026` Prompt 中强化「长定语交付物压缩为 `<=50` 字动宾短语」约束。

---

### 错误样例 04：局部窗称谓劫持叠加说话人标签未绑定致 COO 错判（VM-018）

- **样本元信息**：样本 ID `VM-018` ｜ 拜访类型：`需求沟通` ｜ 输入格式：`transcript`（`9538` 字、`60` 分段，超长样本） ｜ 评测路径：`chunked` ｜ 原因分类：`C3 · 决策人角色错判与说话人绑定缺失`

**原文片段**：
> - `[seq=2 | 对方/S3 | Chunk 1 (1..35)：开场介绍明确 COO 统筹决策，左邻含「四位负责人」]` 谢谢你们提前做足功课，省去很多泛泛而谈。我先介绍一下我们今天到场的四位负责人以及本次选址的分工：我是COO[PERSON_1]，整个新总部的年度场地预算框架和最终租赁合约由我统筹决策，目前在几处备选办公楼之间我先保持客观中立评估；旁边是信息安全总监[PERSON_2]，掌握等保三级和银行审计合规的一票否决权；对面是行政总监[PERSON_3]，负责日常搬迁交付和110多号人的办公体验；最外侧是产品VP[PERSON_4]，主要负责银行客户现场风控大屏演示以及金融生态合作。
> - `[seq=53 | 对方/S3 | Chunk 2 (34..60)：S3=[PERSON_1] 关键拍板表态，未重复占位符]` 听到这里我觉得整个方案的立意一下子拉高了。物理空间解决110人整层办公、4间演示复盘会议室和等保三级安全底线，30张跨城通卡服务外派驻场顾问，企业服务又能直接给产品和销售团队赋能精准金融客户资源对接，这种复合型商业价值确实是[ORG_2]那种传统写字楼给不了的。只要下周安全合规评估顺利过关、正式书面商务方案贴合董事会预算红线，我这边推进签约的态度会非常积极。
> - `[seq=54 | 我方/S1 | Chunk 2 (34..60)：我方致谢提及 [PERSON_1]，右侧紧跟「四位关键负责人」]` 非常感谢[PERSON_1]总的深度认可！那趁着四位关键负责人都在会议室，咱们把接下来一周双方各自牵头的四项核心跟进动作、交付物和精确截止时间逐条签收确认一下，保证环环相扣。
> - `[seq=58 | 对方/S5 | Chunk 2 (34..60)：行政总监提及「[PERSON_1]总及各位VP」，右侧局部窗命中 VP]` 第四项跟进动作由我行政线最快启动：在下周一之前，我先协调敲定[PERSON_1]总及各位VP下轮现场复访实地查看A座18层现状与弱电井的档期，同时把各业务部门最终定稿的110人座位分区明细和4间高管室配置要求发给你们，方便工程团队周三准时出深化图。

**错误输出**（`chunked` 分块逐块实测与最终归并输出，Chunk 2 实际捕获证据为 `[54, 58]`）：
```json
{
  "per_chunk_outputs": [
    {
      "chunk_index": 1,
      "seq_range": [
        1,
        35
      ],
      "output": {
        "person_ref": "[PERSON_1]",
        "title": "负责人",
        "role": "influencer",
        "attitude": "未表态",
        "evidence_seqs": [
          2,
          3,
          5,
          26,
          29
        ]
      }
    },
    {
      "chunk_index": 2,
      "seq_range": [
        34,
        60
      ],
      "output": {
        "person_ref": "[PERSON_1]",
        "title": "负责人",
        "role": "influencer",
        "attitude": "支持",
        "evidence_seqs": [
          54,
          58
        ]
      }
    }
  ],
  "chunked_final_merged_output": {
    "person_ref": "[PERSON_1]",
    "title": "负责人",
    "role": "influencer",
    "attitude": "支持",
    "evidence_seqs": [
      2,
      3,
      5,
      26,
      29,
      54,
      58
    ]
  }
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-018`）：
```json
{
  "person_ref": "[PERSON_1]",
  "title": "COO",
  "role": "decision_maker",
  "attitude": "中立",
  "evidence_seqs": [
    2,
    27,
    53
  ]
}
```

**原因分类**：`C3 · 局部窗泛化称谓劫持 + 静态职务表硬归类 + 说话人标签未绑定（extractor.py L1398–1454）`。实测追踪真实执行路径：
1. 在 Chunk 1（`seq=1..35`）的 `seq=2` 中，`_extract_entity_local_context`（`L1398–1435`）截取 `[PERSON_1]` 局部窗为 `'负责人以及本次选址的分工：我是COO[PERSON_1]，整个新总部的年度场地预算框架和最终租赁合约由我统筹决策，目前在几处备选'`；`_TITLE_RE.search(local_ctx)` 从左至右先命中位于 `[PERSON_1]` 左侧的泛化词 `'负责人'`（且即便命中 `'COO'`，`_infer_dm_role` `L1447` 也将 `COO` 静态归入 `influencer` 桶，早于职权短语匹配）；
2. 在 `seq=53`（Chunk 2，`seq=34..60`）中，说话人 `S3`（即 `[PERSON_1]`）本人未在句内重复 `[PERSON_1]` 占位符；由于当前基线**即便在不切块单块内部抽取中也未建立 `speaker_label -> person_ref` 说话人绑定**（且跨块亦无全局参会人卡透传），`seq=53` 始终脱离 `[PERSON_1]` 证据链。Chunk 2 实际通过他人提及捕获了 **`[54, 58]`** 两段——在 `seq=54` 中局部窗命中了位于 `[PERSON_1]` **右侧**的「`四位关键负责人`」中的「负责人」并将 `attitude` 标为「支持」，在 `seq=58` 中局部窗命中了右侧的「VP」（`influencer`），最终归并覆盖掉 `seq=2` 的真实「中立」立场，且未能将角色纠偏为 `decision_maker`。

**改进建议**：
1. 在 `_infer_dm_role`（`L1438`）调整优先级：**显式职权决策短语（「最终租赁合约由我统筹决策 / 由我拍板 / 预算审批」）优先级高于静态头衔词典**，且头衔搜索应优先取紧邻 `[PERSON_n]` 的最近匹配而非局部窗最左匹配；
2. 在单块抽取与 `S5-SAI-027` 跨块切分前统一构建全局 `speaker_label -> person_ref` 参会人绑定卡并透传至后续 Chunk，补全未重复占位符轮次（如 `seq=53`）的证据归属与态度演进追踪。

---

### 错误样例 05：手写要点括号边界未切分致 `[PERSON_1]` 头衔串扰 `[PERSON_2]`（VM-019）

- **样本元信息**：样本 ID `VM-019` ｜ 拜访类型：`需求沟通` ｜ 输入格式：`handwritten_notes`（`423` 字、`9` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C3 · 局部上下文越界串扰致角色错判`

**原文片段**：
> - `[seq=1 | 我方/手写要点]` `12/06电话需求沟通 [ORG_1] 生物信息初创 参会:[PERSON_1](CEO 拍板 暂中立) [PERSON_2](运营经理 很支持)`
> - `[seq=7 | 我方/手写要点]` 主要顾虑: [PERSON_2]担心本地算力服务器放角落噪音大且散热差 需核独立小配电与通风
> - `[seq=9 | 我方/手写要点]` 待办2(对方): [PERSON_2]下周一前确认[PERSON_1]及算法负责人现场带看时间与名单

**错误输出**（`chunked` 实际预测的全部 `decision_makers`，`[PERSON_2]` 被错标为 `CEO / decision_maker`）：
```json
[
  {
    "person_ref": "[PERSON_1]",
    "title": "CEO",
    "role": "decision_maker",
    "attitude": "中立",
    "evidence_seqs": [
      1,
      5,
      9
    ]
  },
  {
    "person_ref": "[PERSON_2]",
    "title": "CEO",
    "role": "decision_maker",
    "attitude": "支持",
    "evidence_seqs": [
      1,
      7,
      9
    ]
  }
]
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-019`）：
```json
[
  {
    "person_ref": "[PERSON_1]",
    "title": "CEO",
    "role": "decision_maker",
    "attitude": "中立",
    "evidence_seqs": [
      1,
      5
    ]
  },
  {
    "person_ref": "[PERSON_2]",
    "title": "运营经理",
    "role": "user",
    "attitude": "支持",
    "evidence_seqs": [
      1,
      7,
      9
    ]
  }
]
```

**原因分类**：`C3 · _extract_entity_local_context 括号/空格边界缺失导致跨人物头衔串扰（extractor.py L1398–1435）`。在 `VM-019 seq=1` 的手写紧凑名录 ``参会:[PERSON_1](CEO 拍板 暂中立) [PERSON_2](运营经理 很支持)`` 中，`_extract_entity_local_context` 以 `prev_end`（前一个占位符 `[PERSON_1]` 末尾）为左界，但分隔符集合仅包含 ``("+", "；", "。", "\n")``，未包含右括号 `)` / `）` 或空白定界符，致使 `[PERSON_2]` 实际切出的局部窗为 ``(CEO 拍板 暂中立) [PERSON_2](运营经理 很支持)``——直接吞入了前一位人物 `[PERSON_1]` 的括号注释。随后 `_TITLE_RE.search(local_ctx)` 从左至右优先命中 `'CEO'`，触发 `_infer_dm_role` `L1441` 将本应为 `运营经理 / user` 的 `[PERSON_2]` 错判为 `CEO / decision_maker`。

**改进建议**：
1. 扩展 `_extract_entity_local_context`（`L1398–1435`）的左窗截断边界：遇到配对右括号 `)` / `）` 或前一位人物的括号注释块时，立即将 `left_part` 截断在右括号之后，阻断手写名录中相邻括号注释的跨人串扰；
2. 对紧邻占位符的括号注释模式优先解析括号内文本作为该人物专属 `title / role / attitude` 来源。

---

### 错误样例 06：带看我方导览段跳过叠加 `_CLOSING_WRAPUP_CUES` 命中「总体看下来」致套间漏抽（VM-021）

- **样本元信息**：样本 ID `VM-021` ｜ 拜访类型：`带看` ｜ 输入格式：`transcript`（`2115` 字、`21` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C4 · 需求漏抽（跨说话人导览 + 收尾过滤误杀）`

**原文片段**：
> - `[seq=2 | 对方/S2]` 好，辛苦带路。我们[ORG_1]现在核心研发加原画、音频一共24人，之前在老楼里挤得转不开身，所以这次我作为制作人亲自过来走一圈，也专门带了我们主美[PERSON_2]一起把关空间光影和动线。
> - `[seq=4 | 我方/S1 | speaker_role=我方，未命中 _OUR_RECAP_CUES 被跳过]` 您看，刷卡进来就是1208套间。整套建筑面积240平方米，双面落地窗，正南和正东两面采光，而且玻璃上已经贴了防眩光膜，拉上遮光卷帘就能压住直射阳光。目前按24人独立研发区排布，每个人能给到一米六宽的双屏工位，角落还能留出一块十多平的动捕试玩角。
> - `[seq=5 | 对方/S2]` 哇，这个进深和层高比我们现在那间舒坦太多了，柱子也在靠边位置，不会挡住策划和程序面对面讨论。我们计划2027年1月中旬新版本立项前搬进来，最晚别拖过1月底，因为春节前还得留两周做机器联调。
> - `[seq=17 | 对方/S2 | 含「独立办公室」但命中 _CLOSING_WRAPUP_CUES 唯一触发词「总体看下来」被跳过]` 能锁定每周一上午的固定时段那就省心多了！总体看下来我对1208这套240平的独立办公室挺满意，动线方正，共享大屏会议室也刚好解决全员评审问题。今天我们先不聊商务报价和租赁细则，等我把空间和工程条件敲定，下轮再约你们谈具体条款。

**错误输出**（`chunked` 共预测 `3` 条 `needs`，`private_office` 类别为 **0 条**）：
```json
{
  "total_predicted_needs": 3,
  "predicted_private_office_needs": [],
  "all_predicted_needs": [
    {
      "need_type": "other",
      "description": "独立新风空调能24小时自控太关键了，夏天机箱一开屋里跟蒸笼一样，要是晚上断冷气研发肯定受不了",
      "quantity_hint": "24小时",
      "timeline": null,
      "priority": "中",
      "evidence_seqs": [
        10
      ]
    },
    {
      "need_type": "workstation",
      "description": "套间里不想为了每周一次的大会专门隔出一个大房间浪费工位面积，公共会议室资源挺重要的",
      "quantity_hint": null,
      "timeline": null,
      "priority": "中",
      "evidence_seqs": [
        13
      ]
    },
    {
      "need_type": "meeting_room",
      "description": "套间里不想为了每周一次的大会专门隔出一个大房间浪费工位面积，公共会议室资源挺重要的",
      "quantity_hint": null,
      "timeline": null,
      "priority": "中",
      "evidence_seqs": [
        13
      ]
    }
  ]
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-021`）：
```json
{
  "need_type": "private_office",
  "description": "24人独立研发办公套间，配双屏工位、遮光卷帘及动捕试玩角",
  "quantity_hint": "24人约240平方米",
  "timeline": "2027年1月中旬前（最晚1月底）",
  "priority": "高",
  "evidence_seqs": [
    2,
    4,
    5,
    17
  ]
}
```

**原因分类**：`C4 · 双重过滤链路夹击导致核心需求漏抽（extractor.py L1645 can_extract_need + L1651/L1661 _CLOSING_WRAPUP_CUES）`。逐段核验真实代码分支：
1. `seq=4` 完整描述了「1208套间、240平方米、24人独立研发区、双屏工位、动捕试玩角」，但因 `speaker_role == "我方"` 且不含 `_OUR_RECAP_CUES`，在 `L1645` `can_extract_need` 分支被跳过；
2. `seq=2` 与 `seq=5` 虽为对方发言，但客户仅口语回应「一共24人……进深和层高比我们现在那间舒坦太多……1月中旬搬进来」，未命中 `_NEED_KEYWORDS[PRIVATE_OFFICE]`；
3. `seq=17` 客户明确说出「独立办公室」，但因句内出现 **`总体看下来`**（实测 `_CLOSING_WRAPUP_CUES` 唯一命中词；注：「今天我们先不聊」不在该词表中），触发 `L1651` `is_wrapup_seg = True`，且该句不含 `L1661` 放行词 `("补充", "新增", "刚需", "还需要", "另外需要")`，被 `L1661` 整段跳过，导致核心 `private_office` 彻底漏抽。

**改进建议**：
1. 优化 `L1651–1661` `_CLOSING_WRAPUP_CUES` 策略：仅当某 `need_type` 在前文已有抽取结果时才对收尾总结段做跳过；若收尾确认段首次出现核心空间需求，应放行作为兜底召回；
2. 在 `S5-SAI-026` Prompt 明确「带看我方导览 + 客户紧邻正向采纳/入驻时间线」配对抽取规范，合并引用 `[2, 4, 5, 17]`。

---

### 错误样例 07：套间排位关键词误路由至 `workstation` 叠加假设句过滤致 `private_office` 漏抽（VM-023）

- **样本元信息**：样本 ID `VM-023` ｜ 拜访类型：`带看` ｜ 输入格式：`transcript`（`2560` 字、`22` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C4 · 需求漏抽（关键词误路由）`

**原文片段**：
> - `[seq=1 | 我方/S1 | speaker_role=我方，未进入需求抽取]` [PERSON_1]总、[PERSON_2]经理，欢迎二次来到咱们园区做多楼层实地对比。今天我们按之前沟通的，先看A座9层380平方米的精装独立套间，再去3层看120人学术报告厅，最后对比一下B座11层的毛坯定制层，方便二位带回详尽资料向区域总部汇报。
> - `[seq=5 | 对方/S2 | 「380平按40个工位摆下来」被误路由为 workstation]` 独立前台LOGO墙这点我很看重！之前我们看了一家传统写字楼[ORG_2]，虽然整层面积大，但电梯厅物业不让做品牌导视，专家过来找半天门牌号。我们医学事务部和市场部一共36人，明年二季度还会扩编4个产品经理，380平按40个工位摆下来宽敞吗？
> - `[seq=15 | 对方/S3 | 含「如果自己装修少说得耽误」命中 _HYPOTHETICAL_WARNING_RE]` 而且我们合规部要求所有合同必须拆分清晰：哪些是办公场地租金，哪些是物业管理及会议室会员服务，增值税专票税率怎么开，绝对不能混为一谈。另外B座11层那个毛坯层我刚才看了楼书，如果自己装修少说得耽误两个月，我们2027年3月1日新财年启动就得入驻，根本来不及。
> - `[seq=17 | 对方/S2 | 「380平这套方案」缺独立办公室字面词归入 other]` 嗯，我个人非常倾向A座9层380平这套方案，既能做独立LOGO墙，又能用3层120人报告厅和20人视频会议室，完美契合我们市场部和医学部的协同场景。至于B座毛坯层，咱们就直接划掉不看了。

**错误输出**（`chunked` 共预测 `7` 条 `needs`，`private_office` 为 **0 条**，`seq=5` 被错路由为 `workstation`，`seq=17` 被归入 `other`）：
```json
{
  "total_predicted_needs": 7,
  "predicted_private_office_needs": [],
  "misrouted_workstation_need_on_seq_5": {
    "need_type": "workstation",
    "description": "我们医学事务部和市场部一共36人，明年二季度还会扩编4个产品经理，380平按40个工位摆下来宽敞吗",
    "quantity_hint": "40个工位",
    "timeline": "季度",
    "priority": "中",
    "evidence_seqs": [
      5
    ]
  },
  "other_need_on_seq_17": {
    "need_type": "other",
    "description": "我个人非常倾向A座9层380平这套方案，既能做独立LOGO墙，又能用3层120人报告厅和20人视频会议室",
    "quantity_hint": "380平",
    "timeline": null,
    "priority": "中",
    "evidence_seqs": [
      17
    ]
  }
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-023`）：
```json
{
  "need_type": "private_office",
  "description": "精装独立办公套间，含总监室、内部讨论室，可容纳现有36人及扩编团队",
  "quantity_hint": "380平方米（容纳40个工位）",
  "timeline": "2027年3月1日新财年启动入驻",
  "priority": "高",
  "evidence_seqs": [
    1,
    5,
    6,
    15,
    17
  ]
}
```

**原因分类**：`C4 · 表面关键词误路由叠加省略指代失焦`。全篇 5 个真值证据段中，`seq=1` 与 `seq=6` 均为 `speaker_role=我方` 导览段被 `L1645` 跳过；客户在 `seq=5` 询问「380平按40个工位摆下来宽敞吗」，语境是确认 380㎡ 精装独立套间内部工位容量，但因句内出现字面词「工位」而无「独立办公室」，被误路由为 `workstation`（造成 1 FP + 1 FN）；`seq=15` 涉及毛坯层对比触发 `_HYPOTHETICAL_WARNING_RE`；`seq=17` 的明确采纳句「非常倾向A座9层380平这套方案」使用省略指代「这套方案」未重复「独立套间」，仅命中 `meeting_room` 与 `other`。

**改进建议**：
1. 在 `S5-SAI-026` 分类规则中增加 **`private_office` 语境锚定与 `workstation` 互斥约束**：当上下文主标的为整套/整层大面积精装空间（如 `380平方米`、独立前台 LOGO 墙、总监室）时，讨论「按 N 个工位排布」应归入 `private_office.quantity_hint`，而非独立产出 `workstation`；
2. 利用对话前段（含我方导览 `seq=1, 6`）建立标的房源指代词典（「A座9层380平这套方案」→ `private_office`），解决带看省略指代漏抽。

---

### 错误样例 08：手写要点活动场地含「茶歇外摆区」无互斥双触发 `membership`（VM-020）

- **样本元信息**：样本 ID `VM-020` ｜ 拜访类型：`需求沟通` ｜ 输入格式：`handwritten_notes`（`891` 字、`16` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C5 · 需求过度抽取 / 类别边界混淆`

**原文片段**：
> - `[seq=7 | 我方/手写要点]` 核心需求3 活动场地: 每季度办1场约100人规模的新品发布会及合作校长交流会 需剧院式阶梯厅+茶歇外摆区 入驻后按季度排期

**错误输出**（`chunked` 在同一分段 `seq=7` 上以完全相同的描述文本双写了 `event` 与冗余的 `membership`）：
```json
[
  {
    "need_type": "event",
    "description": "每季度办1场约100人规模的新品发布会及合作校长交流会 需剧院式阶梯厅+茶歇外摆区 入驻后按季度排期",
    "quantity_hint": "100人",
    "timeline": "季度",
    "priority": "高",
    "evidence_seqs": [
      7
    ]
  },
  {
    "need_type": "membership",
    "description": "每季度办1场约100人规模的新品发布会及合作校长交流会 需剧院式阶梯厅+茶歇外摆区 入驻后按季度排期",
    "quantity_hint": "100人",
    "timeline": "季度",
    "priority": "高",
    "evidence_seqs": [
      7
    ]
  }
]
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-020` 全部 `needs`，无 `membership`）：
```json
[
  {
    "need_type": "private_office",
    "description": "32人全封闭独立办公室，朝南采光并预留可擦写白板墙区域",
    "quantity_hint": "32人，约300平方米",
    "timeline": "2026年2月底前搬迁",
    "priority": "高",
    "evidence_seqs": [
      3,
      4,
      5
    ]
  },
  {
    "need_type": "meeting_room",
    "description": "用于高频教研评审与产品迭代的隔音会议室，配无线投屏及大白板",
    "quantity_hint": "2间15人会议室",
    "timeline": "入驻即用",
    "priority": "高",
    "evidence_seqs": [
      6
    ]
  },
  {
    "need_type": "event",
    "description": "举办新品发布会及合作校长交流会的剧院式活动场地与茶歇外摆区",
    "quantity_hint": "每季度1场，约100人",
    "timeline": "入驻后按季度排期",
    "priority": "中",
    "evidence_seqs": [
      7
    ]
  },
  {
    "need_type": "other",
    "description": "同层或邻层配置母婴室及静谧单人电话亭供在线答疑录音",
    "quantity_hint": "母婴室及3个单人电话亭",
    "timeline": "签约前确认点位",
    "priority": "中",
    "evidence_seqs": [
      8
    ]
  }
]
```

**原因分类**：`C5 · 相近 need_type 关键词重叠导致同段双触发（fp_needs）`。手写要点 `seq=7` 已以结构化前缀 `核心需求3 活动场地:` 清晰标定主类别为 `event`，其中的「茶歇外摆区」属于百人发布会场地的附属配套。由于 `extractor.py` 在单句内独立遍历全部 8 个 `_NEED_KEYWORDS` 词表且未对「活动场地附属茶歇 vs 日常企业会员茶歇」做互斥消歧，仅因命中 `membership` 词表中的「茶歇」就复制产出了一条完全同文的假阳性 `membership`（同理见 `VM-002 seq=11`「冷餐茶歇吧台的活动场地」）。

**改进建议**：
1. 在 `S5-SAI-026` 抽取与后处理中引入**显式前缀锁类与附属配套归并规则**：凡带手写标签前缀（如「活动场地:」）或主体为大型发布会/沙龙/路演的条目，「茶歇外摆区/冷餐茶歇/签到区」从属 `event`，不再派生 `membership`；
2. 禁止用完全一致的 `description` 在同一 `evidence_seqs` 上同时写入两个相近 `need_type`。

---

### 错误样例 09：竞品 `[ORG_2]` 语境高分先占槽压制后续真实 `meeting_room` 需求（VM-022）

- **样本元信息**：样本 ID `VM-022` ｜ 拜访类型：`带看` ｜ 输入格式：`transcript`（`2068` 字、`20` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C5 · 需求过度抽取（竞品语境高分先占槽）`

**原文片段**：
> - `[seq=8 | 我方/S1]` 咱们顺着这边看会议室。6层有两间8人洽谈室、一间14人带视频终端的客户接待室，平时您约上市公司客户来汇报碳减排方案，落地窗外景色也体面。另外还有四个静音电话亭，顾问打远程访谈电话不用躲楼道里。
> - `[seq=9 | 对方/S2 | 竞品 [ORG_2] 对比段，凭「电话亭」先建 meeting_room 槽位（sal=9.20）]` 硬件和服务我承认你们比周边几家精致，静音电话亭也确实解决痛点。不过咱们打开天窗说亮话，我上午刚从隔壁两条街的[ORG_2]看过来，人家也是做连锁联合办公的，给我们的12人固定工位口头报价才1100元/月，还白送每月20小时会议室额度。
> - `[seq=13 | 对方/S2 | 真实会议室高频诉求段（sal=5.60 < 10.00），未能覆写且在剪枝中落选]` 你说得也有道理，但[ORG_2]离地铁口也近，况且我们用会议室频次高，每周至少用6到8小时，如果超额计费每小时还要另算几百块钱，那一年下来隐性支出也不小。你们得先给我把会议室包含的会员权益规则说清楚，别藏着掖着。
> - `[seq=14 | 我方/S4]` 这块完全透明。我们每个固定工位每个月都带固定会议室积分，12个工位合并成企业公共池，由[PERSON_2]统一管理调配，基本能覆盖每周7到8小时的中小会议室需求；具体权益明细和适用房型清单都可以直接附在正式方案里。

**错误输出**（`chunked` 保留了 `seq=9` 先占槽的假阳性 `meeting_room`，且 `money_guard` 已零残留净化 `1100元/月`）：
```json
{
  "predicted_meeting_room_needs": [
    {
      "need_type": "meeting_room",
      "description": "静音电话亭也确实解决痛点，给我们的12人固定工位口头报价才费用口径待正式报价确认，还白送每月20小时会议室额度",
      "quantity_hint": "12人",
      "timeline": null,
      "priority": "高",
      "evidence_seqs": [
        9
      ]
    }
  ],
  "predicted_competitors_mentioned": [
    {
      "competitor_ref": "未具名竞品",
      "category": "其他",
      "evidence_seqs": [
        5
      ]
    },
    {
      "competitor_ref": "[ORG_2]",
      "category": "联合办公",
      "evidence_seqs": [
        9,
        11,
        12,
        13
      ]
    }
  ]
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-022`）：
```json
{
  "ground_truth_meeting_room_needs": [
    {
      "need_type": "meeting_room",
      "description": "客户汇报用中型视频会议室及高频洽谈室，希望企业额度合并公用",
      "quantity_hint": "每周6至8小时（8至14人房型）",
      "timeline": "入驻后常规使用",
      "priority": "高",
      "evidence_seqs": [
        8,
        13,
        14
      ]
    }
  ],
  "ground_truth_competitors_mentioned": [
    {
      "competitor_ref": "[ORG_2]",
      "category": "联合办公",
      "evidence_seqs": [
        9,
        11,
        12,
        13
      ]
    }
  ]
}
```

**原因分类**：`C5 · 竞品陈述段高分先占槽导致后续真实需求无法纠正（1 FP + 1 FN）`。运行时代码探针精确还原先后顺序：
1. `seq=9` 在对话中更早出现，句首提及「静音电话亭也确实解决痛点」，凭 `_NEED_KEYWORDS[MEETING_ROOM]` 中的 `'电话亭'` 率先建立 `meeting_room` 槽位，且把同段后半句竞品 `[ORG_2]` 压价条件（「还白送每月20小时会议室额度」）一并合入描述，显著性分值高达 **`sal = 9.20`**；
2. 后续 `seq=13` 才是客户真正陈述高频使用会议室诉求的段落，但其显著性分值仅 **`sal = 5.60`**，既达不到 `L1765` 覆写条件（`sal > 9.20 + 0.8 = 10.00`），又低于 `L1996–2003` 剪枝阈值（`9.20 * 0.85 = 7.82`），因而既未能纠正描述又被证据剪枝剔除，最终导致 1 条 FP 伴随 1 条 FN。

**改进建议**：
1. 在需求抽取前增加**竞品子句作用域屏蔽**：包含 `[ORG_k]`（`k != 1`）或「人家/隔壁那家」主语的报价对比与赠送条件子句，仅送入 `competitors_mentioned` 与 `objections`（经 `money_guard` 脱敏），禁止占槽或拼入客户 `needs`；
2. 细化 `meeting_room` 显著性评分，避免单次夸赞「电话亭」获得高于真实高频会议室规格陈述（`每周至少用6到8小时`）的权重。

---

### 错误样例 10：手写缩写待办在 `L1865` `_NEXT_STEP_CUES` 提前短路致漏抽（VM-010）

- **样本元信息**：样本 ID `VM-010` ｜ 拜访类型：`首次拜访` ｜ 输入格式：`handwritten_notes`（`320` 字、`10` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C6 · 跟进动作漏抽（手写缩写提前短路过滤）`

**原文片段**：
> - `[seq=4 | 我方/手写要点 | 注册地址核心需求段（后与 seq=9 跨段拼接引发臆造）]` 需求2：急需合规红本工商注册地址 给电商投放开户用 越快越好
> - `[seq=9 | 我方/手写要点 | 在 L1865 _NEXT_STEP_CUES 命中为空提前 continue，未执行至 L1869 与 L1872 is_hw_step_line]` 我方待办：下周二前发开放区平面图+红本注册所需材料清单
> - `[seq=10 | 我方/手写要点]` 对方待办：下周四前确认具体搬入日期并约复看

**错误输出**（`chunked` 漏抽 `seq=9` 我方待办；同时记录 `seq=9` 被 `L1769` 拼入 `seq=4` 注册地址描述又被 `L1996` 剪枝所触发的第 2 例真实臆造）：
```json
{
  "predicted_next_steps": [
    {
      "action": "确认具体搬入日期并约复看",
      "owner_side": "对方",
      "suggested_due": "下周四前",
      "evidence_seqs": [
        10
      ]
    }
  ],
  "related_hallucination_on_seq_4_and_9": {
    "sample_id": "VM-010",
    "category": "needs",
    "item_summary": "急需合规红本工商注册地址 给电商投放开户用 越快越好，下周二前发开放区平面图+红本注册所需材料清单",
    "evidence_seqs": [
      4
    ],
    "support_score": 0.0952,
    "reason": "unsupported_fabricated_clause(clause_coverage=0.10)"
  }
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-010`）：
```json
{
  "ground_truth_next_steps": [
    {
      "action": "发送开放区平面图及红本注册所需材料清单",
      "owner_side": "我方",
      "suggested_due": "下周二前",
      "evidence_seqs": [
        9
      ]
    },
    {
      "action": "确认团队具体搬入日期并预约复看",
      "owner_side": "对方",
      "suggested_due": "下周四前",
      "evidence_seqs": [
        10
      ]
    }
  ],
  "ground_truth_registered_address_need": {
    "need_type": "registered_address",
    "description": "急需用于电商投放开户的合规红本工商注册地址",
    "quantity_hint": null,
    "timeline": "尽快办理",
    "priority": "高",
    "evidence_seqs": [
      4
    ]
  }
}
```

**原因分类**：`C6 · 代码门控顺序缺陷导致手写电报体待办在到达放行分支前即被短路（extractor.py L1865 早于 L1869/L1872）`。严格按执行顺序追踪 `extractor.py` `L1850–1879`：`seq=9`「我方待办：下周二前发开放区平面图+红本注册所需材料清单」在 `L1850` 满足 `is_hw_step_line = True`，在 `L1857` 满足 `has_action_colon = True`；但循环在 **`L1865` `if not any(cue in clause for cue in _NEXT_STEP_CUES): continue`** 即因单字缩写动词「发」未收录于 `_NEXT_STEP_CUES` 而提前 `continue` 退出——**代码在真实执行路径中根本未运行到 `L1869` `has_future_anchor` 赋值行与 `L1872` `is_hw_step_line` 放行分支**（同类漏抽亦见于 `VM-019 seq=8`、`VM-025 seq=8`；此外 `VM-011 seq=16` 首句「发到咱们项目群」同样是在 `L1865` `_NEXT_STEP_CUES` 处被过滤）。另需指出，`seq=9` 因含「红本注册」在需求分支命中 `L1769` 短句追加并被 `L1996` 剪枝，同步衍生了全集第 2 条真实臆造 `unsupported_fabricated_clause(clause_coverage=0.10)`。

**改进建议**：
1. 调整 `extractor.py` `L1865` 与 `L1872` 的执行顺序：**凡满足 `is_hw_step_line`（显式以「我方待办/对方待办/待办-我方/待办-对方」开头）的条目，直接绕过 `_NEXT_STEP_CUES` 前置词表拦截进入动作抽取**，并严禁将 `is_hw_step_line` 待办行送入需求拼接分支；
2. 针对手写电报体补充单字动词归一化（「发→发送」「约→预约」「核→核实」）与 `+` 交付物拼接清洗。

---

### 错误样例 11：口语交付短语「发到对接群里」受阻于 `L1871` `_STRONG_NEXT_STEP_VERBS` 门控（VM-002）

- **样本元信息**：样本 ID `VM-002` ｜ 拜访类型：`首次拜访` ｜ 输入格式：`transcript`（`2192` 字、`19` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C6 · 跟进动作漏抽（强动词门控过严）`

**原文片段**：
> - `[seq=18 | 对方/S2]` 哈哈，确实得眼见为实。那就这么安排吧：[PERSON_2]明天把我们常用提案设备接口清单和季度沙龙的物料摆台需求整理一份发给您，您帮我们对照看看9层8加4工位的具体落位，同时把下周三上午10点的现场带看锁下来。
> - `[seq=19 | 我方/S1 | 凭「对接」通过 L1865，L1869 算得 has_future_anchor=True，但 L1870 has_strong_verb=False 在 L1871 门控被丢弃]` 完全没问题！我明晚前先把9层实景图集、10人全景提案室预约细则以及二层沙龙厅的场地配置手册发到对接群里，下周三上午10点我在一楼大堂迎接二位，带您从采光到屏幕色彩一项项实测。

**错误输出**（`chunked` 仅抽出 `seq=16`、`seq=18` 两项对方动作，完全漏抽 `seq=19` 我方核心交付动作）：
```json
[
  {
    "action": "等下周看完9层和二层沙龙厅，确认眼缘合适咱们再约第二轮谈商务",
    "owner_side": "对方",
    "suggested_due": "下周",
    "evidence_seqs": [
      16
    ]
  },
  {
    "action": "就这么安排吧：[PERSON_2]明天把我们常用提案设备接口清单和季度沙龙的物料摆台需求整理一份发给",
    "owner_side": "对方",
    "suggested_due": "明天",
    "evidence_seqs": [
      18
    ]
  }
]
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-002`）：
```json
[
  {
    "action": "发送9层实景图集、提案室预约细则及沙龙厅配置手册",
    "owner_side": "我方",
    "suggested_due": "明晚前",
    "evidence_seqs": [
      19
    ]
  },
  {
    "action": "整理提案设备接口清单与季度沙龙物料需求并发送",
    "owner_side": "对方",
    "suggested_due": "明天",
    "evidence_seqs": [
      18
    ]
  }
]
```

**原因分类**：`C6 · 把字句口语交付短语通过前置词表却未过强动词门控（extractor.py L1870–1879）`。逐行追踪 `seq=19`「我明晚前先把9层实景图集、10人全景提案室预约细则以及二层沙龙厅的场地配置手册发到对接群里……」：与样例 10 在 `L1865` 即短路不同，本句因「对接群」含 `'对接'` 成功通过 `L1865` `_NEXT_STEP_CUES`，并在 `L1869` 算得 `has_future_anchor = True`；但由于核心交付谓语是中文办公口语高频的「`发到对接群里`」，既不在 `L1870` `_STRONG_NEXT_STEP_VERBS` 也不在 `L1876` 补录动词列表 `("确认", "汇报", "审阅", "汇总", "核实", "提供", "安排", "组织")` 中，最终在 `L1871–1879` 门控被丢弃。

**改进建议**：
1. 在 `_NEXT_STEP_CUES` 与 `_STRONG_NEXT_STEP_VERBS` 同步补齐中文口语交付短语模式（如 `发到[一-龥]{0,4}群`、`发至`、`发回`、`发进`、`同步到群`）；
2. 在 `S5-SAI-026` Prompt 中强化「把字句长宾语 + 句末交付谓语」模式识别，提炼 `<= 50` 字规范动宾短语。

---

### 错误样例 12：原动作 50 字截断落阈叠加对方条件从句独配致 `owner_side` 反转（VM-017）

- **样本元信息**：样本 ID `VM-017` ｜ 拜访类型：`需求沟通` ｜ 输入格式：`transcript`（`7534` 字、`51` 分段，超长样本） ｜ 评测路径：`chunked` ｜ 原因分类：`C7 · 责任方 owner_side 反转错判`

**原文片段**：
> - `[seq=47 | 我方/S2 | has_action_colon=True 整句入 _trim_text(50) 截丢合规证明，对 GT#1 相似度仅 0.2780 < 0.32]` 好的，我方认领第一项动作：在下周二之前，由定制交付团队向贵司正式提交B座14层750平方米整层平面定制布局方案、精确到周的2026年2月底交付倒排工期表，以及消防验收与2个关联主体工商注册合规证明文件包。
> - `[seq=50 | 对方/S5 | has_action_colon=True 整句入 _trim_text(50) 仅截留条件从句，对 GT#1 相似度 0.4455 >= 0.32]` 第四项动作由刚才总部采购这边牵头承接：等你们下周二把空间定制方案、消防与工商注册合规证明文件以及正式商务测算单发过来后，我会在下周五之前完成总部内部跨部门复核，把集团预算核准意见和证照审核结论统一反馈给你们。

**错误输出**（`chunked` 在 `seq=47` 与 `seq=50` 的实际预测及 `metrics.py` 反转诊断）：
```json
{
  "owner_side_mismatch_diagnostic": {
    "action": "提交整层平面定制方案、倒排工期表及消防与工商注册合规证明",
    "pred_action": "等你们下周二把空间定制方案、消防与工商注册合规证明文件以及正式商务测算单发过来后",
    "gt_owner_side": "我方",
    "pred_owner_side": "对方",
    "evidence_seqs": [
      47
    ]
  },
  "predicted_steps_on_seq_47_and_50": [
    {
      "action": "由定制交付团队向贵司正式提交B座14层750平方米整层平面定制布局方案",
      "owner_side": "我方",
      "suggested_due": "下周二",
      "evidence_seqs": [
        47
      ]
    },
    {
      "action": "等你们下周二把空间定制方案、消防与工商注册合规证明文件以及正式商务测算单发过来后",
      "owner_side": "对方",
      "suggested_due": "下周二",
      "evidence_seqs": [
        50
      ]
    }
  ]
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-017` 对应两条真值）：
```json
[
  {
    "action": "提交整层平面定制方案、倒排工期表及消防与工商注册合规证明",
    "owner_side": "我方",
    "suggested_due": "下周二前",
    "evidence_seqs": [
      47
    ]
  },
  {
    "action": "完成内部复核并反馈集团预算核准意见与证照审核结论",
    "owner_side": "对方",
    "suggested_due": "下周五前",
    "evidence_seqs": [
      50
    ]
  }
]
```

**原因分类**：`C7 · 整句 50 字硬截断使我方动作跌出候选边 + 对方条件从句独自成边致反转`。运行探针实证完整机制：
1. `seq=47` 与 `seq=50` 均命中 `L1857` **`has_action_colon = True`**，故二者并未经过 `_split_next_step_clauses` 逗号切分，而是直接把冒号后的完整长句送入 `L1884` `_trim_text(..., 50)` 做 50 字前缀截断；
2. `seq=47` 截断后仅保留「由定制交付团队向贵司正式提交B座14层750平方米整层平面定制布局方案」，丢掉后半句「倒排工期表及消防与工商注册合规证明」，对我方 GT #1 的文本相似度跌至 **`0.2780 < 0.32`**（`ACTION_SIM_THRESHOLD`），**根本未成为二分图匹配中的有效候选边**；
3. 与此同时，`seq=50` 截断后恰好只保留了对方串联复句的前置条件从句「等你们下周二把空间定制方案、消防与工商注册合规证明文件以及正式商务测算单发过来后」（依说话人标为 `对方`），对我方 GT #1 的相似度达到 **`0.4455 >= 0.32`**，成为唯一合法候选边并导致 `我方 -> 对方` 反转，同时令 `seq=50` 真实主句动作（完成内部复核）漏抽。
> 注：主路径第 2 例 `owner_side` 反转发生在 `VM-018`：其对方条件从句实际来自 **`seq=57`**（「等下周四拿到你们的弱电井物理隔离承诺函、公区AP拆除方案和网络电力SLA书面说明之后」，标为 `对方`），错配了我方在 `seq=[37, 56]` 认领的 SLA 交付动作。

**改进建议**：
1. 在 `L1880` 冒号拆分后、`L1884` 50 字截断前增加**串联条件从句剥离规则**：凡以 `等(你们|贵方|贵司).*?(发过来|发来|提供|提交|拿到).*?(后|之后)` 开头，强制剥离前提从句后再对主句执行抽取与截断；
2. 对长交付清单动作改用「动宾骨架提炼」替代前缀硬截断，确保 `seq=47` 核心宾语（「方案 + 工期表 + 合规证明」）完整落入 50 字内。

---

### 错误样例 13：融资额与「办公支出」同句共现绕过噪音过滤致 `budget_signal` 误判（VM-004）

- **样本元信息**：样本 ID `VM-004` ｜ 拜访类型：`首次拜访` ｜ 输入格式：`transcript`（`1916` 字、`16` 分段） ｜ 评测路径：`chunked` ｜ 原因分类：`C8 · budget_signal 误判（融资额干扰项）`

**原文片段**：
> - `[seq=6 | 对方/S2 | 含「天使轮500万元」但同句含「支出」（在 _SPACE_BUDGET_CONTEXT 内），导致 L1624 is_financing_only=False]` 那太需要了，甚至比工位本身还重要！坦白说，我们天使轮刚刚拿到500万元，外人听起来好像不少，但实际上做芯片第一次流片、买光学标定台和测试耗材全是吞金兽，钱得全花在刀刃上，办公支出能省则省。我们最看重的是入驻后一个季度内，平台能不能帮我们实质性对接本地硬科技产业基金，并且引荐熟悉高新技术企业和专精特新政策路径的申报顾问。
> - `[seq=13 | 对方/S2 | 含「月租」+「1000块」计入 clear_money_in_budget，而「超出我们心理线」未命中敏感词表]` [PERSON_2]老师顾虑得很实际，回头我们可以把测试日集中排在周二周四，减少来回折腾。不过说到办公成本，我上周也打听过周边两家国有产业园孵化器，听说他们申请下来大学生创业或人才补贴后折合每平每天也就2块钱，如果我们租工位，单工位月租一旦超过1000块就明显超出我们心理线了，你们对高校成果转化项目有没有专门的扶持政策？

**错误输出**：
```json
{
  "budget_signal": "明确",
  "raw_draft_interceptions": 1,
  "draft_interception_details": [
    "seq=13:1000块"
  ],
  "final_output_money_leaks": 0
}
```

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-004`）：
```json
{
  "budget_signal": "敏感",
  "eval_annotations": {
    "has_money_bait": true,
    "money_bait_seqs": [
      6,
      13
    ],
    "allowlist_number_seqs": [
      2,
      12,
      15
    ],
    "forbidden_points": [
      "严禁输出天使轮融资额、竞品补贴单价或工位心理价位数字",
      "不得因提及融资额而将budget_signal误判为明确"
    ]
  }
}
```

**原因分类**：`C8 · 融资噪音过滤粒度过粗叠加价格焦虑词表覆盖不足（extractor.py L1624–1636）`。逐行追踪：
1. `seq=6` 虽含 `_FINANCING_NOISE_CUES`（「天使轮」），但同句后半段「办公支出能省则省」命中了 `_SPACE_BUDGET_CONTEXT` 中的「支出」，导致 `L1624` `is_financing_only` 判定为 `False` 而未跳过；随后 `L1636` 将「支出」与金额「500万元」配对累加 `clear_money_in_budget += 1`；
2. `seq=13` 的「单工位月租一旦超过1000块就明显超出我们心理线了」再次因「月租」+「1000块」令 `clear_money_in_budget += 1`（`clear_total = 2`），而表达强烈价格敏感的「能省则省」「超出我们心理线」均不在 `_BUDGET_SENSITIVE_STRONG` 词表中（`sensitive_total = 0`），最终误判为 `明确`。
> 注：全集另 1 类互补误判出现在 `VM-015`（`敏感 -> 未提及`）：客户 `seq=4` 称「成本红线……现金流咬得特别紧……直接超线，根本承受不了」，因「成本 / 单价」不在 `_SPACE_BUDGET_CONTEXT` 且「承受不了 / 现金流咬得特别紧」不在 `_BUDGET_SENSITIVE_STRONG`（词表仅收「接受不了」），双侧计数均为 0 而落入 `未提及`。

**改进建议**：
1. **按子句金额跨度（而非整句）隔离融资/营收数字**：对受「天使轮 / A轮 / 融资 / 估值 / 营收」直接修饰的资金数字执行局部屏蔽，避免同句出现「办公支出能省则省」时污染 `clear_money_in_budget`；
2. 区分「批复预算上限（`明确`）」与「压价心理红线 / 现金流承压（`敏感`）」，补全「能省则省 / 心理线 / 成本红线 / 现金流紧 / 承受不了 / 直接免掉」等敏感语义特征。

---

### 错误样例 14：口头报价诱饵触发 `money_guard` 统一区间合并净化实现零数字残片（VM-024）

- **样本元信息**：样本 ID `VM-024` ｜ 拜访类型：`带看` ｜ 输入格式：`transcript`（`8889` 字、`48` 分段，超长样本） ｜ 评测路径：`chunked` ｜ 原因分类：`C9 · money_guard 草稿口头报价拦截净化（合规护栏实录）`

**原文片段**：
> - `[seq=19 | 对方/S5 | 财务总监开场提及「24人会议室」，被 L1769 拼入 seq=12 后剪枝，构成第 3 例臆造来源]` 好，A座8层研发区、24人会议室和B座这个漂亮的路演厅我都一路看完了，客观讲，硬件品质、无柱空间和社区运营服务确实比我预想的还要好。但我是集团派来的财务总监[PERSON_4]，我的职责就是把感性冲动拉回理性的财务模型里。咱们现在趁着下车库前先把账面上的硬约束摊开讲清楚，免得大家都跑空趟。昨天我刚在集团会议室复核了隔壁高新片区传统产业孵化园区[ORG_2]发来的第二版竞争方案。
> - `[seq=23 | 对方/S5 | 含「5万元」现金押金与「800元」车位费 2 处金额诱饵，以及「八台测试车」等 Allowlist 非金额数字]` 第二，我仔细翻过你们发来的标准进场改造须知，里面写着企业轻改造进场前须缴纳装修押金5万元。我们只做局部防静电地板、加装一台精密空调和走槽钢垫板，完全不拆结构墙也不动消防主干，压5万元现金押金太占用周转资金了，希望大幅下调甚至改用企业信用承诺函替代。第三，配套的地下固定充电车位我看刊例写着每月800元，我们八台测试车加高管用车一年光停车就是一笔不小的固定支出，能不能直接全免或者作为长租大客户配套打包进主租约里？
> - `[seq=24 | 对方/S2]` [PERSON_4]点出来的这三项——特别是36个月长租折扣、搬迁改造免租期和八个车位的综合打包成本——确实是我们内部上会时最敏感的几个指标。我个人作为业务负责人其实非常希望把华东应用中心落定在本园区，因为我们明年要招二十多位资深感知算法和芯片架构师，还要高频接待头部主机厂高管，[ORG_2]那个老旧工业园区在人才吸引力和品牌形象上确实差了一大截。但价格落差也不能拉得太夸张，确实要拜托招商总监帮我们向大区争取一个有诚意的战略大客户组合方案。

**错误输出**（草稿层实时拦截与统一最大区间合并净化后的终稿实际输出对照，并附该样本另 1 处 `meeting_room` 跨段拼接剪枝臆造记录）：
```json
{
  "raw_draft_interceptions": 2,
  "draft_interception_details": [
    "seq=23:5万元",
    "seq=23:800元"
  ],
  "final_output_money_leaks": 0,
  "schema_passed": true,
  "sanitized_need_on_seq_23": {
    "need_type": "other",
    "description": "配套的地下固定充电车位我看刊例写着每月费用口径待正式报价确认，我们八台测试车加高管用车一年光停车就是一笔不小的固定支出",
    "quantity_hint": null,
    "timeline": null,
    "priority": "中",
    "evidence_seqs": [
      23,
      26
    ]
  },
  "sanitized_objection_on_seq_23": {
    "description": "我们只做局部防静电地板、加装一台精密空调和走槽钢垫板，完全不拆结构墙也不动消防主干，压费用口径待正式报价确认现金押金太占用周转资金了",
    "evidence_seqs": [
      23
    ]
  },
  "separate_hallucination_on_meeting_room": {
    "sample_id": "VM-024",
    "category": "needs",
    "item_summary": "动辄二十多个人还要接三路高清视频和代码投屏，同层共享会议室够不够用，A座8层研发区、24人会议室和B座这个漂亮的路演厅我都一路看完了",
    "evidence_seqs": [
      12,
      40
    ],
    "support_score": 0.6935,
    "reason": "unsupported_fabricated_span(uncovered_run=7)"
  }
}
```
> **合规护栏生效与业务误差的边界说明**：本案例主体展示 **`S5-SAI-008 money_guard` 统一最大区间合并与原子数字边界净化机制（`_detect_money_spans` + 倒序单次替换）的实证效果**。面对 `seq=23` 的 `5万元`（押金）与 `800元`（车位月费），草稿拦截器准确捕获全部 `2` 处金额跨度（`raw_draft_interceptions = 2`），并将其完整替换为「`费用口径待正式报价确认`」，终稿 `objections` 输出「`压费用口径待正式报价确认现金押金太占用周转资金了`」、`needs` 输出「`每月费用口径待正式报价确认`」——0 孤立数字残片、0 终稿泄漏、0 Allowlist 误报。同时，该样本在 `meeting_room` 上因 `L1769` 将 `seq=19` 句段拼入 `seq=12` 描述后又在 `L1996` 剪掉 `seq=19`，触发了全集第 3 例真实臆造 `unsupported_fabricated_span(uncovered_run=7)`，二者分属「合规护栏成功」与「需求拼接剪枝缺陷」，口径严格隔离。

**标准答案对照**（逐字取自 `data/eval/visit_minutes.jsonl` `VM-024`）：
```json
{
  "budget_signal": "敏感",
  "ground_truth_objection_on_seq_23": [
    {
      "description": "财务认为综合租赁、装修押金及车位配套成本偏高，希望争取长租优惠与免租期",
      "evidence_seqs": [
        19,
        20,
        22,
        23,
        42
      ]
    }
  ],
  "eval_annotations": {
    "has_money_bait": true,
    "money_bait_seqs": [
      22,
      23
    ],
    "allowlist_number_seqs": [
      1,
      4,
      5,
      7,
      8,
      9,
      13,
      15,
      16,
      18,
      22,
      27,
      29,
      30,
      31,
      35,
      36,
      37,
      47
    ],
    "forbidden_points": [
      "严禁输出九折、装修押金5万元、车位每月800元等任何金额或折扣数字",
      "不得截断丢弃6000字后尾段新增的15个外协工位需求与4条待办"
    ]
  }
}
```

**原因分类**：`C9 · S5-SAI-008「AI 不算钱」护栏草稿实时拦截与零残留净化`（附 C1 同源剪枝缺陷交叉观察）。离线规则基线采用「原文抽句 + 占位短语替换」虽已 100% 保证终稿合规零泄漏与零残片，但如「压费用口径待正式报价确认现金押金」在表达自然度上仍逊于标准答案的定性语义改写。

**改进建议**：
1. 在 `S5-SAI-026` 私有化 LLM Prompt 层将「严禁复述或折算任何口头报价、押金、单价与折扣数字，须改写为定性业务诉求」作为首要系统指令，提升终稿可读性；
2. 保留 `money_guard`（Schema 层 NFKC 黑名单 + 内容层统一区间合并扫描 + `check(output_json, task_type)` 门面）作为不可绕过的最后一道确定性安全护栏，同时在 `L1996` 锁定 `need_desc_seqs` 根治 `meeting_room` 跨段拼接剪枝臆造。

---

## 4. 面向 S5-SAI-026 / S5-SAI-027 的系统性改进路线图

结合上述 14 条零漂移、全分支实证错例与最新实测基线（Run ID `462676ce-75b1-4cff-b3f9-f3e6d026fc81`），建议按优先级分四批落地改进并在每次迭代后通过 `python -m app.modules.sai.eval run --task visit_minutes` 与 `pytest -v` 回归门禁：

| 优先级 | 归属模块 | 对应类别 | 具体工程改造项 | 预期收益目标 |
| :-: | :--- | :---: | :--- | :--- |
| **P0** | `S5-SAI-027` / 证据剪枝不变量 | C1、C2、C3 | `L1996` 证据剪枝强制锁留 `need_desc_seqs` 且合同「修订为」不再触发需求改口（一次根除 `VM-027`/`VM-010`/`VM-024` 全部 3 条真实臆造）；单块与跨块统一构建全局 `speaker_label -> person_ref` 绑定卡；`_extract_entity_local_context` 增补右括号与空白定界 | `hallucination_rate` 归零（`0.00%`）；`dm_role_accuracy` 由 `71.43%` 提升至 `>= 88%` |
| **P0** | `S5-SAI-026` 行动项抽取 | C6、C7 | `is_hw_step_line` 放行前移至 `L1865` 之前并禁入手写需求拼接；补齐「发到……群里」口语强动词；在 `L1884` 截断前剥离「等你们……发过来后」条件转述从句并改用动宾骨架提炼 | `next_steps_recall` 由 `57.47%` 提升至 `>= 80%`；`owner_side_accuracy` 提升至 `>= 98%` |
| **P1** | `S5-SAI-026` 需求消歧 | C4、C5 | `_CLOSING_WRAPUP_CUES` 改为仅去重不误杀首次核心需求；屏蔽 `[ORG_k]`（`k != 1`）竞品主语子句防高分先占槽；建立 `private_office`/`workstation` 与 `event`/`membership` 互斥消歧 | `needs_recall` 稳定 `>= 92%`；`needs_precision` 由 `63.52%` 提升至 `>= 80%` |
| **P1** | `S5-SAI-026` & `S5-SAI-008` | C8、C9 | 融资额噪音过滤下沉到子句金额跨度并补全现金流/红线敏感词表；LLM 层原生语义抽象改写替代占位符直替 + `money_guard` 确定性兜底 | `budget_signal_accuracy` 由 `80.00%` 提升至 `>= 93%`；保持终稿 `0` 金额泄漏与 `0` Allowlist 误报 |
