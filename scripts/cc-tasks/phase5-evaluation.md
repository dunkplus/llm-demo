# Phase 5 — 评估与报告

> 本阶段目标：用数据证明项目效果，生成对比报告
> 预计耗时：2-3 天
> 前置依赖：Phase 3 完成（完整管线就绪）
> 完成标准：Base vs SFT vs SFT+RAG 三版对比数据出炉

---

## 任务 5.1：准备评估测试集

创建 `D:\llm-demo\scripts\build_eval_set.py`：

```python
"""
从测试集中抽取评估样本，添加人工评判标注字段
输出：D:\llm-demo\datasets\eval_set.jsonl
"""
import json
import random

TEST_SET_PATH = "D:/llm-demo/datasets/test.jsonl"
EVAL_SET_PATH = "D:/llm-demo/datasets/eval_set.jsonl"

samples = []
with open(TEST_SET_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        samples.append(json.loads(line))

# 按场景分层抽样
scenarios = {
    "合同签订": [],
    "合同解除": [],
    "经济补偿": [],
    "竞业限制": [],
    "拒答": [],
}

for s in samples:
    # 判断场景逻辑——根据 input 中的关键词归类
    input_text = s['input']
    if "超出" in s['output'] or "范围" in s['output']:
        scenarios["拒答"].append(s)
    elif "补偿" in input_text or "赔偿" in input_text or "N+" in input_text:
        scenarios["经济补偿"].append(s)
    elif "解除" in input_text or "辞退" in input_text or "裁员" in input_text:
        scenarios["合同解除"].append(s)
    elif "竞业" in input_text:
        scenarios["竞业限制"].append(s)
    else:
        scenarios["合同签订"].append(s)

# 每个场景抽 10 条
eval_samples = []
for scenario, items in scenarios.items():
    sampled = random.sample(items, min(10, len(items)))
    for item in sampled:
        item['scenario'] = scenario
        item['category'] = scenario
        eval_samples.append(item)

# 写出
with open(EVAL_SET_PATH, 'w', encoding='utf-8') as f:
    for s in eval_samples:
        f.write(json.dumps(s, ensure_ascii=False) + '\n')

print(f"评估集构建完成：共 {len(eval_samples)} 条")
for name, items in scenarios.items():
    print(f"  {name}: {len(items)} 条 → 抽取 {min(10, len(items))} 条")
```

## 任务 5.2：运行三版对比评估

创建 `D:\llm-demo\scripts\evaluate.py`：

```python
"""
三版模型对比评估
Base 模型（原始） vs SFT 模型（仅微调） vs SFT+RAG（完整管线）

评估指标：
1. 法条引用正确率
2. 幻觉率
3. 拒答准确率
4. 回答质量（人工评分 1-5）
"""
import json
import re

# 解析法条引用
def count_citations(text):
    return len(re.findall(r'第[\u4e00-\u9fff\d]+条', text))

# 检测是否为拒答
def is_refusal(text):
    refusal_keywords = ["无法回答", "超出", "范围", "建议咨询", "专业律师",
                        "不构成法律建议", "无法提供", "抱歉"]
    return any(kw in text for kw in refusal_keywords)

# 评估集
eval_set = []
with open('D:/llm-demo/datasets/eval_set.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        eval_set.append(json.loads(line))

# 评估报告输出
report = {
    "total_samples": len(eval_set),
    "scenarios": {},
    "summary": {}
}

for s in eval_set:
    scenario = s['scenario']
    if scenario not in report['scenarios']:
        report['scenarios'][scenario] = {"count": 0}
    report['scenarios'][scenario]["count"] += 1

    # 预期行为
    should_refuse = (scenario == "拒答")
    expected_articles = re.findall(r'第[\u4e00-\u9fff\d]+条', s['output'])

    report['scenarios'][scenario].setdefault("expected_refusal", 0)
    if should_refuse:
        report['scenarios'][scenario]["expected_refusal"] += 1

print(f"评估集共 {len(eval_set)} 条，{len(report['scenarios'])} 个场景")
for name, data in report['scenarios'].items():
    print(f"  {name}: {data['count']} 条")

# 注意：实际评估需要人工判断模型回答质量
# 建议将三版模型的回答保存为 CSV 表格，逐条人工打分
print("\n\n请逐条评估模型回答质量，建议评分表格式：")
print("idx | question | expected(预期回答) | base(原始模型) | sft(微调后) | sft+rag(完整管线) | 评分base | 评分sft | 评分sft+rag | 备注")
```

## 任务 5.3：生成评估报告

创建 `D:\llm-demo\scripts\gen_report.py`：

```python
"""
生成评估报告 Markdown
"""
import json

# 假设评估完成后的人工评分数据
# 这里生成报告模板
report_md = """# 劳动法高精度 LLM — 评估报告

> 日期: 2026-06-XX
> 评估方法: 人工评判测试集（{total_samples} 条，{scenarios} 个场景）

---

## 一、对比概览

| 指标 | Base（原始模型） | SFT（仅微调） | SFT+RAG（完整管线） |
|------|:---:|:---:|:---:|
| 法条引用正确率 | - % | - % | - % |
| 幻觉率 | - % | - % | - % |
| 拒答准确率 | - % | - % | - % |
| 平均评分（1-5） | - | - | - |

## 二、各场景表现

| 场景 | Base | SFT | SFT+RAG | 最佳 |
|------|:---:|:---:|:---:|:---:|
| 合同签订 | - | - | - | - |
| 合同解除 | - | - | - | - |
| 经济补偿 | - | - | - | - |
| 竞业限制 | - | - | - | - |
| 拒答 | - | - | - | - |

## 三、关键发现

1. ...
2. ...
3. ...

## 四、局限性

1. ...
2. ...

## 五、改进建议

1. ...
2. ...
"""

with open('D:/llm-demo/docs/评估报告.md', 'w', encoding='utf-8') as f:
    f.write(report_md)
print("评估报告模板已生成，请人工填写评分数据后完善。")
```

## 任务 5.4：手动完成评估

1. 使用三版模型分别回答评估集中的问题
2. 逐条对比，记录每条的评分和错误类型
3. 填写评估报告中的评分数据
4. 截图保存效果对比（用于 README）

## 任务 5.5：更新 PROGRESS.md

---

## 验证清单

- [ ] 评估测试集准备完成（含多场景抽样）
- [ ] 三版对比数据采集完成
- [ ] 评估报告生成（含关键指标和发现）
- [ ] 幻觉率数据可用作面试展示
- [ ] PROGRESS.md 已更新
