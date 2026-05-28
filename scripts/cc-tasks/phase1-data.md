# Phase 1 — 数据采集与数据集构建

> 本阶段目标：从官方渠道爬取劳动法数据，构建 RAG 文档库和 SFT 训练集
> 预计耗时：3-5 天
> 前置依赖：Phase 0 完成（conda 环境 + 模型下载）
> 完成标准：法条数据入库 + SFT 数据集就绪

---

## 任务 1.1：爬取劳动合同法全文

数据来源：**国家法律法规数据库** (flk.npc.gov.cn)

请创建爬虫脚本 `D:\llm-demo\scripts\crawl_law.py`，实现：

1. 从国家法律法规数据库搜索并获取《中华人民共和国劳动合同法》全文
2. 提取 98 条法律条文，每条保存为结构化格式
3. 包含：法条编号、法条正文、章节标题

```python
# D:\llm-demo\scripts\crawl_law.py 骨架
"""
爬取劳动合同法全文
目标来源：flk.npc.gov.cn 或中国政府网
输出：D:\llm-demo\data\raw\劳动合同法.jsonl
"""
import json
import requests
from bs4 import BeautifulSoup

# TODO: 实现爬虫逻辑
# 提示：可以先手动下载劳动合同法 PDF/HTML 作为 fallback
# 或者从 https://flk.npc.gov.cn 搜索"劳动合同法"

# 输出格式（每行一条法条）：
# {"id": 1, "chapter": "第一章 总则", "article": "第一条", "content": "为了完善劳动合同制度...", "keywords": ["立法目的"]}
```

输出格式要求：
```jsonl
{"id": 1, "chapter": "第一章 总则", "article": "第一条", "content": "为了完善劳动合同制度，明确劳动合同双方当事人的权利和义务，保护劳动者的合法权益，构建和发展和谐稳定的劳动关系，制定本法。", "keywords": ["立法目的"]}
{"id": 2, "chapter": "第一章 总则", "article": "第二条", "content": "中华人民共和国境内的企业、个体经济组织、民办非企业单位等组织（以下称用人单位）与劳动者建立劳动关系，订立、履行、变更、解除或者终止劳动合同，适用本法。", "keywords": ["适用范围"]}
# ... 共 98 条
```

**如果爬虫因反爬限制无法工作，请直接手动整理法条文本**存入 `data/raw/劳动合同法_全文.md`，然后写一个解析脚本将其转为 JSONL。

## 任务 1.2：爬取司法解释

同样从官方渠道获取《最高人民法院关于审理劳动争议案件适用法律问题的解释（一）》~（四）。

输出到：`D:\llm-demo\data\raw\司法解释.jsonl`

格式同上，注意每条标注司法解释编号。

## 任务 1.3：整理指导案例

从裁判文书网或最高法网站收集劳动争议类指导案例（约 30-50 个）。

输出到：`D:\llm-demo\data\cases\指导案例.jsonl`

格式：
```jsonl
{"id": "指导案例XX号", "title": "...", "issue": "争议焦点", "ruling": "裁判结果", "reasoning": "裁判理由", "related_articles": ["第XX条"]}
```

## 任务 1.4：构建 RAG 文档库

创建脚本 `D:\llm-demo\scripts\build_rag_db.py`：

```python
"""
将法条数据分块并存入 ChromaDB
"""
import json
from sentence_transformers import SentenceTransformer
import chromadb

# 1. 加载 embedding 模型
model = SentenceTransformer('F:/llm-models/bge-small-zh-v1.5')

# 2. 读取法条数据
laws = []
with open('D:/llm-demo/data/raw/劳动合同法.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        laws.append(json.loads(line))

# 3. 创建 ChromaDB 持久化存储
chroma_client = chromadb.PersistentClient(path='D:/llm-demo/data/chroma_db')
collection = chroma_client.get_or_create_collection(
    name="labor_law",
    metadata={"hnsw:space": "cosine"}
)

# 4. 每条文法作为一个文档块，元数据包含章节、法条编号、关键词
articles = [law['article'] for law in laws]
contents = [law['content'] for law in laws]
metadatas = [{
    "article": law['article'],
    "chapter": law['chapter'],
    "keywords": ",".join(law.get('keywords', []))
} for law in laws]
ids = [f"art_{law['id']}" for law in laws]

# 5. 生成 embedding 并存入
embeddings = model.encode(contents, show_progress_bar=True).tolist()
collection.add(
    embeddings=embeddings,
    documents=contents,
    metadatas=metadatas,
    ids=ids
)

print(f"RAG 知识库构建完成！共 {len(laws)} 条法条")

# 6. 测试检索
test_query = "试用期最长多久"
query_emb = model.encode(test_query).tolist()
results = collection.query(query_embeddings=query_emb, n_results=3)
print(f"\n查询: {test_query}")
print(f"命中: {results['metadatas'][0]}")
```

## 任务 1.5：构建 SFT 微调数据集

创建脚本 `D:\llm-demo\scripts\build_sft_dataset.py`：

请按以下步骤生成 SFT 训练数据：

### 1.5.1 设计对话模板格式

使用 Qwen 的 chatml 格式，每条数据包含 instruction + input + output：

```json
{
  "instruction": "你是一位劳动法专家。请根据《劳动合同法》回答以下问题。如果问题超出劳动法范围或无法从法条中找到依据，请明确告知无法回答。",
  "input": "试用期最长可以约定多久？",
  "output": "根据《劳动合同法》第十九条规定，劳动合同期限三个月以上不满一年的，试用期不得超过一个月；劳动合同期限一年以上不满三年的，试用期不得超过二个月；三年以上固定期限和无固定期限的劳动合同，试用期不得超过六个月。\n\n【引用】劳动合同法 第十九条"
}
```

### 1.5.2 覆盖四大场景

| 场景 | 说明 | 最少条数 |
|------|------|---------|
| **合同签订** | 试用期、合同期限、签订条件等 | 100 |
| **合同解除** | 辞职、辞退、裁员、违法解除等 | 150 |
| **经济补偿** | N、N+1、2N 计算、适用条件等 | 100 |
| **竞业限制** | 竞业限制期限、补偿金等 | 50 |
| **其他** | 加班、工资、社会保险相关等 | 100 |

### 1.5.3 构建拒答样本

创建"模型应该拒绝回答"的问题（至少 50 条）：

```json
{
  "instruction": "你是一位劳动法专家。请根据《劳动合同法》回答以下问题。如果问题超出劳动法范围或无法从法条中找到依据，请明确告知无法回答。",
  "input": "社保怎么交？",
  "output": "抱歉，这个问题涉及《社会保险法》而非《劳动合同法》，超出了我的知识范围。我是基于《劳动合同法》回答问题的劳动法助手，建议您咨询专业社保机构或查阅相关法规。"
}
```

拒答场景包括：社保、工伤、个人所得税、婚姻法、刑法、房产问题、医疗纠纷等。

### 1.5.4 输出格式

```python
# 数据集输出路径
# 训练集: D:\llm-demo\datasets\train.jsonl
# 验证集: D:\llm-demo\datasets\val.jsonl
# 测试集: D:\llm-demo\datasets\test.jsonl

# 切分比例 7:1.5:1.5
```

### 1.5.5 数据质量检查

创建 `D:\llm-demo\scripts\check_dataset.py`：

```python
"""
数据集质量检查
"""
import json

# 统计
stats = {"total": 0, "train": 0, "val": 0, "test": 0, "拒答": 0, "法条覆盖": set()}

for split, path in [("train", "D:/llm-demo/datasets/train.jsonl"),
                     ("val", "D:/llm-demo/datasets/val.jsonl"),
                     ("test", "D:/llm-demo/datasets/test.jsonl")]:
    count = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            count += 1
            if "超出" in d['output'] or "范围" in d['output']:
                stats["拒答"] += 1
            # 提取引用的法条编号
            import re
            articles = re.findall(r'第[一二三四五六七八九十百千\d]+条', d['output'])
            stats["法条覆盖"].update(articles)
    stats[split] = count
    stats["total"] += count

print(f"数据集统计:")
print(f"  总条数: {stats['total']}")
print(f"  训练集: {stats['train']}")
print(f"  验证集: {stats['val']}")
print(f"  测试集: {stats['test']}")
print(f"  拒答样本: {stats['拒答']}")
print(f"  覆盖法条: {len(stats['法条覆盖'])} 条")
```

## 任务 1.6：更新 PROGRESS.md

完成后更新 Phase 1 状态。

---

## 验证清单

- [ ] 劳动合同法 98 条爬取完成 → `data/raw/`
- [ ] 司法解释爬取完成 → `data/raw/`
- [ ] 指导案例整理完成 → `data/cases/`
- [ ] RAG 知识库构建成功 → `data/chroma_db/`
- [ ] RAG 检索测试通过（能查到相关法条）
- [ ] SFT 数据集切分为 train/val/test
- [ ] 数据集质量检查通过（法条覆盖 > 80%）
- [ ] PROGRESS.md 已更新
