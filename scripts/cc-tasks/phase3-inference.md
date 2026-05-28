# Phase 3 — 推理 + RAG 管线集成

> 本阶段目标：构建完整推理管线（RAG 检索 → LLM 生成 → 法条引用校验）
> 预计耗时：3-5 天
> 前置依赖：Phase 2 完成（GGUF 模型就绪）
> 完成标准：端到端管线可运行，能正确回答劳动法问题

---

## 任务 3.1：编写 RAG 检索模块

创建 `D:\llm-demo\scripts\rag_retriever.py`：

```python
"""
RAG 检索模块
功能：用户问题 → embedding → ChromaDB 检索 Top-K 法条
"""
import chromadb
from sentence_transformers import SentenceTransformer


class LawRetriever:
    def __init__(self, chroma_path="D:/llm-demo/data/chroma_db",
                 model_path="F:/llm-models/bge-small-zh-v1.5"):
        self.model = SentenceTransformer(model_path)
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_collection("labor_law")

    def retrieve(self, query, top_k=5):
        """检索相关法条"""
        query_emb = self.model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
        )
        documents = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]

        # 过滤低相关结果（距离阈值）
        filtered = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            if dist < 1.0:  # cosine 距离 < 1 表示有一定相关性
                filtered.append({
                    "article": meta['article'],
                    "content": doc,
                    "chapter": meta['chapter'],
                    "distance": round(dist, 4)
                })

        return filtered


# 测试
if __name__ == "__main__":
    retriever = LawRetriever()
    test_queries = [
        "试用期最长多久",
        "公司裁员怎么补偿",
        "竞业限制有补偿吗",
        "社保怎么交",  # 应该检索不到相关法条
    ]
    for q in test_queries:
        results = retriever.retrieve(q)
        print(f"\n查询: {q}")
        print(f"命中 {len(results)} 条法条:")
        for r in results:
            print(f"  [{r['article']}] {r['content'][:60]}... (dist={r['distance']})")
        if len(results) == 0:
            print("  (未检索到相关法条)")
```

## 任务 3.2：编写 Prompt 模板

创建 `D:\llm-demo\scripts\prompt_template.py`：

```python
"""
Prompt 模板：system + 检索结果 + 用户问题
"""

SYSTEM_PROMPT = """你是一位劳动法专家，精通《中华人民共和国劳动合同法》及相关司法解释。
你的回答必须严格遵守以下原则：

1. **有据可查**：每条回答必须引用具体的法条编号，格式为【引用】劳动合同法 第XX条
2. **不编造**：如果检索到的法条不足以回答问题，明确告知"根据现有法条无法完整回答"
3. **不超范围**：如果问题超出《劳动合同法》范围，礼貌告知无法回答
4. **语言简洁**：直接给出答案，不需要开场白和结束语

以下是本次检索到的相关法条，请基于这些法条回答："""


def build_prompt(query, retrieved_articles):
    """
    构建完整的 prompt
    """
    # 构建法条上下文
    context = ""
    for i, art in enumerate(retrieved_articles, 1):
        context += f"\n【法条 {i}】{art['article']}: {art['content']}"

    if not context:
        context = "\n（未检索到直接相关的法条）"

    prompt = f"""<|im_start|>system
{SYSTEM_PROMPT}{context}
<|im_end|>
<|im_start|>user
{query}
<|im_end|>
<|im_start|>assistant"""

    return prompt
```

## 任务 3.3：实现法条引用校验模块（第三道防线）

创建 `D:\llm-demo\scripts\citation_validator.py`：

```python
"""
法条引用校验器（第三道防线）
功能：从模型输出中提取法条编号，与法条库比对，不匹配则拒答
"""
import re
import json


class CitationValidator:
    def __init__(self, law_db_path="D:/llm-demo/data/raw/劳动合同法.jsonl"):
        # 加载合法法条编号集合
        self.valid_articles = set()
        self.article_map = {}  # article_num -> content

        with open(law_db_path, 'r', encoding='utf-8') as f:
            for line in f:
                law = json.loads(line)
                art = law['article']
                self.valid_articles.add(art)
                self.article_map[art] = law['content']

    def extract_citations(self, text):
        """从文本中提取法条引用"""
        # 匹配 "第X条" 模式（支持中文数字和阿拉伯数字）
        pattern = r'第[\u4e00-\u9fff\d]+条'
        citations = re.findall(pattern, text)
        return citations

    def validate(self, text):
        """
        校验引用
        返回: (is_valid, invalid_citations, validated_text)
        """
        citations = self.extract_citations(text)
        invalid = [c for c in citations if c not in self.valid_articles]

        if invalid:
            # 有不合法引用 → 生成安全回应
            safe_response = (
                "我的回答中引用了以下法条编号，但系统校验发现它们不在我的法条库中："
                f"{'、'.join(invalid)}。\n\n"
                "请核实法条编号的准确性。以下是原始回答供参考：\n\n"
                f"{text}"
            )
            return False, invalid, safe_response

        return True, [], text


# 测试
if __name__ == "__main__":
    validator = CitationValidator()

    # 测试1：合法引用
    text1 = "根据《劳动合同法》第十九条规定，试用期不得超过六个月。【引用】劳动合同法 第十九条"
    valid, invalid, result = validator.validate(text1)
    print(f"测试1 - 合法引用: {'✅ 通过' if valid else '❌ 失败'}")
    if invalid:
        print(f"  不合法引用: {invalid}")

    # 测试2：编造的法条编号
    text2 = "根据《劳动合同法》第999条规定..."
    valid, invalid, result = validator.validate(text2)
    print(f"\n测试2 - 编造法条: {'❌ 应拦截' if not valid else '⚠️ 未拦截'}")
    print(f"  不合法引用: {invalid}")
```

## 任务 3.4：编写完整推理管线

创建 `D:\llm-demo\scripts\pipeline.py`：

```python
"""
完整推理管线：RAG 检索 → LLM 生成 → 法条引用校验
"""
from rag_retriever import LawRetriever
from prompt_template import build_prompt
from citation_validator import CitationValidator
from llama_cpp import Llama


class LaborLawPipeline:
    def __init__(self):
        print("正在初始化推理管线...")
        self.retriever = LawRetriever()
        self.validator = CitationValidator()

        gguf_path = "D:/llm-demo/gguf-models/unsloth.Q4_K_M.gguf"
        self.llm = Llama(
            model_path=gguf_path,
            n_ctx=2048,
            n_threads=8,
            n_gpu_layers=-1,
            verbose=False,
        )
        print("管线初始化完成！")

    def answer(self, query, top_k=5, show_retrieved=False):
        """端到端回答"""
        # 步骤1：RAG 检索
        retrieved = self.retriever.retrieve(query, top_k=top_k)

        # 步骤2：构建 Prompt
        prompt = build_prompt(query, retrieved)

        # 步骤3：LLM 生成
        output = self.llm(
            prompt,
            max_tokens=512,
            temperature=0.7,
            top_p=0.9,
            stop=["<|im_end|>"],
        )
        response = output['choices'][0]['text'].strip()

        # 步骤4：法条引用校验
        valid, invalid, validated_response = self.validator.validate(response)

        # 返回结果
        result = {
            "query": query,
            "response": validated_response,
            "citation_valid": valid,
            "invalid_citations": invalid if not valid else [],
            "retrieved_articles": [
                {"article": r['article'], "content": r['content'][:80]}
                for r in retrieved
            ] if show_retrieved else [],
        }
        return result


# 测试
if __name__ == "__main__":
    pipeline = LaborLawPipeline()

    test_questions = [
        "试用期最长多久？",
        "公司裁员怎么补偿？",
        "竞业限制有补偿金吗？",
        "社保怎么交？",  # 超出范围
    ]

    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"问题: {q}")
        result = pipeline.answer(q, show_retrieved=True)
        print(f"回答: {result['response'][:200]}")
        print(f"引用校验: {'✅ 通过' if result['citation_valid'] else '⚠️ 拦截'}")
        if result['retrieved_articles']:
            print(f"检索法条: {[a['article'] for a in result['retrieved_articles']]}")
```

## 任务 3.5：端到端测试

```powershell
conda activate D:\llm-demo\conda-env
python D:\llm-demo\scripts\pipeline.py
```

测试覆盖：
- 核心场景（试用期、解除、补偿、竞业限制）
- 边界场景（模糊问题、跨领域问题、空问题）
- 超长输入
- 批量连续问答

## 任务 3.6：性能优化

```python
# D:\llm-demo\scripts\benchmark.py
"""
推理管线性能基准测试
"""
from pipeline import LaborLawPipeline
import time

pipeline = LaborLawPipeline()
test_questions = ["试用期最长多久？"] * 20

# 测试延迟
times = []
for q in test_questions:
    start = time.time()
    pipeline.answer(q)
    elapsed = time.time() - start
    times.append(elapsed)

print(f"平均延迟: {sum(times)/len(times):.2f}s")
print(f"最大延迟: {max(times):.2f}s")
print(f"最小延迟: {min(times):.2f}s")
```

## 任务 3.7：更新 PROGRESS.md

---

## 验证清单

- [ ] RAG 检索模块测试通过，能正确检索到相关法条
- [ ] Prompt 模板设计合理，模型能基于检索结果回答
- [ ] 法条引用校验器正常工作（合法通过、编造拦截）
- [ ] 完整管线端到端测试通过
- [ ] 跨领域问题正确拒答
- [ ] 平均延迟可接受（< 10s）
- [ ] PROGRESS.md 已更新
