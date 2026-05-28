# LLM-Demo 项目进度

> 项目: 劳动法高精度 LLM 问答系统 (RAG + QLoRA 微调)
> 基座: Qwen2.5-7B-Instruct
> 硬件: RTX 3060 6GB (Mobile) | CUDA 12.6 | 系统RAM 15.7GB
> 存储: D:\llm-demo\
> 会话日期: 2026-05-28

---

## 当前状态
**▶️ Phase 2 即将启动** — Phase 0 和 Phase 1 基本完成，等待训练前确认硬件就绪

| 阶段 | 任务 | 状态 | 备注 |
|------|------|------|------|
| **Phase 0** | 环境搭建 | ✅ | Python 3.10.20, PyTorch 2.12.0+cu126, CUDA 12.6 |
| **Phase 0** | 依赖安装 | ✅ | transformers 5.9.0, unsloth 2026.5.8, chromadb, gradio, xformers, bitsandbytes, peft, accelerate, datasets, scikit-learn, pdfplumber... |
| **Phase 0** | 模型下载 | ✅ | Qwen2.5-7B-Instruct → F:\llm-models\ (15GB, ModelScope) |
| **Phase 0** | bge-small-zh-v1.5 | ✅ | 已下载到 F:\llm-models\ (91MB)，但因内存不足改用 TF-IDF |
| **Phase 0** | 模型推理验证 | ⚠️ | 系统 RAM 不足 (需 ≥8GB 空闲，当前 ~3GB) |
| **Phase 0** | llama-cpp-python | ⚠️ | Windows 长路径限制，未安装成功 |
| **Phase 1** | 法条采集 | ✅ | 351条 → data/raw/*.jsonl |
| **Phase 1** | 司法解释采集 | ✅ | 旧版一~四 (maxlaw.cn) + 2020一 (hncourt.gov.cn) + 2025二 (court.gov.cn) |
| **Phase 1** | 指导案例采集 | ✅ | 6个典型案例 (court.gov.cn) + 14个指导案例 (PDF解析) |
| **Phase 1** | ChromaDB 知识库 | ✅ | data/chroma_db/ — 371份文档, TF-IDF 5000维 |
| **Phase 1** | SFT 数据集 | ✅ | 567条 QA对, train/val/test = 7:1.5:1.5 → datasets/ |
| **Phase 2** | QLoRA 微调 | ⏳ | 等待启动 |
| **Phase 3** | 推理+RAG管线 | ⏳ | |
| **Phase 4** | Gradio 前端 | ⏳ | |
| **Phase 5** | 评估与报告 | ⏳ | |
| **Phase 6** | 开源发布 | ⏳ | |

---

## 项目目录结构

```
D:\llm-demo\
├── PROGRESS.md                    ← 本文件
├── 技术路线报告.md
├── 方案A与F详解.md
├── docs/
│   ├── 构思-劳动法高精度LLM项目.md
│   ├── 项目大纲-劳动法高精度LLM.md
│   └── Phase0-启动清单.md
├── scripts/
│   ├── cc-tasks/                   ← Claude Code 任务安排文件
│   │   ├── phase0-init.md
│   │   ├── phase1-data.md
│   │   ├── phase2-training.md
│   │   ├── phase3-inference.md
│   │   ├── phase4-frontend.md
│   │   ├── phase5-evaluation.md
│   │   └── phase6-release.md
│   ├── verify_model.py             ← 模型推理验证脚本 (待修复 API 兼容)
│   └── build_sft_dataset.py        ← SFT 数据集生成脚本 (已完成运行)
├── data/
│   ├── raw/                        ← 法条 JSONL 文件 (8个文件, 351条)
│   │   ├── 劳动合同法.jsonl        (98条, ModelScope)
│   │   ├── 劳动法.jsonl            (107条, ModelScope)
│   │   ├── 司法解释一.jsonl        (21条, 2001年, maxlaw.cn)
│   │   ├── 司法解释二.jsonl        (18条, 2006年, maxlaw.cn)
│   │   ├── 司法解释三.jsonl        (18条, 2010年, maxlaw.cn)
│   │   ├── 司法解释四.jsonl        (15条, 2013年, maxlaw.cn)
│   │   ├── 司法解释一_2020.jsonl   (53条, 2020年, hncourt.gov.cn)
│   │   ├── 司法解释二_2025.jsonl   (21条, 2025年, court.gov.cn)
│   │   ├── 指导案例179~184号等.pdf  (14个劳动法相关PDF)
│   │   └── other_pdfs/             (6个非劳动法PDF, 已移走)
│   ├── cases/
│   │   ├── 典型案例_6.jsonl        (6个, 最高法2025年发布)
│   │   └── 指导案例.jsonl          (14个, PDF解析结果)
│   └── chroma_db/                  ← RAG 向量知识库
│       ├── chroma.sqlite3          (ChromaDB 持久化文件)
│       ├── vectorizer.pkl          (TF-IDF 向量化器, sklearn)
│       └── (向量索引文件)
├── datasets/                       ← SFT 训练数据集
│   ├── train.jsonl                 (396条, 7/10)
│   ├── val.jsonl                   (85条, 1.5/10)
│   └── test.jsonl                  (86条, 1.5/10)
├── conda-env/                      ← Python 3.10.20 conda 环境
├── frontend/                       ← (空, Phase 4)
├── models/                         ← (空, 模型在 F 盘)
├── lora-out/                       ← (空, Phase 2 产出)
├── merged/                         ← (空, Phase 2 产出)
└── gguf-models/                    ← (空, Phase 2 产出)

F:\llm-models\
├── Qwen2.5-7B-Instruct/            ← 基座模型 (15GB, 14文件)
│   ├── model-00001~4-of-00004.safetensors  (3.7G + 3.6G + 3.6G + 3.4G)
│   ├── tokenizer.json / tokenizer_config.json / vocab.json / merges.txt
│   ├── config.json / generation_config.json
│   └── model.safetensors.index.json
└── bge-small-zh-v1.5/              ← Embedding 模型 (91MB, 13文件)
    ├── model.safetensors / pytorch_model.bin
    └── tokenizer.json / vocab.txt / config.json...
```

---

## 数据资产详细统计

### 法条 (351条)

| 文件 | 条数 | 年份 | 来源 | 状态 |
|------|------|------|------|------|
| 劳动合同法.jsonl | 98 | 2012修正 | ModelScope (官方数据) | 现行有效 |
| 劳动法.jsonl | 107 | 2018修正 | ModelScope (官方数据) | 现行有效 |
| 司法解释一.jsonl | 21 | 2001 | maxlaw.cn | 已被2020版吸收 |
| 司法解释二.jsonl | 18 | 2006 | maxlaw.cn | 已被2020版吸收 |
| 司法解释三.jsonl | 18 | 2010 | maxlaw.cn | 已被2020版吸收 |
| 司法解释四.jsonl | 15 | 2013 | maxlaw.cn | 已被2020版吸收 |
| 司法解释一_2020.jsonl | 53 | 2020 | hncourt.gov.cn | **现行有效** |
| 司法解释二_2025.jsonl | 21 | 2025 | court.gov.cn | **现行有效, 9月1日施行** |

### 案例 (20个)

| 文件 | 数量 | 来源 |
|------|------|------|
| 典型案例_6.jsonl | 6 | court.gov.cn (2025年随解释二发布) |
| 指导案例.jsonl | 14 | PDF 解析: 40号, 94号, 179~184号, 190号, 201号, 237~240号 |

### SFT 数据集 (567条 QA 对)

| 数据集 | 条数 | 场景分布 |
|------|------|------|
| train.jsonl | 396 | 补偿233, 其他171, 解除53, 签订41, 拒答34, 竞业4 |
| val.jsonl | 85 | 同上比例 |
| test.jsonl | 86 | 同上比例 |

**数据格式:**
```json
{
  "instruction": "你是一位劳动法专家。请根据《劳动合同法》回答...",
  "input": "试用期最长可以约定多久？",
  "output": "根据《劳动合同法》第十九条规定...\n\n【引用】劳动合同法 第十九条",
  "scenario": "解除"
}
```

---

## 已知问题与待办

### 阻塞项
1. **Phase 0.3 模型推理验证** — 系统 RAM 不足，需 ≥8GB 空闲
2. **Phase 0.4 llama-cpp-python** — Windows 长路径限制
3. **Phase 1.4 embedding 模型** — BGE 模型因内存不足改用 TF-IDF，后续可切换
4. **chromadb google.rpc 模块** — 已通过降级 protobuf 修复，但 grpc 版本有兼容警告
5. **unsloth 版本兼容** — 当前 unsloth 2026.5.8 要求 transformers≤5.5.0，但我们装了 5.9.0。训练时如果报错需降级

### 环境配置注意事项
- **pip 全局 target 被重定向到 F:\tools\pip-packages**，必须用 `PIP_TARGET` 环境变量覆盖
- 安装命令模板: `export PIP_TARGET="D:/llm-demo/conda-env/lib/site-packages" && python -m pip install <package>`

---

## Phase 2 启动条件检查

### 训练硬件要求
| 资源 | 所需 | 当前 | 差距 |
|------|------|------|------|
| GPU 显存空闲 | ≥5.5 GB | 4.3 GB | 差 ~1.2 GB |
| 系统 RAM 空闲 | ≥6 GB | 2.9 GB | 差 ~3 GB |

### 可释放内存的后台程序
- QQLive (腾讯视频) — 309MB RAM + 显存
- MGTV (芒果TV) — 后台驻留 + 显存
- Photoshop — 223MB RAM + 显存
- Wallpaper Engine (动态壁纸) — 显存
- Chrome/Edge 多余标签页 — 约 2.5GB RAM
- WPS PDF 预览 — 后台驻留

### 启动命令
```powershell
conda activate D:\llm-demo\conda-env
python D:\llm-demo\scripts\train.py
```
(训练脚本 `scripts/train.py` 待创建，模板见 `scripts/cc-tasks/phase2-training.md`)

---

## 每日日志

### 2026-05-22 (Day 1)
- 完成硬件评估、技术路线报告、方案设计
- 创建 conda 环境 (Python 3.10.20 @ D:\llm-demo\conda-env)

### 2026-05-23
- 项目搁置

### 2026-05-28 (Day 2 — Phase 0 & 1)
- **10:00** 项目重启，场景确定为「劳动法高精度 LLM」
- **10:00-10:45** Phase 0.1 — 安装依赖。`PIP_TARGET` 解决 pip 全局 target 重定向问题
- **10:45-11:07** Phase 0.2 — 从 ModelScope 下载 Qwen2.5-7B-Instruct (15GB, 8分47秒)
- **11:07-12:00** Phase 0.3 — 多次尝试加载模型验证推理，均因 RAM 不足失败 (仅3GB可用)
  - 尝试了: transformers API → Unsloth 加载 → BitsAndBytesConfig 混合模式
  - 根本原因: 系统 RAM 15.7GB 总量, 仅 ~3GB 空闲, 加载 7B 模型需 8GB+
- **12:00** ⚠️ 标记 0.3 为阻塞
- **14:38-14:46** Phase 1.1~1.3 — 从 ModelScope `xiean000/Labor_Law` 下载劳动法+劳动合同法
  - MsDataset.load() 遇到 verification_mode 兼容问题
  - 解决: 直接用 pyarrow 读取缓存的 Arrow 文件
  - 结果: 205条法条 (劳动法107条 + 劳动合同法98条)
- **14:49-15:14** 尝试 `peopletech/Legal` 数据集, 405MB 法律语料库, 不含司法解释全文, 已删除
- **15:04-15:14** 从 maxlaw.cn 爬取四个旧版司法解释 (72条)
- **15:09** 从 court.gov.cn 抓取 2025 解释(二) (21条)
- **15:24** 从 hncourt.gov.cn 抓取 2020 解释(一) (53条)
- **15:21-15:23** 用户提供 20 个 PDF 指导案例
  - 筛选: 14个劳动法相关 (保留), 6个不相关 (移入 other_pdfs)
  - 用 pdfplumber 解析
- **15:45-15:48** ⚠️ embedding 模型加载崩溃 (sentence_transformers + torch segfault)
  - 解决: 改用 sklearn TF-IDF (字符级 1-3 gram, 5000维)
  - 修复 chromadb 的 `google.rpc` 依赖 (降级 protobuf→4.25.5, grpcio→1.62.3 + 重装 googleapis-common-protos)
- **15:48-15:52** Phase 1.4 — ChromaDB 向量知识库构建完成
  - 371份文档 (351条法条 + 20个案例)
  - TF-IDF 向量化, 余弦相似度检索
  - 检索测试: 试用期/裁员/竞业限制 均正确命中
- **15:52-16:00** Phase 1.5 — SFT 数据集构建
  - 567条 QA 对 (含50条拒答样本)
  - 基于 351 条真实法条逐条构造
  - 每条回答包含法条引用, 可追溯原始法条
  - train/val/test = 396/85/86 (7:1.5:1.5)
- **16:15** PROGRESS.md 全面更新
- **16:20** 检查硬件: GPU 4.3GB空闲 / RAM 2.9GB空闲 → 需释放内存才能训练
- **16:25** 列出内存大户: Chrome 1.6GB, Edge 900MB, QQLive 309MB, Photoshop 223MB, Wallpaper Engine
