# LLM-Demo 项目进度

> 项目: 领域知识问答 (RAG + QLoRA 微调)
> 基座: Qwen2.5-7B-Instruct
> 硬件: RTX 3060 6GB | CUDA 12.6
> 存储: D:\llm-demo\

---

## 当前状态
**💤 已搁置** — 等待主人确定领域场景后重启

| 阶段 | Step | 状态 |
|------|------|------|
| 0 — 规划 | 需求分析 | 💤 已搁置 — 主人思考场景中 |

---

## 完成清单

| # | 步骤 | 状态 | 备注 |
|---|------|------|------|
| 0 | **需求确认** | 💤 搁置 | 等待主人确定领域场景和数据源 |
| 1 | **搭建环境** | ✅ 完成 | conda env @ D:\llm-demo\conda-env (Python 3.10.20) |
| 2 | **下载模型** | 💤 搁置 | Qwen2.5-7B-Instruct |
| 3 | **构建数据集** | 💤 搁置 | QA对话对 (Claude Code协助生成) |
| 4 | **QLoRA 微调** | 💤 搁置 | Unsloth 训练 |
| 5 | **合并 + 量化 GGUF** | 💤 搁置 | merge lora → gguf Q4_K_M |
| 6 | **搭建 RAG 知识库** | 💤 搁置 | ChromaDB + 文档分块 |
| 7 | **推理部署** | 💤 搁置 | llama.cpp server |
| 8 | **前端开发** | 💤 搁置 | Gradio 对话界面 |
| 9 | **全链路联调** | 💤 搁置 | 测试 + Code Review |
| 10 | **开源发布** | 💤 搁置 | GitHub + HuggingFace |

---

## 关键技术决策
| 项目 | 决策 | 理由 |
|------|------|------|
| 基座模型 | Qwen2.5-7B-Instruct | 中文能力强, 6GB显存可行 |
| 微调方式 | QLoRA (4bit NF4, rank=16) | 6GB显存唯一选择 |
| 微调框架 | Unsloth | 速度最快, 显存最省 |
| 量化格式 | GGUF Q4_K_M | 兼容 llama.cpp / ollama |
| 推理引擎 | llama.cpp server | 轻量, 内存友好 |
| 向量库 | ChromaDB | 纯本地, 无需额外服务 |
| 前端 | Gradio | 快速出效果 |
| 模型托管 | HuggingFace Hub | 大文件不入GitHub |
| 代码托管 | GitHub | 开源 |
| 存储路径 | D:\llm-demo\ | 避开C盘 |

---

## GitHub 信息

- **仓库:** （待创建）
- **License:** Apache 2.0（待定）
- **HuggingFace:** （待创建）

---

## 每日日志

### 2026-05-22 (Day 1)
- 完成硬件评估：RTX 3060 6GB ✅
- 完成技术路线报告 ✅
- 确定方案：领域知识问答（RAG + QLoRA）✅
- 确定开源策略：开发中同步 GitHub + HuggingFace 托管模型 ✅
- 创建 claude-code-collaboration Skill（CC协作工作流）✅
- 创建 conda 环境（Python 3.10.20 @ D:\llm-demo\conda-env）✅
- 创建 llm-finetune-windows Skill（微调实操指南 + 3个工具脚本）✅
- 待定：主人正在思考具体场景需求

### 2026-05-23 (搁置日)
- 主人决定先搁置项目，待想好具体场景后再继续
- 项目目录和 conda 环境保留不动
- PROGRESS.md 标记搁置状态
