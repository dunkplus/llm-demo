# Claude Code 任务索引

> 本文档是 Claude Code (CC) 的入口文件。
> 请在 `D:\llm-demo\` 目录下阅读并按阶段逐步执行。

---

## 项目概览

**劳动法高精度 LLM 问答系统**
- 基座模型：Qwen2.5-7B-Instruct
- 硬件：RTX 3060 6GB | CUDA 12.6
- 框架：Unsloth + llama.cpp + ChromaDB + Gradio
- 存储：`D:\llm-demo\`
- 仓库：`github.com/dunkplus/llm-demo`

## 执行顺序

请严格按照以下顺序，逐阶段阅读和执行：

| 顺序 | 任务文件 | 内容 | 预计 |
|:---:|----------|------|:----:|
| 1 | `scripts/cc-tasks/phase0-init.md` | 环境搭建 + 模型下载 | 2-3天 |
| 2 | `scripts/cc-tasks/phase1-data.md` | 数据采集 + 数据集构建 | 3-5天 |
| 3 | `scripts/cc-tasks/phase2-training.md` | QLoRA 微调 | 3-5天 |
| 4 | `scripts/cc-tasks/phase3-inference.md` | 推理 + RAG 管线 | 3-5天 |
| 5 | `scripts/cc-tasks/phase4-frontend.md` | Gradio 前端 | 2-3天 |
| 6 | `scripts/cc-tasks/phase5-evaluation.md` | 评估与报告 | 2-3天 |
| 7 | `scripts/cc-tasks/phase6-release.md` | 开源发布 | 1天 |

## 使用方式

```bash
# 1. 进入项目目录
cd D:\llm-demo

# 2. 读取当前阶段的任务文件
# 例如：开始 Phase 0
# 请用 /read 或 cat 读取 scripts/cc-tasks/phase0-init.md

# 3. 按照任务文件中的步骤逐条执行

# 4. 每完成一个阶段，更新 PROGRESS.md
```

## 重要约束

- ⚠️ **conda 环境路径**：`D:\llm-demo\conda-env\`（不要新建环境）
- ⚠️ **模型路径**：`F:\llm-models\`（基座和 embedding 模型都放 F 盘）
- ⚠️ **所有代码和文件**：都存放在 `D:\llm-demo\` 下
- ⚠️ **VRAM 上限**：RTX 3060 6GB，训练时注意显存监控
- ⚠️ **已完成的工作**：不要重复创建 conda 环境/目录结构
