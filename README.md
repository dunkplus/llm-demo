# 劳动法高精度 LLM 问答系统

> 项目仓库: https://github.com/dunkplus/llm-demo
> 基座模型: Qwen2.5-7B-Instruct
> 硬件: RTX 3060 6GB | CUDA 12.6

## 项目定位

做一个"有据可查的劳动法智能问答系统"，不是聊天机器人。
核心策略：三道防线防幻觉（QLoRA SFT → RAG 检索 → 法条引用校验）。

## 目录结构

```
D:\llm-demo\
├── README.md              ← 本文件
├── PROGRESS.md             ← 进度追踪
├── scripts\cc-tasks\      ← CC 任务文件（按阶段阅读执行）
│   ├── phase0-init.md      ← 环境搭建 + 模型下载
│   ├── phase1-data.md      ← 数据采集 + 数据集构建
│   ├── phase2-training.md  ← QLoRA 微调
│   ├── phase3-inference.md ← 推理 + RAG 管线
│   ├── phase4-frontend.md  ← Gradio 前端
│   ├── phase5-evaluation.md← 评估与报告
│   └── phase6-release.md   ← 开源发布
├── data\                   ← 原始法条数据（爬取结果）
├── datasets\               ← SFT 训练集
├── F:\llm-models\         ← 基座模型 / embedding 模型（在 F 盘）
├── docs\                   ← 需求文档 / 构思 / 报告
├── frontend\               ← Gradio 前端代码
├── gguf-models\            ← 量化后的 GGUF 模型
├── lora-out\               ← LoRA 训练产物
├── merged\                 ← 合并后的模型
├── scripts\                ← 工具脚本
└── conda-env\              ← Python 虚拟环境
```

## 工作流程

1. CC 从 `scripts\cc-tasks\` 按阶段顺序读取任务文件
2. 每完成一个阶段，更新 `PROGRESS.md`
3. 所有代码提交到 GitHub
