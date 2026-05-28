# Phase 6 — 开源发布

> 本阶段目标：将项目发布到 GitHub 和 HuggingFace
> 预计耗时：1 天
> 前置依赖：Phase 1~5 全部完成
> 完成标准：GitHub 仓库完整 + HuggingFace 模型页面上线

---

## 任务 6.1：清理项目文件

```powershell
# 确保 .gitignore 覆盖所有不需要提交的文件和目录
```

检查 `.gitignore` 应包含：

```
# Python
__pycache__/
*.pyc
*.pyo
*.egg-info/
.eggs/

# 环境
conda-env/
.env
.venv/

# 模型文件（大文件）
models/*/
!models/*.md
merged/
lora-out/
gguf-models/*.gguf

# 数据
data/raw/
data/chroma_db/

# 训练产物
checkpoints/
runs/

# IDE
.idea/
.vscode/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
```

## 任务 6.2：编写 README.md

更新项目根目录 `D:\llm-demo\README.md`，应包含：

1. **项目简介** — 一句话说明
2. **架构图** — 三张防线的流程图
3. **效果展示** — 2-3 个问答截图（含引用来源）
4. **评估数据** — Base vs SFT vs SFT+RAG 对比表格
5. **本地运行指南**
6. **训练指南**
7. **技术栈**
8. **License**

README 模板已在根目录生成，请补充效果展示和评估数据。

## 任务 6.3：上传 GGUF 模型到 HuggingFace

```powershell
conda activate D:\llm-demo\conda-env
pip install huggingface_hub

# 登录（需要 HuggingFace token）
huggingface-cli login

# 创建 model card 文件
@'
---
language:
- zh
license: apache-2.0
tags:
- qwen
- labor-law
- legal
- qwen2.5
- gguf
datasets:
- dunkplus/llm-demo
---

# 劳动法高精度 LLM — Qwen2.5-7B GGUF

基于 Qwen2.5-7B-Instruct 使用 QLoRA 微调的劳动法（劳动合同法）问答模型。

## 训练数据

- 劳动合同法 98 条
- 司法解释一~四
- 劳动争议指导案例
- 500+ 条人工构建的 QA 对

## 评估结果

| 指标 | Base | SFT | SFT+RAG |
|------|:---:|:---:|:---:|
| 法条引用正确率 | -% | -% | -% |
| 幻觉率 | -% | -% | -% |
'@ | Out-File -FilePath D:\llm-demo\gguf-models\README.md -Encoding utf8

# 上传模型
huggingface-cli upload <your-username>/labor-law-qwen-7b-gguf D:\llm-demo\gguf-models\ --repo-type model
```

## 任务 6.4：推送到 GitHub

```powershell
# 如果首次推送需要设置 remote
cd D:\llm-demo
git remote add origin https://github.com/dunkplus/llm-demo.git

# 添加所有更改
git add -A
git status  # 确认没有意外包含大文件

# 提交
git commit -m "feat: 劳动法高精度LLM问答系统完整实现

- QLoRA SFT on Qwen2.5-7B-Instruct
- RAG 法条检索 (ChromaDB + bge-small-zh)
- 法条引用校验（第三道防线）
- Gradio 前端界面
- Base vs SFT vs SFT+RAG 评估报告"

# 推送
git push origin main
```

## 任务 6.5：整理项目 Asset

- 录制 1 分钟 Demo 视频（展示问答效果）
- 截图效果对比（放在 docs/screenshots/）
- 更新所有文档中的占位数据

## 任务 6.6：最终更新 PROGRESS.md

---

## 验证清单

- [ ] .gitignore 正确，没有大文件被追踪
- [ ] README.md 完整（含截图和评估数据）
- [ ] HuggingFace 模型页面上线
- [ ] GitHub 仓库代码完整推送
- [ ] License 文件就绪
- [ ] 所有文档更新完毕
- [ ] PROGRESS.md 标记全部完成 🎉
