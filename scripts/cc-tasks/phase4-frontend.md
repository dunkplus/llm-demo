# Phase 4 — Gradio 前端开发

> 本阶段目标：构建可展示的 Gradio 对话界面
> 预计耗时：2-3 天
> 前置依赖：Phase 3 完成（推理管线就绪）
> 完成标准：可运行的对话界面，展示问题和引用来源

---

## 任务 4.1：创建 Gradio 前端

创建 `D:\llm-demo\frontend\app.py`：

```python
"""
劳动法智能问答系统 — Gradio 前端
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from pipeline import LaborLawPipeline
import gradio as gr

# 初始化管线（只加载一次）
print("正在加载推理管线，首次启动可能需要 10-20 秒...")
pipeline = LaborLawPipeline()


def answer_question(query, history):
    """处理用户问题"""
    if not query.strip():
        return "", history

    # 调用推理管线
    result = pipeline.answer(query, show_retrieved=True)

    # 构建返回信息
    response = result['response']

    # 如果引用校验未通过，添加警告
    if not result['citation_valid']:
        response += "\n\n⚠️ **系统提示**：上述回答中存在无法核实的法条引用，请谨慎参考。"

    # 添加检索来源（可展开）
    if result['retrieved_articles']:
        response += "\n\n---\n**📖 参考法条**\n"
        for a in result['retrieved_articles']:
            response += f"- **{a['article']}**: {a['content']}...\n"

    # 更新聊天历史
    history = history or []
    history.append((query, response))

    return "", history


# 创建 Gradio 界面
with gr.Blocks(
    title="劳动法智能问答系统",
    theme=gr.themes.Soft(),
    css="""
    .gradio-container { max-width: 900px; margin: auto; }
    footer { display: none !important; }
    """
) as demo:
    gr.Markdown(
        """
        # 🏛️ 劳动法智能问答系统

        基于 **Qwen2.5-7B-Instruct** 微调，结合 **RAG 法条检索** 和 **引用校验** 的劳动法（劳动合同法）智能助手。

        **⚠️ 免责声明**：本系统仅供学习和参考，不构成法律建议。具体法律问题请咨询专业律师。
        """
    )

    chatbot = gr.Chatbot(
        label="对话",
        height=500,
        bubble_full_width=False,
        avatar_images=(None, "⚖️"),
    )

    with gr.Row():
        msg = gr.Textbox(
            label="输入你的劳动法问题",
            placeholder="例如：试用期最长多久？公司裁员怎么补偿？",
            scale=4,
            container=False,
        )
        submit_btn = gr.Button("发送", variant="primary", scale=1)

    clear_btn = gr.Button("清空对话")

    # 示例问题
    gr.Markdown("### 💡 试试这些问题")
    examples = [
        "试用期最长可以约定多久？",
        "公司裁员，工作3年的员工能拿多少补偿？",
        "竞业限制有补偿金吗？",
        "什么是违法解除劳动合同？",
    ]
    gr.Examples(
        examples=examples,
        inputs=msg,
        label="点击示例问题",
    )

    # 绑定事件
    msg.submit(answer_question, [msg, chatbot], [msg, chatbot])
    submit_btn.click(answer_question, [msg, chatbot], [msg, chatbot])
    clear_btn.click(lambda: None, None, chatbot, queue=False)

# 启动
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
```

## 任务 4.2：创建一键启动脚本

创建 `D:\llm-demo\start.sh`（Windows 下用 `start.ps1`）：

```powershell
# D:\llm-demo\start.ps1
Write-Host "========================================"
Write-Host "  劳动法智能问答系统 — 启动脚本"
Write-Host "========================================"
Write-Host ""

# 激活 conda 环境
$condaEnv = "D:\llm-demo\conda-env"
Write-Host "[1/2] 激活 conda 环境..."
conda activate $condaEnv

# 启动 Gradio 前端
Write-Host "[2/2] 启动 Gradio 前端 (端口 7860)..."
Write-Host ""
Write-Host "  浏览器访问: http://127.0.0.1:7860"
Write-Host "  按 Ctrl+C 停止"
Write-Host ""

python D:\llm-demo\frontend\app.py
```

创建 `D:\llm-demo\start.bat`（双击启动）：

```batch
@echo off
title 劳动法智能问答系统
echo ========================================
echo   劳动法智能问答系统 — 启动脚本
echo ========================================
echo.

echo [1/2] 激活 conda 环境...
call conda activate D:\llm-demo\conda-env

echo [2/2] 启动 Gradio 前端 (端口 7860)...
echo.
echo   浏览器访问: http://127.0.0.1:7860
echo   按 Ctrl+C 停止
echo.

python D:\llm-demo\frontend\app.py
pause
```

## 任务 4.3：美化界面

可选的界面增强：

1. 添加项目 Logo
2. 添加 GitHub 链接
3. 添加"查看检索到的法条"折叠面板
4. 添加"复制回答"按钮
5. 添加 Dark/Light 主题切换

## 任务 4.4：启动测试

```powershell
python D:\llm-demo\frontend\app.py
```

打开浏览器访问 `http://127.0.0.1:7860`，验证：
- 界面正常加载
- 输入问题能收到回答
- 引用来源正确显示
- 跨领域问题正确拒答
- 界面无报错

## 任务 4.5：更新 PROGRESS.md

---

## 验证清单

- [ ] Gradio 界面编写完成
- [ ] 一键启动脚本（start.bat / start.ps1）就绪
- [ ] 界面启动无报错
- [ ] 对话功能正常
- [ ] 引用来源显示正确
- [ ] 拒答功能在前端可感知
- [ ] PROGRESS.md 已更新
