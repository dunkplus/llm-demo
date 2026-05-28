# Phase 0 — 项目初始化

> 本阶段目标：搭建开发环境、下载基座模型、验证可运行
> 预计耗时：2-3 天
> 完成标准：conda 环境就绪 + 模型下载完成 + 推理测试通过

---

## 任务 0.1：验证 conda 环境

现有 conda 环境路径：`D:\llm-demo\conda-env\`

请先激活环境并验证基础依赖：

```powershell
# 激活环境
conda activate D:\llm-demo\conda-env

# 验证 Python 版本（应 >= 3.10）
python --version

# 检查 PyTorch 和 CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'GPU: {torch.cuda.is_available()}'); print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB') if torch.cuda.is_available() else None"

# 如果有缺失的包，补装：
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install transformers accelerate peft bitsandbytes datasets
pip install unsloth
pip install chromadb sentence-transformers
pip install llama-cpp-python
pip install gradio
pip install jupyter nbformat
pip install markitdown
```

> **注意**：安装 unsloth 时如果报错，请使用 pip install unsloth 官方方式。

## 任务 0.2：下载 Qwen2.5-7B-Instruct 模型

将模型下载到 `F:\llm-models\Qwen2.5-7B-Instruct\`

```powershell
conda activate D:\llm-demo\conda-env

# 方法1：使用 huggingface_hub（推荐）
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen2.5-7B-Instruct',
    local_dir='F:/llm-models/Qwen2.5-7B-Instruct',
    local_dir_use_symlinks=False
)
"

# 方法2：如果方法1因为网络问题失败，尝试使用镜像
# pip install huggingface_hub
# $env:HF_ENDPOINT = 'https://hf-mirror.com'
# huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir F:\llm-models\Qwen2.5-7B-Instruct --local-dir-use-symlinks False
```

## 任务 0.3：验证模型推理

编写并运行验证脚本：

```powershell
# 创建验证脚本
@'
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "F:/llm-models/Qwen2.5-7B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

print("Loading model (4bit)...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True,
    trust_remote_code=True,
)

print(f"Model loaded! Device: {model.device}")

# 测试推理
messages = [
    {"role": "system", "content": "你是一位劳动法专家。"},
    {"role": "user", "content": "劳动合同试用期最长多久？"}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.9,
)

response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"\n模型回答：\n{response}")

# 输出显存使用
print(f"\n显存占用: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
'@ | Out-File -FilePath D:\llm-demo\scripts\verify_model.py -Encoding utf8

# 运行验证
python D:\llm-demo\scripts\verify_model.py
```

## 任务 0.4：下载 GGUF 转换工具

```powershell
conda activate D:\llm-demo\conda-env
pip install --upgrade llama-cpp-python
```

## 任务 0.5：下载 embedding 模型（用于 RAG）

```powershell
conda activate D:\llm-demo\conda-env

python -c "
from sentence_transformers import SentenceTransformer
# 下载中文 embedding 模型
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
model.save('F:/llm-models/bge-small-zh-v1.5')
print('Embedding model downloaded and saved locally.')
"
```

## 任务 0.6：测试 embedding 模型

```powershell
python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('F:/llm-models/bge-small-zh-v1.5')
emb = model.encode('劳动合同法试用期规定')
print(f'Embedding shape: {emb.shape}')
print(f'Embedding test PASSED')
"
```

## 任务 0.7：更新 PROGRESS.md

完成以上任务后，请更新 `D:\llm-demo\PROGRESS.md`，将 Phase 0 相关条目标记为 ✅ 完成。

---

## 验证清单

- [ ] conda 环境激活成功，无缺失包
- [ ] PyTorch CUDA 可用，识别到 GPU
- [ ] Qwen2.5-7B-Instruct 模型下载完成（约 15GB，含权重）→ `F:\llm-models\`
- [ ] 4bit 推理验证通过，显存占用 < 6GB
- [ ] bge-small-zh-v1.5 embedding 模型下载完成 → `F:\llm-models\`
- [ ] PROGRESS.md 已更新
