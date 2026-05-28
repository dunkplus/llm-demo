# Phase 2 — QLoRA 微调

> 本阶段目标：使用 QLoRA 对 Qwen2.5-7B-Instruct 进行参数高效微调
> 预计耗时：3-5 天
> 前置依赖：Phase 1 完成（SFT 数据集就绪）
> 完成标准：训练收敛，LoRA adapter 合并并转为 GGUF

---

## 任务 2.1：编写 QLoRA 训练脚本

创建 `D:\llm-demo\scripts\train.py`：

```python
"""
QLoRA 微调 Qwen2.5-7B-Instruct
硬件：RTX 3060 6GB | CUDA 12.6
框架：Unsloth
"""
from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
import json

# 配置参数
MODEL_PATH = "F:/llm-models/Qwen2.5-7B-Instruct"
LORA_OUTPUT = "D:/llm-demo/lora-out"
MAX_SEQ_LENGTH = 2048
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0
LEARNING_RATE = 2e-4
BATCH_SIZE = 2          # 6GB 显存可容纳 batch_size=2
GRADIENT_ACCUM = 4      # 等效 batch_size = 8
NUM_EPOCHS = 3
WARMUP_STEPS = 50
SAVE_STEPS = 50
LOGGING_STEPS = 10

# 1. 加载模型（4bit）
print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=torch.float16,
    load_in_4bit=True,
    trust_remote_code=True,
)

# 2. 注入 LoRA
print("Injecting LoRA...")
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    use_rslora=True,
    use_gradient_checkpointing=True,
)

# 3. 加载数据集
print("Loading dataset...")
dataset = load_dataset(
    'json',
    data_files={
        'train': 'D:/llm-demo/datasets/train.jsonl',
        'validation': 'D:/llm-demo/datasets/val.jsonl',
    },
    split='train'
)

# 4. 格式化函数（ChatML 格式）
def format_chat(example):
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]}
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}

dataset = dataset.map(format_chat)

# 5. 配置训练参数
training_args = TrainingArguments(
    output_dir=LORA_OUTPUT,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUM,
    warmup_steps=WARMUP_STEPS,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    fp16=True,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    evaluation_strategy="steps",
    eval_steps=SAVE_STEPS,
    save_total_limit=3,
    report_to="none",
    dataloader_num_workers=0,
)

# 6. 训练
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
)

print("Starting training...")
trainer.train()

# 7. 保存 LoRA 权重
model.save_pretrained(LORA_OUTPUT)
tokenizer.save_pretrained(LORA_OUTPUT)
print(f"LoRA adapter saved to {LORA_OUTPUT}")
```

## 任务 2.2：运行训练

```powershell
conda activate D:\llm-demo\conda-env
python D:\llm-demo\scripts\train.py
```

训练期间观察：
- loss 曲线是否平稳下降
- 显存是否在 6GB 以内
- 每 50 步的 checkpoint 是否正常保存

## 任务 2.3：合并 LoRA 并转为 GGUF

创建 `D:\llm-demo\scripts\merge_and_quantize.py`：

```python
"""
合并 LoRA adapter 到基座模型，并转换为 GGUF Q4_K_M
"""
from unsloth import FastLanguageModel
import torch
import os

MODEL_PATH = "F:/llm-models/Qwen2.5-7B-Instruct"
LORA_PATH = "D:/llm-demo/lora-out"
MERGED_PATH = "D:/llm-demo/merged"
GGUF_PATH = "D:/llm-demo/gguf-models"

# 1. 加载 LoRA 模型
print("Loading LoRA model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=2048,
    dtype=torch.float16,
    load_in_4bit=True,
)

model = FastLanguageModel.load_peft_weights(model, LORA_PATH)

# 2. 合并权重并保存
print("Saving merged model...")
model.save_pretrained_merged(MERGED_PATH, tokenizer, save_method="merged_16bit")
print(f"Merged model saved to {MERGED_PATH}")

# 3. 转换为 GGUF Q4_K_M
print("Converting to GGUF Q4_K_M...")
model.save_pretrained_gguf(
    GGUF_PATH,
    tokenizer,
    quantization_method="q4_k_m",
)
print(f"GGUF model saved to {GGUF_PATH}/unsloth.Q4_K_M.gguf")
```

## 任务 2.4：验证 GGUF 推理

```python
# D:\llm-demo\scripts\test_gguf_inference.py
"""
测试 GGUF 模型推理
"""
from llama_cpp import Llama

gguf_path = "D:/llm-demo/gguf-models/unsloth.Q4_K_M.gguf"

print("Loading GGUF model...")
llm = Llama(
    model_path=gguf_path,
    n_ctx=2048,
    n_threads=8,
    n_gpu_layers=-1,  # 全部层使用 GPU
    verbose=False,
)

# 测试推理
prompt = """<|im_start|>system
你是一位劳动法专家。请根据《劳动合同法》回答以下问题。
<|im_end|>
<|im_start|>user
公司裁员，工作3年能拿多少补偿？
<|im_end|>
<|im_start|>assistant"""

output = llm(
    prompt,
    max_tokens=512,
    temperature=0.7,
    top_p=0.9,
    stop=["<|im_end|>"],
)

print(f"GGUF 推理结果：\n{output['choices'][0]['text']}")

# 测试显存占用
import torch
print(f"GPU 显存占用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
```

## 任务 2.5：在验证集上测试

运行验证脚本评估 SFT 后模型在验证集上的表现。

## 任务 2.6：更新 PROGRESS.md

---

## 验证清单

- [ ] 训练脚本编写完成，无语法错误
- [ ] 训练成功运行，loss 收敛
- [ ] LoRA adapter 保存到 `lora-out/`
- [ ] 模型合并完成 → `merged/`
- [ ] GGUF Q4_K_M 量化完成 → `gguf-models/`
- [ ] GGUF 推理测试通过（显存 < 6GB）
- [ ] 在 val set 上评估了 SFT 效果
- [ ] PROGRESS.md 已更新
