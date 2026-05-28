# Phase 0.3: 验证 Qwen2.5-7B-Instruct 4bit 推理
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_path = "F:/llm-models/Qwen2.5-7B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 先创建空模型获取参数量，再手动分配设备
print("Loading model (4bit)...")

# 用 device_map="auto" + max_memory 允许 CPU offload
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    max_memory={0: "4GiB", "cpu": "10GiB"},
    quantization_config=quantization_config,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
print(f"Model loaded! Device: {model.device}")

messages = [
    {"role": "system", "content": "你是一位劳动法专家。"},
    {"role": "user", "content": "劳动合同试用期最长多久？"}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.9)
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print(f"\n模型回答：\n{response}")
print(f"\n显存占用: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
print(f"显存峰值: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")
