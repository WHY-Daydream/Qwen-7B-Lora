"""llama-factory API 部署测试客户端

用法:
    python work/infer.py "<model>" ["<问题>"]
示例:
    python work/infer.py "Qwen2.5-0.5B/full/sft" "你是什么模型，能做什么"
"""
import sys
from openai import OpenAI

client = OpenAI(api_key="0", base_url="http://127.0.0.1:8000/v1")

model = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-0.5B/full/sft"
question = sys.argv[2] if len(sys.argv) > 2 else "你是什么模型，能做什么"

messages = [{"role": "user", "content": question}]
completions = client.chat.completions.create(
    messages=messages,
    model=model,
    stream=True,
)
for chunk in completions:
    print(chunk.choices[0].delta.content or "", end="", sep="", flush=True)
print()
