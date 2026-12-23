import torch
print(f"Pytorch version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"CUDA is available: {torch.cuda.get_device_name(0)}")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")
    print(f"CUDA device capability: {torch.cuda.get_device_capability(0)}")
    # print(f"CUDA memory allocated: {torch.cuda.memory_allocated(0)}")
    # print(f"CUDA memory cached: {torch.cuda.memory_reserved(0)}")
    # print(f"CUDA memory max allocated: {torch.cuda.max_memory_allocated(0)}")
    # print(f"CUDA memory max cached: {torch.cuda.max_memory_reserved(0)}")
    # print(f"CUDA memory summary: {torch.cuda.memory_summary(0)}")
    # print(f"CUDA memory allocated by current context: {torch.cuda.memory_allocated()}")
    # print(f"CUDA memory reserved by current context: {torch.cuda.memory_reserved()}")
    # print(f"CUDA memory max allocated by current context: {torch.cuda.max_memory_allocated()}")
    # print(f"CUDA memory max reserved by current context: {torch.cuda.max_memory_reserved()}")
    # print(f"CUDA memory summary by current context: {torch.cuda.memory_summary()}")
else:
    print("CUDA is not available")

# from reasoning_from_scratch.qwen3 import download_qwen3_small
# download_qwen3_small(kind="base", tokenizer_only=True, out_dir="qwen3")


from pathlib import Path
from reasoning_from_scratch.qwen3 import Qwen3Tokenizer

tokenizer_path = Path("qwen3") / "tokenizer-base.json"
tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_path)

# prompt = "Explain large language models."
# input_token_id_list = tokenizer.encode(prompt)
# print(f"Input token ID list: {input_token_id_list}")
# text = tokenizer.decode(input_token_id_list)

# for i in input_token_id_list:
#     print(f"{i} --> {tokenizer.decode([i])}")

word_list = ["Explain", "large", "language", "models", "uieo", "السلام", "你好", "こんにちは"]
for word in word_list:
    token_id_list = tokenizer.encode(word)
    print(f"{word} --> {token_id_list}")
