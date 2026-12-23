# set cuda device
import os
from pathlib import Path

import torch
from reasoning_from_scratch.ch02 import generate_text_basic_stream_cache
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# set the default device for tensors
if device.type == "cuda":
    torch.cuda.set_device(device)
torch.set_default_device(device)
print(f"Default tensor type: {torch.get_default_dtype()}")

# set fp precision
torch.set_default_dtype(torch.float32)
print(f"Default floating point precision: {torch.get_default_dtype()}")

# download qwen if not already downloaded
from reasoning_from_scratch.qwen3 import (
    QWEN_CONFIG_06_B,
    Qwen3Model,
    Qwen3Tokenizer,
    download_qwen3_small,
)

model_path = os.path.join("qwen3", "qwen3-0.6B-base.pth")
if not os.path.exists(model_path):
    print("Downloading Qwen3 small model...")
    download_qwen3_small(kind="base", tokenizer_only=False, out_dir="qwen3")
    print("Qwen3 small model downloaded.")
else:
    print("Qwen3 small model already exists.")

# load pretrained Qwen3 small model and check cuda memory
model = Qwen3Model(QWEN_CONFIG_06_B)
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

if device.type == "cuda":
    print(f"CUDA memory allocated: {torch.cuda.memory_allocated(device)/1024**2} MB")
    print(f"CUDA memory reserved: {torch.cuda.memory_reserved(device)/1024**2} MB")
    print(f"CUDA memory max allocated: {torch.cuda.max_memory_allocated(device)/1024**2} MB")
    print(f"CUDA memory max reserved: {torch.cuda.max_memory_reserved(device)/1024**2} MB")

# load model to device
model.to(device)

# Using tokenizer to encode the prompt
tokenizer_path = Path("qwen3") / "tokenizer-base.json"
tokenizer = Qwen3Tokenizer(
    tokenizer_file_path=tokenizer_path,
    apply_chat_template=False,
)
prompt = "Explain Large Language Models."
input_token_ids_list = tokenizer.encode(prompt)
print(f"Number of input tokens: {len(input_token_ids_list)}")

input_tensor = torch.tensor([input_token_ids_list], device=device)
input_tensor_fmt = input_tensor
print(f"Input tensor formatted shape: {input_tensor_fmt.shape}")
print(f"Input tensor formatted: {input_tensor_fmt}")
input_tensor_fmt = input_tensor_fmt.to(device)


# inference mode
with torch.inference_mode():
    output_tensor = model(input_tensor_fmt)

output_tensort_fmt = output_tensor.squeeze(0)
print(f"Output tensor formatted shape: {output_tensort_fmt.shape}")
print(f"Output tensor formatted: {output_tensort_fmt}")

last_token_output = output_tensort_fmt[-1]
print(f"Last token output: {last_token_output}")

last_token_argmax = last_token_output.argmax()
print(f"Last token argmax: {last_token_argmax}")

last_token_decoded = tokenizer.decode([last_token_argmax])
print(f"Last token decoded: {last_token_decoded}")