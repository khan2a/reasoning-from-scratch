# Set CUDA device, float precision, download model and tokenizer (if necessary),
# load pretrained weights, move the model to the device, and generate up to
# 100 new tokens.

import logging
import os
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

# model_names:
# - Qwen/Qwen3-0.6B-Base (0.6B parameters; ~1.15 GB FP16 VRAM measured)
# - Qwen/Qwen3.5-0.8B-Base (0.8B parameters; ~1.49 GB FP16 VRAM measured)
# - google/gemma-3-270m (270M parameters; ~0.54 GB FP16, gated on Hugging Face)
MODEL_NAMES = [
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3.5-0.8B-Base",
    "google/gemma-3-270m",
]
PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 100


def load_local_env():
    env_path = Path(".env")
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def configure_device():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)

    torch.set_default_dtype(torch.float32)
    print(f"Using device: {device}")
    return device


def configure_transformers_logging():
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    hf_logging.set_verbosity(hf_logging.CRITICAL)
    logging.getLogger("transformers").setLevel(logging.CRITICAL)
    logging.getLogger("transformers.utils.doc").setLevel(logging.CRITICAL)
    logging.getLogger("transformers.models.qwen3_5").setLevel(logging.CRITICAL)


def should_skip_model(model_name):
    if model_name.endswith("-gguf"):
        return "GGUF repos are not loadable via AutoModelForCausalLM.from_pretrained."
    if "Kimi-VL" in model_name:
        return "Requires custom remote code and extra dependencies; skipped in non-interactive mode."
    return None


def select_model_dtype(device, model_name):
    if device.type != "cuda":
        return torch.float32
    if model_name.startswith("google/gemma-"):
        return torch.float32
    return torch.float16


def compile_model(model, device, model_name):
    compile_setting = os.getenv("COMPILE_MODEL")
    if device.type != "cuda":
        return model

    major, minor = torch.cuda.get_device_capability(device)
    has_enough_sm_for_compile = major >= 8
    if compile_setting is None:
        if not has_enough_sm_for_compile:
            print(
                f"Skipping torch.compile for {model_name}: "
                "the GPU has limited SM count"
            )
            return model
        compile_enabled = True
    else:
        compile_enabled = compile_setting.lower() not in {
            "0",
            "false",
            "no",
            "off",
        }

    if not compile_enabled:
        return model

    try:
        torch._inductor.config.max_autotune_gemm = False
        compiled_model = torch.compile(
            model,
            mode="default",
            dynamic=True,
        )
        print(f"Using torch.compile for model: {model_name}")
        return compiled_model
    except Exception as exc:
        print(f"torch.compile unavailable for {model_name}: {type(exc).__name__}: {exc}")
        return model


def load_model_and_tokenizer(model_name, device):
    dtype = select_model_dtype(device, model_name)
    try:
        # Fast path: use files already in the Hugging Face cache
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=False,
        )
        print(f"Using cached files for model: {model_name}")
    except Exception:
        # Not cached yet: download from the Hugging Face Hub
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=False,
            use_fast=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            trust_remote_code=False,
        )
        print(f"Downloaded model files for: {model_name}")

    model = model.to(device).eval()
    return tokenizer, model


def generate_text_basic_stream(model, token_ids, max_new_tokens=100, eos_token_id=None):
    model.eval()
    attention_mask = torch.ones_like(token_ids)
    past_key_values = None
    next_token = None

    with torch.inference_mode():
        for step in range(max_new_tokens):
            if past_key_values is None:
                output = model(
                    input_ids=token_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
            else:
                output = model(
                    input_ids=next_token,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )

            past_key_values = output.past_key_values
            logits = output.logits[:, -1]
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
            yield next_token

            if step + 1 < max_new_tokens:
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones_like(next_token),
                    ],
                    dim=-1,
                )


def stream_decoded_text(tokenizer, token_stream):
    """Print generated text as it arrives and return the full text.

    Decoding one token at a time can break multi-byte characters (e.g., emojis
    or accented letters span several tokens), so we decode all tokens so far
    and print only the part that is new.
    """
    generated_ids = []
    printed_text = ""
    for token in token_stream:
        generated_ids.append(token[0].item())
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):  # incomplete character; wait for the next token
            continue
        print(text[len(printed_text):], end="", flush=True)
        printed_text = text

    # Flush whatever remains (e.g., a character that never completed)
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(text[len(printed_text):], end="", flush=True)
    return text, len(generated_ids)


def print_banner(message):
    print("***************************************************")
    print(message)


def main():
    load_local_env()
    configure_transformers_logging()
    device = configure_device()

    for model_name in MODEL_NAMES:
        skip_reason = should_skip_model(model_name)
        if skip_reason is not None:
            print_banner(f"Skipping {model_name}: {skip_reason}")
            continue

        try:
            tokenizer, model = load_model_and_tokenizer(model_name, device)
            model = compile_model(model, device, model_name)

            input_ids = torch.tensor(tokenizer.encode(PROMPT)).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
                for _ in range(1):
                    with torch.inference_mode():
                        list(generate_text_basic_stream(
                            model,
                            input_ids,
                            max_new_tokens=1,
                            eos_token_id=tokenizer.eos_token_id,
                        ))
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            print_banner(f"Generating text for model: {model_name}")
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.time()
            token_stream = generate_text_basic_stream(
                model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=tokenizer.eos_token_id,
            )
            generated_text, generated_count = stream_decoded_text(tokenizer, token_stream)
            print()
            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.time()
            print_banner(f"Time taken for model {model_name}: {end_time - start_time:.2f} seconds")
            if end_time > start_time:
                print_banner(f"{generated_count / (end_time - start_time):.2f} tokens/sec")
        except torch.OutOfMemoryError:
            print_banner(f"Skipping {model_name}: CUDA out of memory")
        except Exception as exc:
            print_banner(f"Skipping {model_name}: {type(exc).__name__}: {exc}")
        finally:
            # Drop the reference so the weights can be freed before the next model
            model = None
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
