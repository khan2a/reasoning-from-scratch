# Using Inference-time (test-time) scaling to improve reasoning performance of Qwen3 small model (0.6B parameters)

import json
import re
import time
from pathlib import Path

import torch
from reasoning_from_scratch.ch02 import (
    get_device,
    generate_text_basic_stream_cache
    )
from reasoning_from_scratch.ch03 import (
    load_model_and_tokenizer,
    render_prompt,
    load_math500_test,
    grade_answer,
    eta_progress_message,
)
from reasoning_from_scratch.ch04 import (
    scale_logits_by_temperature,
    top_p_filter
)
from reasoning_from_scratch.qwen3 import KVCache
from collections import Counter

RE_NUMBER = re.compile(
    r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

def generate_text_stream_concat_flex(
    model, tokenizer, prompt, device, max_new_tokens,
    verbose=False, 
    generate_func=None,  # New
    **generate_kwargs  # New
):

    if generate_func is None:  # New
        generate_func = generate_text_basic_stream_cache
        
    input_ids = torch.tensor(
        tokenizer.encode(prompt), device=device
        ).unsqueeze(0)

    generated_ids = []
    for token in generate_func(  # New
        model=model,
        token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        **generate_kwargs,  # New
    ):
        next_token_id = token.squeeze(0)
        generated_ids.append(next_token_id.item())

        if verbose:
            print(
                tokenizer.decode(next_token_id.tolist()),
                end="",
                flush=True
            )
    return tokenizer.decode(generated_ids)

@torch.inference_mode()
def generate_text_temp_stream_cache(
    model,
    token_ids,
    max_new_tokens,
    eos_token_id=None,
    temperature=0.
):
    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    # Step 3.1: Get logits
    out = model(token_ids, cache=cache)[:, -1]
    for step in range(max_new_tokens):

        ########################################
        # NEW:
        orig_device = token_ids.device

        if temperature is None or temperature == 0.0:
            next_token = torch.argmax(out, dim=-1, keepdim=True)

        else:
            # Step 3.2: Apply temperature scaling on logits
            logits = scale_logits_by_temperature(out, temperature)

            # Step 3.3: Convert to probabilities
            probas = torch.softmax(logits, dim=-1)

            # Step 3.4: Sample token according to probabilities
            next_token = torch.multinomial(probas.cpu(), num_samples=1)
            next_token = next_token.to(orig_device)

        #########################################
        if (eos_token_id is not None
                and torch.all(next_token == eos_token_id)):
            break

        yield next_token
        if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
            out = model(next_token, cache=cache)[:, -1]


@torch.inference_mode()
def generate_text_top_p_stream_cache(
    model,
    token_ids,
    max_new_tokens,
    eos_token_id=None,
    temperature=0.,
    top_p=None
):
    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    # Step 3.1: Get logits
    out = model(token_ids, cache=cache)[:, -1]
    for step in range(max_new_tokens):

        orig_device = token_ids.device

        if temperature is None or temperature == 0.0:
            next_token = torch.argmax(out, dim=-1, keepdim=True)

        else:
            # Step 3.2: Apply temperature scaling on logits
            logits = scale_logits_by_temperature(out, temperature)

            # Step 3.3: Convert to probabilities
            probas = torch.softmax(logits, dim=-1)

            # (New) Step 4: Apply top-p filter to probabilities
            probas = top_p_filter(probas, top_p)

            # Step 3.4: Sample token according to probabilities
            next_token = torch.multinomial(probas.cpu(), num_samples=1)
            next_token = next_token.to(orig_device)

        if (eos_token_id is not None
                and torch.all(next_token == eos_token_id)):
            break

        yield next_token
        if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
            out = model(next_token, cache=cache)[:, -1]

@torch.inference_mode()
def generate_text_top_p_batched(
    model,
    token_ids,
    max_new_tokens,
    eos_token_id=None,
    temperature=0.0,
    top_p=None,
    seed=None,
    seed_offset=0,
    progress_callback=None,
):
    """Batched variant of top-p sampling used for self-consistency."""

    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    device = token_ids.device
    batch_size = token_ids.size(0)
    generated_tokens = [[] for _ in range(batch_size)]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    rngs = None
    if seed is not None and temperature not in (None, 1.0):
        rngs = []
        for idx in range(batch_size):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed + seed_offset + idx + 1)
            rngs.append(gen)

    out = model(token_ids, cache=cache)[:, -1]

    for step in range(max_new_tokens):
        if temperature is None or temperature == 0.0:
            next_token = torch.argmax(out, dim=-1, keepdim=True)
            if eos_token_id is not None and torch.any(finished):
                fill = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(finished.view(-1, 1), fill, next_token)
        else:
            logits = scale_logits_by_temperature(out, temperature)
            probas = torch.softmax(logits, dim=-1)
            probas = top_p_filter(probas, top_p)
            probas_cpu = probas.cpu()
            sampled = []
            for idx in range(batch_size):
                if finished[idx]:
                    fill_value = eos_token_id if eos_token_id is not None else 0
                    sampled.append(torch.tensor([fill_value], dtype=torch.long))
                    continue
                generator = rngs[idx] if rngs is not None else None
                sampled.append(
                    torch.multinomial(
                        probas_cpu[idx],
                        num_samples=1,
                        generator=generator,
                    )
                )
            next_token = torch.stack(sampled, dim=0).to(device)

        eos_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if eos_token_id is not None:
            eos_mask = next_token.squeeze(1) == eos_token_id

        for idx in range(batch_size):
            if finished[idx]:
                continue
            token_val = next_token[idx, 0].item()
            if eos_token_id is not None and token_val == eos_token_id:
                finished[idx] = True
            else:
                generated_tokens[idx].append(token_val)

        if eos_token_id is not None:
            finished = finished | eos_mask

        if progress_callback is not None:
            progress_callback(step + 1, max_new_tokens, generated_tokens)

        if torch.all(finished):
            break

        if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
            out = model(next_token, cache=cache)[:, -1]

    return generated_tokens


def get_last_boxed(text):
    boxed_start_idx = text.rfind(r"\boxed")
    if boxed_start_idx == -1:
        return None

    current_idx = boxed_start_idx + len(r"\boxed")
    while current_idx < len(text) and text[current_idx].isspace():
        current_idx += 1

    if current_idx >= len(text) or text[current_idx] != "{":
        return None

    depth = 1
    content_start = current_idx + 1
    current_idx = content_start
    while current_idx < len(text):
        if text[current_idx] == "{" and (
            current_idx == 0 or text[current_idx - 1] != "\\"
        ):
            depth += 1
        elif text[current_idx] == "}" and (
            current_idx == 0 or text[current_idx - 1] != "\\"
        ):
            depth -= 1
            if depth == 0:
                return text[content_start:current_idx]
        current_idx += 1

    return None


def extract_final_candidate(text, fallback="number_then_full"):
    # Default return value if nothing matches
    result = ""

    if text:
        # Prefer the last boxed expression if present
        boxed = get_last_boxed(text.strip())
        if boxed:
            result = boxed.strip().strip("$ ")

        # If no boxed expression, try fallback
        elif fallback in ("number_then_full", "number_only"):
            m = RE_NUMBER.findall(text)
            if m:
                # Use last number
                result = m[-1]
            elif fallback == "number_then_full":
                # Else return full text if no number found
                result = text
    return result


def self_consistency_vote(
    model,
    tokenizer,
    prompt,
    device,
    num_samples=10,
    temperature=0.8,
    top_p=0.9,
    max_new_tokens=2048,
    show_progress=True,
    show_long_answer=False,
    seed=None,
    sample_batch_size=1,
):
    full_answers, short_answers = [], []
    counts = Counter()
    groups = {}
    majority_winners, final_answer = [], None

    batch_size = max(1, min(sample_batch_size, num_samples))
    prompt_ids = torch.tensor(
        tokenizer.encode(prompt), device=device, dtype=torch.long
    ).unsqueeze(0)

    while len(full_answers) < num_samples:
        remaining = num_samples - len(full_answers)
        current_batch = min(batch_size, remaining)
        token_batch = prompt_ids.repeat(current_batch, 1)
        completed_samples = len(full_answers)

        def report_generation_progress(step, total, token_lists):
            if step == 1 or step % 10 == 0 or step == total:
                sample_numbers = (
                    f"{completed_samples + 1}"
                    if current_batch == 1
                    else (
                        f"{completed_samples + 1}-"
                        f"{completed_samples + current_batch}"
                    )
                )
                token_count = max(len(tokens) for tokens in token_lists)
                print(
                    f"\r[Sample {sample_numbers}/{num_samples}] "
                    f"Generating token {token_count}/{total}",
                    end="",
                    flush=True,
                )

        try:
            token_lists = generate_text_top_p_batched(
                model=model,
                token_ids=token_batch,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                seed_offset=completed_samples,
                progress_callback=(
                    report_generation_progress if show_progress else None
                ),
            )
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            model.reset_kv_cache()
            if token_batch.device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"\nCUDA out of memory; retrying with sample batch size "
                f"{batch_size}.",
                flush=True,
            )
            continue
        if show_progress:
            print()
        answers = [tokenizer.decode(tokens) for tokens in token_lists]

        for answer in answers:
            sample_idx = len(full_answers)
            short = extract_final_candidate(answer, fallback="number_then_full")
            full_answers.append(answer)
            short_answers.append(short)
            counts[short] += 1
            groups.setdefault(short, []).append(sample_idx)

            if show_long_answer:
                print(answer)

            if show_progress:
                print(f"[Sample {sample_idx+1}/{num_samples}] → {short!r}")

    if final_answer is None:
        mc = counts.most_common()
        if mc:
            top_freq = mc[0][1]
            majority_winners = [s for s, f in mc if f == top_freq]
            final_answer = mc[0][0] if len(majority_winners) == 1 else None

    return {
        "full_answers": full_answers,
        "short_answers": short_answers,
        "counts": dict(counts),
        "groups": groups,
        "majority_winners": majority_winners,
        "final_answer": final_answer,
    }


def evaluate_math500_stream(
    model,
    tokenizer,
    device,
    math_data,
    out_path=None,
    max_new_tokens=2048,
    verbose=False,
    prompt_suffix="",
    temperature=1.0,
    top_p=1.0,
    seed=None,
    num_samples=10,
    sample_batch_size=1,
):
    if out_path is None:
        dev_name = str(device).replace(":", "-")
        out_path = Path(f"math500-{dev_name}.jsonl")

    num_examples = len(math_data)
    num_correct = 0
    start_time = time.time()

    with open(out_path, "w", encoding="utf-8") as f:
        for index, row in enumerate(math_data, start=1):
            prompt = render_prompt(row["problem"]) + prompt_suffix
            results = self_consistency_vote(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                num_samples=num_samples,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                show_progress=True,
                show_long_answer=False,
                seed=seed,
                sample_batch_size=sample_batch_size,
            )

            if results["final_answer"] is None:
                extracted = results["majority_winners"][0]
            else:
                extracted = results["final_answer"]

            generated_text = next(
                (
                    full
                    for full, short in zip(
                        results["full_answers"], results["short_answers"]
                    )
                    if short == extracted
                ),
                None,
            )
            is_correct = grade_answer(extracted, row["answer"])
            num_correct += int(is_correct)

            record = {
                "index": index,
                "problem": row["problem"],
                "gtruth_answer": row["answer"],
                "generated_text": generated_text,
                "extracted": extracted,
                "correct": bool(is_correct),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            progress_msg = eta_progress_message(
                processed=index,
                total=num_examples,
                start_time=start_time,
                show_eta=True,
                label="MATH-500",
            )
            print(progress_msg, end="\r", flush=True)
            if verbose:
                print(
                    f"\n\n{'=' * 50}\n{progress_msg}\n"
                    f"{'=' * 50}\nExtracted: {extracted}\n"
                    f"Expected:  {row['answer']}\n"
                    f"Correct so far: {num_correct}\n{'-' * 50}"
                )

    seconds_elapsed = time.time() - start_time
    accuracy = num_correct / num_examples if num_examples else 0.0
    print(f"\nAccuracy: {accuracy * 100:.1f}% ({num_correct}/{num_examples})")
    print(f"Total time: {seconds_elapsed / 60:.1f} min")
    print(f"Logs written to: {out_path}")
    return num_correct, num_examples, accuracy


def main():
    device = get_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = load_model_and_tokenizer(
        which_model="reasoning",
        device=device,
        use_compile=False
        )

    # raw_prompt = ("Half the value of $3x-9$ is $x+37$. "
    # "What is the value of $x$?")
    # prompt_modifier = ["\n\nLet's think step by step.", "\n\nExplain step by step."]
    # prompt = render_prompt(raw_prompt) + prompt_modifier[1]
    # print(f"Prompt:\n{prompt}\n\n")
    # print("Generating response...\n")
    # response = generate_text_stream_concat_flex(
    #     model=model,
    #     tokenizer=tokenizer,
    #     prompt=prompt,
    #     device=device,
    #     max_new_tokens=2048,
    #     verbose=True
    # )

    # response = generate_text_stream_concat_flex(
    #     model=model,
    #     tokenizer=tokenizer,
    #     prompt=prompt,
    #     device=device,
    #     max_new_tokens=2048,
    #     verbose=True,
    #     generate_func=generate_text_temp_stream_cache,  # New
    #     temperature=0.8  # New
    # )

    # torch.manual_seed(123)
    # response = generate_text_stream_concat_flex(
    #     model=model,
    #     tokenizer=tokenizer,
    #     prompt=prompt,
    #     device=device,
    #     max_new_tokens=2048,
    #     verbose=True,
    #     generate_func=generate_text_top_p_stream_cache,  # New
    #     temperature=0.5,  # New
    #     top_p=0.8  # New
    # )
    # results = self_consistency_vote(
    #     model=model,
    #     tokenizer=tokenizer,
    #     prompt=prompt,
    #     device=device,
    #     num_samples=10,
    #     temperature=0.8,
    #     top_p=0.9,
    #     max_new_tokens=2048,
    #     show_progress=True,
    #     show_long_answer=False,
    #     seed=123
    # )
    results = evaluate_math500_stream(
        model=model,
        tokenizer=tokenizer,
        device=device,
        math_data=load_math500_test()[:10],
        num_samples=10,
        temperature=0.8,
        top_p=0.9,
        max_new_tokens=2048,
        prompt_suffix="\n\nExplain step by step.",
        seed=123,
        sample_batch_size=1,
    )
    print(f"Results:\n{results}\n")
    

if __name__ == "__main__":
    main()
