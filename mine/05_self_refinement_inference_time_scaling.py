# Self-refinement inference time scaling
# load pretrained model and tokenizer -> rule-based score -> token probabilities ->
# token log probabilities -> logprob scoring -> self-refinement

import torch, math
from reasoning_from_scratch.ch02 import (
    get_device,
)
from reasoning_from_scratch.ch03 import (
    load_model_and_tokenizer,
    render_prompt,
    extract_final_candidate
)
from reasoning_from_scratch.ch04 import (
    generate_text_stream_concat_flex,
    generate_text_top_p_stream_cache
)


def heuristic_score(
    answer,
    prompt=None,  # Placeholder that is ignored
    brevity_bonus=500.0,
    boxed_bonus=2.0,
    extract_bonus=1.0,
    fulltext_bonus=0.0,
):
    score = 0.0

    # Reward answers that have a final boxed value
    cand = extract_final_candidate(answer, fallback=None)
    if cand:
        score += boxed_bonus

    # Give weaker rewards if answer doesn't have a boxed value
    else:
        cand = extract_final_candidate(answer, fallback="number_only")
        if cand:
            score += extract_bonus
        else:
            cand = extract_final_candidate(
                answer, fallback="number_then_full"
            )
            if cand:
                score += fulltext_bonus

    # Add a brevity reward that decays with text length
    score += 1.5 * math.exp(-len(answer) / brevity_bonus)
    return score


@torch.inference_mode()
def calc_next_token_probas(model, tokenizer, prompt, device):

    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)

    # Get logits and probabilities similar to text generation functions
    logits = model(token_ids.unsqueeze(0)).squeeze(0)
    all_probas = torch.softmax(logits, dim=-1)

    # Positions we score (here: all)
    t_idx = torch.arange(0, token_ids.shape[0] - 1, device=device)

    # Since we have the text, we know the true next tokens
    next_ids = token_ids[1:]

    # Get probabilities for each next token
    next_token_probas = all_probas[t_idx, next_ids]

    print(
        "Next-token probabilities:",
        [p.item() for p in next_token_probas]
    )

    # Likelihood of the sequence is the product of the probability scores
    print(
        "Joint probability:",
        torch.prod(next_token_probas)
    )

def main():
    # load pretrained model and tokenizer
    device = get_device()
    model, tokenizer = load_model_and_tokenizer(
        which_model="base",
        device=device,
        use_compile=False
        )

    # render prompt
    raw_prompt = (
        "Half the value of $3x-9$ is equal to $x+37$. "
        "What is the value of $x$?"
    )

    rendered_prompt = render_prompt(raw_prompt)
    prompt_cot = rendered_prompt + "\n\nExplain step by step."

    # generate text with self-refinement
    for seed in [0, 3]:
        torch.manual_seed(seed)
        response = generate_text_stream_concat_flex(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_cot,
            device=device,
            max_new_tokens=2048,
            verbose=True,
            generate_func=generate_text_top_p_stream_cache,
            temperature=0.9,
            top_p=0.9
        )
        print(f"Seed {seed}, response length: {len(response)}, tokens: {len(tokenizer.encode(response))}, heuristic score: {heuristic_score(response):.3f}")



if __name__ == "__main__":
    main()