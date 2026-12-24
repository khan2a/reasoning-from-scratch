# Self-refinement inference time scaling
# load pretrained model and tokenizer -> rule-based score -> token probabilities ->
# token log probabilities -> logprob scoring -> self-refinement

import torch
from reasoning_from_scratch.ch02 import (
    get_device,
)
from reasoning_from_scratch.ch03 import (
    load_model_and_tokenizer,
    render_prompt,
)
from reasoning_from_scratch.ch04 import (
    generate_text_stream_concat_flex,
    generate_text_top_p_stream_cache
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
    torch.manual_seed(0)
    response_1 = generate_text_stream_concat_flex(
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


if __name__ == "__main__":
    main()