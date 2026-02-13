import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


class HFLocalRewriter:
    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self.model_name = model_name
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self._pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-6),
            top_p=top_p,
            return_full_text=False,
        )
        self._gen_kwargs = {"max_new_tokens": max_new_tokens}

    def generate(self, prompt: str, stop: list[str] | None = None) -> str:
        out = self._pipe(prompt, **self._gen_kwargs)[0]["generated_text"].strip()
        if stop:
            for s in stop:
                if s in out:
                    out = out.split(s)[0].strip()
                    break
        return out
