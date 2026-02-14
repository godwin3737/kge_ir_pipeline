import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import Union, List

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

    

    def generate(self, prompt: Union[str, List[str]], stop: list[str] | None = None, batch_size: int = 8):
        outputs = self._pipe(
            prompt,
            batch_size=batch_size,
            **self._gen_kwargs
        )

        # Normalize output structure
        if isinstance(prompt, str):
            texts = [outputs[0]["generated_text"].strip()]
        else:
            texts = []
            for out in outputs:
                if isinstance(out, list):
                    texts.append(out[0]["generated_text"].strip())
                else:
                    texts.append(out["generated_text"].strip())

        # Stop token cleanup
        if stop:
            cleaned = []
            for text in texts:
                for s in stop:
                    if s in text:
                        text = text.split(s)[0].strip()
                        break
                cleaned.append(text)
            texts = cleaned

        return texts[0] if isinstance(prompt, str) else texts

