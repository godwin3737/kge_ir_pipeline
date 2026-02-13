import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import LLMResult, Generation
from langchain_core.callbacks import CallbackManagerForLLMRun
from typing import Any, List, Optional


class HFLocalLLM(BaseLLM):
    """
    Lightweight LangChain LLM wrapper over HuggingFace text-generation pipeline.
    Deterministic when temperature=0.0.
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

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
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-6),  # HF can be fussy about exact 0.0
            top_p=top_p,
            return_full_text=False,
        )

    @property
    def _llm_type(self) -> str:
        return "hf_local_pipeline"

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        gens = []
        for p in prompts:
            out = self._pipe(p)[0]["generated_text"]
            if stop:
                for s in stop:
                    if s in out:
                        out = out.split(s)[0]
                        break
            gens.append([Generation(text=out.strip())])
        return LLMResult(generations=gens)
