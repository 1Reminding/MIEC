"""Minimal local causal-LM adapter used by E00-B.

Heavy dependencies are imported lazily so non-LLM tests can run in the base
environment. Production E00-B runs use the existing spec Conda environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RawCandidateScores:
    prompt_token_count: int
    candidate_token_ids: dict[str, list[int]]
    sequence_log_likelihoods: dict[str, float]


class LocalCausalLM:
    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        attention_implementation: str = "sdpa",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_path = str(Path(model_path).resolve())
        self.device = torch.device(device)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if dtype not in dtype_map:
            raise ValueError(f"unsupported dtype: {dtype}")
        self.dtype_name = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            use_fast=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=dtype_map[dtype],
            low_cpu_mem_usage=True,
            attn_implementation=attention_implementation,
        )
        self.model.to(self.device)
        self.model.eval()

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def candidate_token_ids(
        self,
        rendered_prompt: str,
        candidates: list[str],
    ) -> tuple[list[int], dict[str, list[int]], dict[str, list[int]]]:
        prompt_ids = self.tokenizer.encode(
            rendered_prompt,
            add_special_tokens=False,
        )
        candidate_ids: dict[str, list[int]] = {}
        full_ids: dict[str, list[int]] = {}
        for candidate in candidates:
            combined = self.tokenizer.encode(
                rendered_prompt + candidate,
                add_special_tokens=False,
            )
            if combined[: len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    "candidate changes prompt-boundary tokenization; "
                    f"candidate={candidate!r}"
                )
            suffix = combined[len(prompt_ids) :]
            if not suffix:
                raise ValueError(f"candidate has no tokens: {candidate!r}")
            candidate_ids[candidate] = suffix
            full_ids[candidate] = combined
        return prompt_ids, candidate_ids, full_ids

    def sequence_log_likelihoods(
        self,
        rendered_prompt: str,
        candidates: list[str],
    ) -> RawCandidateScores:
        torch = self.torch
        prompt_ids, candidate_ids, full_ids = self.candidate_token_ids(
            rendered_prompt,
            candidates,
        )
        max_length = max(len(ids) for ids in full_ids.values())
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        input_ids = torch.full(
            (len(candidates), max_length),
            fill_value=pad_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros_like(input_ids)

        ordered_full_ids: list[list[int]] = []
        for row_index, candidate in enumerate(candidates):
            ids = full_ids[candidate]
            ordered_full_ids.append(ids)
            input_ids[row_index, : len(ids)] = torch.tensor(
                ids,
                dtype=torch.long,
                device=self.device,
            )
            attention_mask[row_index, : len(ids)] = 1

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )

        scores: dict[str, float] = {}
        prompt_length = len(prompt_ids)
        for row_index, candidate in enumerate(candidates):
            ids = ordered_full_ids[row_index]
            score = 0.0
            for token_position in range(prompt_length, len(ids)):
                token_logits = outputs.logits[row_index, token_position - 1].float()
                token_log_probs = torch.log_softmax(token_logits, dim=-1)
                score += float(token_log_probs[ids[token_position]].item())
            scores[candidate] = score

        return RawCandidateScores(
            prompt_token_count=prompt_length,
            candidate_token_ids=candidate_ids,
            sequence_log_likelihoods=scores,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
    ) -> str:
        rendered = self.render_chat(messages)
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        )
        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }
        prompt_length = encoded["input_ids"].shape[1]
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0, prompt_length:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def metadata(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "device": str(self.device),
            "dtype": self.dtype_name,
            "model_class": type(self.model).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "vocab_size": int(self.tokenizer.vocab_size),
        }
