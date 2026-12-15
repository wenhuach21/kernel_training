"""Policy wrapper: batched generation plus per-token log-probabilities for GRPO."""
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

THINK = re.compile(r"^.*?</think>", re.S)
FENCE = re.compile(r"```(?:python|cpp|cuda)?\n(.*?)```", re.S)


def extract_code(text):
    """Strip a reasoning preamble and prefer the last fenced block."""
    text = THINK.sub("", text)
    blocks = FENCE.findall(text)
    if blocks:
        return blocks[-1]
    m = re.search(r"^(?:import |from |class |def )", text, re.M)
    return text[m.start():] if m else text


class Policy:
    def __init__(self, model_path, adapter=None, device=0, dtype=torch.bfloat16,
                 grad_checkpointing=False, lora=True):
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map={"": device})
        self.adapter = None
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=True)
            self.adapter = adapter
        elif lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"])
            self.model = get_peft_model(self.model, cfg)
            self.adapter = "fresh"
        if grad_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
        self.device = next(self.model.parameters()).device

    # ------------------------------------------------------------------ prompts

    def chat(self, system, user):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        return self.tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)

    # --------------------------------------------------------------- generation

    @torch.no_grad()
    def generate(self, prompts, n=1, max_new_tokens=1024, temperature=1.0,
                 top_p=1.0):
        """Return ``n`` samples per prompt as dicts with ids and decoded code.

        ``top_p`` defaults to 1.0 so the samples come from the model distribution
        itself. Truncating it would make the rollouts off-policy and bias both the
        policy gradient and the KL estimate.
        """
        flat = [p for p in prompts for _ in range(n)]
        enc = self.tok(flat, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.device)
        plen = enc["input_ids"].shape[1]
        do_sample = temperature > 0
        out = self.model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id)
        comp = out[:, plen:]
        texts = self.tok.batch_decode(comp, skip_special_tokens=True)
        eos = self.tok.eos_token_id
        results = []
        for i in range(comp.shape[0]):
            ids = comp[i].tolist()
            # Everything after the first EOS is padding; training on it would teach
            # the model to emit pad tokens.
            if eos in ids:
                ids = ids[:ids.index(eos) + 1]
            results.append({"ids": ids, "text": texts[i],
                            "code": extract_code(texts[i])})
        return results

    # -------------------------------------------------------------- log-probs

    def token_logprobs(self, prompt_ids, completion_ids, lengths=None,
                       use_adapter=True):
        """Per-token log-prob of ``completion_ids`` given ``prompt_ids``.

        Both are lists of equal length across the batch (left padded), so the
        completion always starts at the same column. ``lengths`` marks how many
        completion tokens are real; the rest are padding and are masked out.
        """
        plen = len(prompt_ids[0])
        ids = torch.tensor([p + c for p, c in zip(prompt_ids, completion_ids)],
                           device=self.device)
        mask = torch.ones_like(ids)
        ctx = self.model.disable_adapter() if (self.adapter and not use_adapter) \
            else _nullcontext()
        with ctx:
            logits = self.model(input_ids=ids, attention_mask=mask).logits
        logits = logits[:, plen - 1:-1].float()
        tgt = ids[:, plen:]
        logp = F.log_softmax(logits, dim=-1)
        tok = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if lengths is None:
            keep = torch.ones_like(tok)
        else:
            width = tok.shape[1]
            keep = (torch.arange(width, device=self.device)[None, :]
                    < torch.tensor(lengths, device=self.device)[:, None]).float()
        return tok, keep

    # ------------------------------------------------------------------ saving

    def save_adapter(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        self.tok.save_pretrained(str(path))

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
