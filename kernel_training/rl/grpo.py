"""Group Relative Policy Optimisation over verifiable CUDA rewards.

One update consumes a list of groups. A group is one prompt with ``G`` sampled
completions and their scalar rewards. Advantages are the group-normalised rewards, so
no value network is needed and the reward scale cancels out.

The KL term is measured against the same weights with the adapter disabled, which is
the SFT/base policy the run started from. That keeps the policy from drifting into
degenerate output while costing no extra memory.
"""
import math

import torch

from .rollout import Policy


class GRPO:
    def __init__(self, policy: Policy, lr=1e-5, kl_coef=0.02, max_grad_norm=1.0,
                 accum=1, temperature=1.0, micro_batch=1):
        self.policy = policy
        self.kl_coef = kl_coef
        self.max_grad_norm = max_grad_norm
        self.accum = accum
        self.temperature = temperature
        # A 27B policy cannot hold a whole group of long completions at once, so the
        # log-probability passes are split into micro-batches.
        self.micro_batch = max(1, micro_batch)
        params = policy.trainable_parameters()
        self.opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99),
                                     weight_decay=0.0)
        self.step_count = 0

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def advantages(rewards, eps=1e-4):
        r = torch.tensor(rewards, dtype=torch.float32)
        if r.numel() < 2:
            return torch.zeros_like(r)
        return (r - r.mean()) / (r.std(unbiased=False) + eps)

    def _pad(self, seqs, pad_id):
        width = max(len(s) for s in seqs)
        return [s + [pad_id] * (width - len(s)) for s in seqs], [len(s) for s in seqs]

    # ------------------------------------------------------------------- update

    def update(self, groups, log=None):
        """groups: list of ``{"prompt_ids": [...], "samples": [{"ids", "reward"}]}``."""
        # Dropout must be off while measuring log-probabilities: with it on, the policy
        # and reference passes differ by noise and the KL term becomes meaningless.
        self.policy.model.eval()
        self.opt.zero_grad(set_to_none=True)
        stats = {"loss": 0.0, "kl": 0.0, "entropy": 0.0, "groups": 0,
                 "reward_mean": 0.0, "reward_max": 0.0, "correct": 0, "n": 0}
        pad_id = self.policy.tok.pad_token_id
        n_groups = len(groups)

        for gi, group in enumerate(groups):
            samples = group["samples"]
            if not samples:
                continue
            rewards = [s["reward"] for s in samples]
            adv = self.advantages(rewards).to(self.policy.device)

            # Split the group into micro-batches so a long completion does not have to
            # fit alongside its siblings. The gradient is accumulated across them.
            group_pg, group_kl, group_keep = 0.0, 0.0, 0.0
            for start in range(0, len(samples), self.micro_batch):
                chunk = samples[start:start + self.micro_batch]
                chunk_adv = adv[start:start + self.micro_batch]
                comp, lengths = self._pad([s["ids"] for s in chunk], pad_id)
                prompt_ids = [group["prompt_ids"]] * len(chunk)

                logp, keep = self.policy.token_logprobs(prompt_ids, comp, lengths)
                with torch.no_grad():
                    ref_logp, _ = self.policy.token_logprobs(
                        prompt_ids, comp, lengths, use_adapter=False)

                # k3 KL estimator with r = q/p, because the samples come from the
                # policy p and q is the reference. Non-negative per sample, unlike
                # log p - log q. Clamped so a diverging policy cannot overflow exp().
                log_ratio = (ref_logp - logp).clamp(-10.0, 10.0)
                kl = torch.exp(log_ratio) - 1.0 - log_ratio
                denom = keep.sum().clamp(min=1)
                pg = -(chunk_adv[:, None] * logp * keep).sum() / denom
                kl_term = (kl * keep).sum() / denom
                loss = (pg + self.kl_coef * kl_term) / (n_groups * self.accum)
                loss.backward()

                group_pg += float(pg)
                group_kl += float(kl_term)
                group_keep += 1

            stats["loss"] += group_pg / max(group_keep, 1)
            stats["kl"] += group_kl / max(group_keep, 1)
            stats["groups"] += 1
            stats["reward_mean"] += sum(rewards) / len(rewards)
            stats["reward_max"] += max(rewards)
            stats["correct"] += sum(1 for r in rewards if r > 0)
            stats["n"] += len(rewards)

            if (gi + 1) % self.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.trainable_parameters(), self.max_grad_norm)
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.step_count += 1

        if stats["groups"] and stats["groups"] % self.accum:
            torch.nn.utils.clip_grad_norm_(
                self.policy.trainable_parameters(), self.max_grad_norm)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.step_count += 1

        g = max(stats["groups"], 1)
        stats["loss"] /= g
        stats["kl"] /= g
        stats["reward_mean"] /= g
        stats["reward_max"] /= g
        stats["correct_rate"] = stats["correct"] / max(stats["n"], 1)
        self.policy.model.eval()
        return stats


class RFT:
    """Rejection-sampling fine-tuning: keep the correct samples, SFT on them.

    No advantage weighting and no KL term. This is the cheapest baseline that uses
    the same verifiable reward, and it isolates how much of GRPO's gain comes from
    simply training on samples that pass.
    """

    def __init__(self, policy: Policy, lr=1e-5, max_grad_norm=1.0, accum=1,
                 min_reward=1e-6):
        self.policy = policy
        self.max_grad_norm = max_grad_norm
        self.accum = accum
        self.min_reward = min_reward
        self.opt = torch.optim.AdamW(policy.trainable_parameters(), lr=lr,
                                     betas=(0.9, 0.99), weight_decay=0.0)
        self.step_count = 0

    def update(self, groups, log=None):
        self.policy.model.eval()
        self.opt.zero_grad(set_to_none=True)
        pad_id = self.policy.tok.pad_token_id
        kept, total, loss_sum, pending = 0, 0, 0.0, 0

        for group in groups:
            samples = [s for s in group["samples"] if s["reward"] > self.min_reward]
            total += len(group["samples"])
            if not samples:
                continue
            kept += len(samples)
            width = max(len(s["ids"]) for s in samples)
            comp = [s["ids"] + [pad_id] * (width - len(s["ids"])) for s in samples]
            lengths = [len(s["ids"]) for s in samples]
            prompt_ids = [group["prompt_ids"]] * len(samples)
            logp, keep = self.policy.token_logprobs(prompt_ids, comp, lengths)
            loss = -(logp * keep).sum() / keep.sum().clamp(min=1)
            (loss / self.accum).backward()
            loss_sum += float(loss)
            pending += 1
            if pending % self.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.trainable_parameters(), self.max_grad_norm)
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.step_count += 1

        if pending and pending % self.accum:
            torch.nn.utils.clip_grad_norm_(
                self.policy.trainable_parameters(), self.max_grad_norm)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.step_count += 1

        self.policy.model.eval()
        return {"loss": loss_sum / max(pending, 1), "kl": 0.0,
                "reward_mean": 0.0, "reward_max": 0.0,
                "correct_rate": kept / max(total, 1), "groups": len(groups),
                "n": total, "correct": kept}
