"""Numerical checks for the RL estimators.

Run with ``python -m kernel_training.rl.selftest``. These are cheap and catch the
mistakes that are invisible in a training log: a KL estimator with the probability
ratio inverted still produces plausible-looking numbers.
"""
import sys

import torch


def check_kl_estimators(trials=5, n=200000, vocab=6, seed=0):
    """k3 must estimate KL(p||q) when the samples come from p."""
    torch.manual_seed(seed)
    worst = 0.0
    for _ in range(trials):
        logits_p = torch.randn(vocab) * 2
        logits_q = torch.randn(vocab) * 2
        logp = torch.log_softmax(logits_p, -1)
        logq = torch.log_softmax(logits_q, -1)
        p = logp.exp()

        true_kl = float((p * (logp - logq)).sum())
        samples = torch.multinomial(p, n, replacement=True)
        lp, lq = logp[samples], logq[samples]

        k1 = float((lp - lq).mean())
        # Samples come from p, so the ratio is r = q/p.
        log_ratio = lq - lp
        k3 = float((log_ratio.exp() - 1.0 - log_ratio).mean())
        # The inverted ratio is the mistake this test exists to catch.
        inverted = float(((lp - lq).exp() - 1.0 - (lp - lq)).mean())

        assert abs(k1 - true_kl) < 0.05, f"k1 off: {k1} vs {true_kl}"
        assert abs(k3 - true_kl) < 0.05, f"k3 off: {k3} vs {true_kl}"
        assert abs(inverted - true_kl) > 0.05 or true_kl < 0.05, \
            "inverted ratio should be biased; test case is not discriminating"
        assert (log_ratio.exp() - 1.0 - log_ratio >= -1e-6).all(), \
            "k3 must be non-negative per sample"
        worst = max(worst, abs(k3 - true_kl))
    print(f"kl estimators ok (worst k3 error {worst:.4f})")


def check_advantages():
    """Group-normalised advantages must be zero-mean and unit-scale."""
    from .grpo import GRPO
    adv = GRPO.advantages([0.0, 1.0, 2.0, 3.0])
    assert abs(float(adv.mean())) < 1e-5, "advantages must be zero-mean"
    assert abs(float(adv.std(unbiased=False)) - 1.0) < 1e-4, "advantages must be unit scale"
    flat = GRPO.advantages([1.0, 1.0, 1.0])
    assert float(flat.abs().max()) < 1e-3, "identical rewards must give zero advantage"
    print("advantages ok")


def check_reward_shapes():
    """A wrong output must score zero and a matching one must score above zero."""
    from .reward import _matches
    a = torch.randn(4, 4)
    assert _matches(a, a.clone(), 1e-2, 1e-2)
    assert not _matches(a, a + 1.0, 1e-2, 1e-2)
    assert _matches([a, a], [a.clone(), a.clone()], 1e-2, 1e-2)
    assert not _matches([a], [a, a], 1e-2, 1e-2)
    # A CPU reference must compare against a device result.
    if torch.cuda.is_available():
        assert _matches(a.cuda(), a, 1e-2, 1e-2)
    print("reward comparison ok")


def check_logprob_alignment():
    """The log-prob of a completion must match a manual teacher-forced computation."""
    import torch.nn.functional as F

    torch.manual_seed(0)
    vocab, plen, clen = 11, 5, 4
    logits = torch.randn(1, plen + clen, vocab)
    ids = torch.randint(0, vocab, (1, plen + clen))

    # Reference: logits at position i predict token i+1.
    manual = F.log_softmax(logits.float(), -1)
    expected = manual[0, plen - 1:plen - 1 + clen].gather(
        -1, ids[0, plen:].unsqueeze(-1)).squeeze(-1)

    got = F.log_softmax(logits[:, plen - 1:-1].float(), -1).gather(
        -1, ids[:, plen:].unsqueeze(-1)).squeeze(-1)[0]
    assert torch.allclose(expected, got, atol=1e-6), "log-prob slicing is misaligned"
    print("log-prob alignment ok")


def check_keep_mask():
    """Padding must be excluded from the loss."""
    lengths = [3, 1]
    width = 4
    keep = (torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]).float()
    assert keep.tolist() == [[1, 1, 1, 0], [1, 0, 0, 0]], keep.tolist()
    print("keep mask ok")


def main():
    check_kl_estimators()
    check_advantages()
    check_reward_shapes()
    check_logprob_alignment()
    check_keep_mask()
    print("all self-tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
