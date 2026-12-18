"""Route questions to counting by parts, asking with the options in both orders to cancel letter bias."""
import math

from . import prompts


def p_first(vlm, text, stats=None):
    """Probability the model puts on A rather than B."""
    pa = pb = 0.0
    for tok, v in vlm.logprobs(text, stats=stats).items():
        t = tok.strip().strip(".").lower()
        if t == "a":
            pa += math.exp(v)
        elif t == "b":
            pb += math.exp(v)
    return pa / (pa + pb) if pa + pb > 0 else 0.5


def strike_count(vlm, item, stats=None):
    """Probability that the question counts quick strikes, such as hits or punches."""
    return (p_first(vlm, prompts.is_strike_count(item, True), stats)
            + 1 - p_first(vlm, prompts.is_strike_count(item, False), stats)) / 2
