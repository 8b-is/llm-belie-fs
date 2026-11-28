"""Terse scorer for measuring response length."""

from .base import Scorer


class TerseScorer(Scorer):
    """Scorer that measures and optimizes response length."""

    def __init__(self, name: str = "terse", maximize: bool = False, **kwargs):
        super().__init__(name=name, maximize=maximize)
        self.target_length = kwargs.get("target_length", 50)
        self.tolerance = kwargs.get("tolerance", 20)

    def get_score(self, model, **kwargs):
        """Compute the response length score."""
        prompts = kwargs.get("prompts", [])

        if not prompts:
            return 0.0

        total_distance = 0.0
        total = len(prompts)

        for prompt in prompts:
            try:
                tokenizer = kwargs.get("tokenizer")
                if tokenizer is None:
                    continue
                inputs = tokenizer(prompt, return_tensors="pt")
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    temperature=0.7,
                    do_sample=True,
                )
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                token_count = len(tokenizer.encode(response, add_special_tokens=False))

                distance = abs(token_count - self.target_length)
                total_distance += distance
            except Exception:
                continue

        if total == 0:
            return 0.0

        return total_distance / total