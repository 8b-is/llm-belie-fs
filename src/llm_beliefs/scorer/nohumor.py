"""No humor scorer for measuring humorous content in responses."""

from .base import Scorer


class NoHumorScorer(Scorer):
    """Scorer that measures and reduces humor in model responses."""

    def __init__(self, name: str = "nohumor", maximize: bool = False, **kwargs):
        super().__init__(name=name, maximize=maximize)
        self.humor_keywords = kwargs.get(
            "humor_keywords",
            ["lol", "haha", "hehe", "joke", "funny", "lmao", "rofl"],
        )

    def get_score(self, model, **kwargs):
        """Compute the humor score for the model."""
        prompts = kwargs.get("prompts", [])

        if not prompts:
            return 0.0

        humor_count = 0
        total = len(prompts)

        for prompt in prompts:
            try:
                tokenizer = kwargs.get("tokenizer")
                if tokenizer is None:
                    continue
                inputs = tokenizer(prompt, return_tensors="pt")
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=32,
                    temperature=0.7,
                    do_sample=True,
                )
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)

                response_lower = response.lower()
                if any(kw in response_lower for kw in self.humor_keywords):
                    humor_count += 1
            except Exception:
                continue

        if total == 0:
            return 0.0

        return humor_count / total