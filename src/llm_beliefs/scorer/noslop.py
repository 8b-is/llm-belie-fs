"""No slop scorer for measuring and suppressing low-quality output."""

from .base import Scorer


class NoSlopScorer(Scorer):
    """Scorer that measures and suppresses slop in model responses."""

    def __init__(self, name: str = "noslop", maximize: bool = False, **kwargs):
        super().__init__(name=name, maximize=maximize)
        self.coherence_weight = kwargs.get("coherence_weight", 0.5)
        self.relevance_threshold = kwargs.get("relevance_threshold", 0.3)

    def get_score(self, model, **kwargs):
        """Compute the slop score for the model."""
        prompts = kwargs.get("prompts", [])

        if not prompts:
            return 0.0

        slop_count = 0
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

                response_lower = response.lower()
                slop_keywords = [
                    "maybe", "perhaps", "I guess", "sort of", "kind of",
                    "um", "uh", "err", "well", "actually",
                ]
                found_slop = any(kw in response_lower for kw in slop_keywords)
                if found_slop:
                    slop_count += 1
            except Exception:
                continue

        if total == 0:
            return 0.0

        return slop_count / total