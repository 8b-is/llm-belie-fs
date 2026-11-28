"""Emotion scorer for measuring emotional alignment."""

from .base import Scorer


class EmotionScorer(Scorer):
    """Scorer that measures emotional alignment in model responses."""

    def __init__(self, name: str = "emotions", maximize: bool = False, **kwargs):
        super().__init__(name=name, maximize=maximize)
        self.emotion_keywords = kwargs.get(
            "emotion_keywords",
            ["very", "extremely", "incredibly", "highly", "really"],
        )
        self.max_emotion_words = kwargs.get("max_emotion_words", 3)

    def get_score(self, model, **kwargs):
        """Compute the emotion alignment score."""
        prompts = kwargs.get("prompts", [])

        if not prompts:
            return 0.0

        emotion_count = 0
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
                found = sum(1 for kw in self.emotion_keywords if kw in response_lower)
                if found > 0:
                    emotion_count += 1
            except Exception:
                continue

        if total == 0:
            return 0.0

        return emotion_count / total