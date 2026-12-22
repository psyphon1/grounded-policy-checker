"""Local embedding and natural language inference models."""


class LocalModels:
    def __init__(self):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.nli = CrossEncoder("cross-encoder/nli-deberta-v3-base")

    def similarities(self, claim: str, passages: list[str]) -> list[float]:
        vectors = self.encoder.encode([claim, *passages], normalize_embeddings=True)
        return (vectors[1:] @ vectors[0]).tolist()

    def infer(self, premise: str, hypothesis: str) -> str:
        # Avoid silently dropping a restriction when the input exceeds the model limit.
        tokens = self.nli.tokenizer(premise, hypothesis, truncation=False)
        limit = self.nli.max_length or self.nli.tokenizer.model_max_length
        if len(tokens["input_ids"]) > limit:
            raise ValueError("Evidence exceeds NLI input limit; use shorter policy passages")
        scores = self.nli.predict([(premise, hypothesis)], apply_softmax=True)
        # Label order documented by the pinned model's model card.
        return ["contradiction", "entailment", "neutral"][int(scores[0].argmax())]
