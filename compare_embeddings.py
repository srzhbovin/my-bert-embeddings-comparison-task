from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


TEXTS = ("Привет, Мир!", "Привет, ПММ!")


@dataclass(frozen=True)
class ModelConfig:
    label: str
    model_name: str
    model_type: str


MODELS = (
    ModelConfig(
        label="MiniLM (Sentence Transformers)",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_type="sentence-transformer",
    ),
    ModelConfig(
        label="Multilingual BERT (mean pooling)",
        model_name="bert-base-multilingual-cased",
        model_type="bert",
    ),
    ModelConfig(
        label="Multilingual Sentence-BERT",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_type="sentence-transformer",
    ),
)


def encode_with_sentence_transformer(model_name: str) -> np.ndarray:
    model = SentenceTransformer(model_name)
    return model.encode(TEXTS, normalize_embeddings=True)


def mean_pooling(
    token_embeddings: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    expanded_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed_embeddings = torch.sum(token_embeddings * expanded_mask, dim=1)
    token_counts = torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
    return summed_embeddings / token_counts


def encode_with_bert(model_name: str) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    encoded_input = tokenizer(
        TEXTS,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    with torch.inference_mode():
        model_output = model(**encoded_input)

    embeddings = mean_pooling(
        model_output.last_hidden_state,
        encoded_input["attention_mask"],
    )
    embeddings = functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()


def cosine_similarity(embeddings: np.ndarray) -> float:
    return float(np.dot(embeddings[0], embeddings[1]))


def encode(config: ModelConfig) -> np.ndarray:
    if config.model_type == "bert":
        return encode_with_bert(config.model_name)
    return encode_with_sentence_transformer(config.model_name)


def main() -> None:
    results: list[tuple[str, int, float]] = []

    for config in MODELS:
        print(f"\n{'=' * 80}")
        print(f"{config.label}\nМодель: {config.model_name}")

        embeddings = encode(config)
        similarity = cosine_similarity(embeddings)
        results.append((config.label, embeddings.shape[1], similarity))

        for text, embedding in zip(TEXTS, embeddings):
            print(f"\nТекст: {text}")
            print(f"Размерность: {embedding.shape[0]}")
            print(f"Эмбеддинг:\n{embedding}")

        print(f"\nКосинусное сходство: {similarity:.6f}")

    print(f"\n{'=' * 80}")
    print("Итоговое сравнение")
    print(f"{'Модель':42} {'Размерность':>12} {'Сходство':>12}")
    print("-" * 68)
    for label, dimension, similarity in results:
        print(f"{label:42} {dimension:>12} {similarity:>12.6f}")

    print(
        "\nЧем ближе значение к 1, тем ближе тексты внутри пространства модели. "
        "Абсолютные значения разных моделей напрямую не калиброваны."
    )


if __name__ == "__main__":
    main()
