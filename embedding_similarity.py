from sentence_transformers import SentenceTransformer, util


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TEXTS = ("Привет, Мир!", "Привет, ПММ!")


def main() -> None:
    print(f"Загрузка модели: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(TEXTS, convert_to_tensor=True)
    similarity = util.cos_sim(embeddings[0], embeddings[1]).item()

    for text, embedding in zip(TEXTS, embeddings):
        print(f"\nТекст: {text}")
        print(f"Размерность эмбеддинга: {embedding.shape[0]}")
        print(f"Эмбеддинг:\n{embedding.cpu().numpy()}")

    print(f"\nКосинусное сходство: {similarity:.6f}")
    print(
        "Вывод: тексты семантически близки."
        if similarity > 0.5
        else "Вывод: тексты имеют невысокую семантическую близость."
    )


if __name__ == "__main__":
    main()
