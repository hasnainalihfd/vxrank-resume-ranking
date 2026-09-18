from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def get_embedding(text):

    if not text:
        text = ""

    embedding = model.encode(
        text,
        convert_to_numpy=True
    )

    return embedding


def get_embeddings(texts):
    """Batch version — embeds a list of texts in one pass. Much faster than
    calling get_embedding() in a loop, which matters when LIME needs to
    embed hundreds of perturbed resume versions."""

    safe_texts = [t if t else "" for t in texts]

    embeddings = model.encode(
        safe_texts,
        convert_to_numpy=True
    )

    return embeddings