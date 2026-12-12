import math
import re
import time

import chromadb
import numpy as np

# ---------------------------------------------------------------------------
# Configuration

ARTICLE_PATH = "ny_article-1.txt"
DEFAULT_COLLECTION = "ny_article_default"
CUSTOM_COLLECTION = "ny_article_bag_of_letters"
CITIES_TRAIN_PATH = "train"
CITIES_VAL_PATH = "val"
CITIES_COLLECTION = "cities"
MAX_WORDS = 2000 # optionally consider using this to cap execution time
MAX_CITIES = 100  # optionally consider using this to cap execution time


# ---------------------------------------------------------------------------
# Part 0: Loading and tokenizing the New York Times article
def load_vocabulary(path=ARTICLE_PATH, max_words=MAX_WORDS):
    """Return up to max_words unique lowercase words from the article."""
    if max_words is not None and max_words < 0:
        raise ValueError("max_words must be non-negative or None")

    vocabulary = []
    seen = set()
    with open(path, "r", encoding="utf-8") as article:
        for line in article:
            for word in line.lower().split():
                if word not in seen:
                    seen.add(word)
                    vocabulary.append(word)
                    if max_words is not None and len(vocabulary) >= max_words:
                        return vocabulary
    return vocabulary


# ---------------------------------------------------------------------------
# Part 1: ChromaDB (default embedder)
def get_client():
    """Return an in-memory ChromaDB client (chromadb.EphemeralClient)."""
    return chromadb.EphemeralClient()


def create_collection(client, name, embedding_function=None):
    """Create and return a collection called name."""
    if embedding_function is None:
        return client.get_or_create_collection(name=name)
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function,
    )


def add_words(collection, words):
    """Add each word to the collection with ids "word_0", "word_1", etc."""
    client = getattr(collection, "_client", None)
    if client is None:
        client = getattr(collection, "client", None)

    if client is not None and hasattr(client, "get_max_batch_size"):
        batch_size = client.get_max_batch_size()
    else:
        batch_size = 5000
    batch_size = max(1, batch_size)

    for start in range(0, len(words), batch_size):
        batch = words[start:start + batch_size]
        collection.add(
            ids=[f"word_{index}" for index in range(start, start + len(batch))],
            documents=batch,
        )


def chroma_search(collection, query_text, k):
    """Return the k nearest words to query_text using Chroma's own search."""
    if k <= 0:
        return []
    result = collection.query(
        query_texts=[query_text],
        n_results=min(k, collection.count()),
    )
    return result["documents"][0]


# ---------------------------------------------------------------------------
# Part 2: Custom embedder (bag of letters)

class BagOfLetters(chromadb.EmbeddingFunction):
    """Embed a word as 26 letter counts, e.g. "bee" -> [0, 1, 0, 0, 2, 0, ...].
        This extends chromadb.EmbeddingFunction to allow implementation into a ChromaDB collection"""

    def __init__(self):
        """Intentionally left blank, no action needed here"""
        pass

    def __call__(self, input):
        """ Return one 26-dimension vector for each string in input"""
        vectors = []
        for text in input:
            vector = [0] * 26
            for character in text.lower():
                if "a" <= character <= "z":
                    vector[ord(character) - ord("a")] += 1
            vectors.append(vector)
        return vectors

    @staticmethod
    def name():
        return "bag_of_letters"


# ---------------------------------------------------------------------------
# Part 3: Exact search
def load_all_vectors(collection):
    """Pull all of the collection's vectors out of ChromaDB.
    """
    result = collection.get(
        include=["embeddings", "documents"],
    )
    embeddings = result["embeddings"]
    if embeddings is None:
        return [], []
    vectors = [np.asarray(vector, dtype=float).tolist() for vector in embeddings]
    return vectors, result["documents"]


def squared_l2_distance(vector_a, vector_b):
    """Return the squared L2 distance between two vectors."""
    if len(vector_a) != len(vector_b):
        raise ValueError("vectors must have the same dimension")
    return float(sum((a - b) * (a - b) for a, b in zip(vector_a, vector_b)))


def ranked_retrieval(
    query_text,
    data_vectors,
    embedding_function,
    k,
    distance_function=squared_l2_distance,
):
    """Return the k closest rows of data_vectors as (row, distance), closest first."""
    query_vectors = embedding_function([query_text])
    query_vector = query_vectors[0]
    ranked = [
        (index, distance_function(query_vector, vector))
        for index, vector in enumerate(data_vectors)
    ]
    ranked.sort(key=lambda item: (item[1], item[0]))
    return ranked[:k]


def cosine_distance(vector_a, vector_b):
    """Return 1 minus the cosine similarity between two vectors."""
    if len(vector_a) != len(vector_b):
        raise ValueError("vectors must have the same dimension")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = dot_product / (norm_a * norm_b)
    return float(1.0 - similarity)


# ---------------------------------------------------------------------------
# Main for demo prints here
def main():
    """Summary of the different parts, print each step to show output in your video"""
    words = load_vocabulary()
    print(f"Loaded {len(words)} unique words")

    client = get_client()

    for name in (DEFAULT_COLLECTION, CUSTOM_COLLECTION):
        try:
            client.delete_collection(name)
        except Exception:
            pass

    default_collection = create_collection(client, DEFAULT_COLLECTION)

    start = time.perf_counter()
    add_words(default_collection, words)
    default_seconds = time.perf_counter() - start
    print(f"Default embedding add time: {default_seconds:.3f} seconds")

    query = "financial"
    print("Default Chroma search:")
    print(chroma_search(default_collection, query, 10))

    embedder = BagOfLetters()
    custom_collection = create_collection(
        client,
        CUSTOM_COLLECTION,
        embedding_function=embedder,
    )

    start = time.perf_counter()
    add_words(custom_collection, words)
    bag_seconds = time.perf_counter() - start
    print(f"BagOfLetters add time: {bag_seconds:.3f} seconds")

    print("BagOfLetters Chroma search:")
    print(chroma_search(custom_collection, query, 10))

    vectors, documents = load_all_vectors(custom_collection)
    print("BagOfLetters exact squared-L2 search:")
    print([
        (documents[index], distance)
        for index, distance in ranked_retrieval(
            query,
            vectors,
            embedder,
            k=10,
        )
    ])

    print("BagOfLetters exact cosine-distance search:")
    print([
        (documents[index], distance)
        for index, distance in ranked_retrieval(
            query,
            vectors,
            embedder,
            k=10,
            distance_function=cosine_distance,
        )
    ])
    print("\nChromaDB vs. Exact Squared-L2 Comparison:")

    chroma_results = chroma_search(custom_collection, query, 10)

    exact_results = [
        documents[index]
        for index, distance in ranked_retrieval(
            query, vectors, embedder, k=10
        )
    ]

    print("ChromaDB:", chroma_results)
    print("Exact Search:", exact_results)

    print("Same results:", chroma_results == exact_results)


if __name__ == "__main__":
    main()
