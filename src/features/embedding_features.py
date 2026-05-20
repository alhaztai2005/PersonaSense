"""
GloVe Embedding Feature Extraction
"""

import numpy as np


# --------------------------------------------------
# Load GloVe embeddings
# --------------------------------------------------
def load_glove_embeddings(path):

    embeddings = {}

    with open(path, "r", encoding="utf8") as f:

        for line in f:

            values = line.split()

            word = values[0]

            vector = np.asarray(values[1:], dtype="float32")

            embeddings[word] = vector

    return embeddings


# --------------------------------------------------
# Convert text to embedding
# --------------------------------------------------
def get_embedding_features(texts, embeddings, dim=100):

    features = []

    for text in texts:

        words = text.split()

        word_vectors = []

        for w in words:

            if w in embeddings:
                word_vectors.append(embeddings[w])

        if len(word_vectors) > 0:
            avg_vector = np.mean(word_vectors, axis=0)
        else:
            avg_vector = np.zeros(dim)

        features.append(avg_vector)

    return np.array(features)