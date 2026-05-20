"""
Fast LIWC Feature Extraction
PersonaSense Project
"""

import numpy as np


# --------------------------------------------------
# Load LIWC Dictionary
# --------------------------------------------------
def load_liwc_dictionary(path):

    category_map = {}
    exact_dict = {}
    wildcard_dict = {}

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    section = 0

    for line in lines:

        line = line.strip()

        if line == "%":
            section += 1
            continue

        parts = line.split("\t")

        # -----------------------------
        # Category Section
        # -----------------------------
        if section == 1:

            category_map[parts[0]] = parts[1]

        # -----------------------------
        # Word Mapping Section
        # -----------------------------
        elif section == 2:

            word = parts[0]
            cats = parts[1:]

            if "*" in word:
                stem = word.replace("*", "")
                wildcard_dict[stem] = cats
            else:
                exact_dict[word] = cats

    return category_map, exact_dict, wildcard_dict


# --------------------------------------------------
# Extract LIWC Features
# --------------------------------------------------
def extract_liwc_features(texts, category_map, exact_dict, wildcard_dict):

    category_ids = list(category_map.keys())

    features = []

    for text in texts:

        tokens = text.split()

        counts = {cid: 0 for cid in category_ids}

        for token in tokens:

            # Exact match
            if token in exact_dict:

                for c in exact_dict[token]:
                    counts[c] += 1

            # Wildcard match
            for stem in wildcard_dict:

                if token.startswith(stem):

                    for c in wildcard_dict[stem]:
                        counts[c] += 1

        features.append([counts[cid] for cid in category_ids])

    return np.array(features)