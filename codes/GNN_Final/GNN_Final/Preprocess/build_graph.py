import numpy as np
import pandas as pd
import os
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer

# Paths
TEXT_PATH = 'data/gender_data_cleaned.txt'
LABEL_PATH = 'data/gender_data.csv'
OUTPUT_DIR = 'data/graph/'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load cleaned text
with open(TEXT_PATH, 'r', encoding='utf-8') as f:
    documents = [line.strip() for line in f.readlines() if line.strip()]

# Load labels
df = pd.read_csv(LABEL_PATH)
labels = df['label'].tolist()

# Build vocabulary + TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)
vocab = vectorizer.get_feature_names_out()
vocab_size = len(vocab)
doc_count = len(documents)

# Mapping
word2id = {word: idx for idx, word in enumerate(vocab)}

# Build adjacency: document-word edges (TF-IDF as weight)
rows, cols = tfidf_matrix.nonzero()
adj_dict = defaultdict(list)
for i, j in zip(rows, cols):
    doc_id = i
    word_id = j + doc_count  # offset word ids after docs
    weight = tfidf_matrix[i, j]
    adj_dict[doc_id].append((word_id, weight))
    adj_dict[word_id].append((doc_id, weight))

# Save adjacency
with open(os.path.join(OUTPUT_DIR, 'adj_list.txt'), 'w') as f:
    for node in sorted(adj_dict.keys()):
        edges = ' '.join([f"{dst}:{weight:.4f}" for dst, weight in adj_dict[node]])
        f.write(f"{node} {edges}\n")

# Save labels
with open(os.path.join(OUTPUT_DIR, 'labels.txt'), 'w') as f:
    for label in labels:
        f.write(f"{label}\n")

# Save index file
with open(os.path.join(OUTPUT_DIR, 'doc_ids.txt'), 'w') as f:
    for i in range(doc_count):
        f.write(f"{i}\n")

print("Graph built and saved to:", OUTPUT_DIR)

