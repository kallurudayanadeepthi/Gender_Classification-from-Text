# GNN/Preprocess/build_graph_from_similarity.py

import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_graph_from_similarity(doc_path, label_path, threshold=0.7, max_features=1000):
    # Load cleaned documents
    with open(doc_path, "r", encoding="utf-8") as f:
        docs = [line.strip() for line in f if line.strip()]

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(max_features=max_features)
    tfidf_matrix = vectorizer.fit_transform(docs).toarray()

    # Compute cosine similarity
    sim_matrix = cosine_similarity(tfidf_matrix)
    num_nodes = sim_matrix.shape[0]

    # Load labels
    labels = torch.tensor(np.loadtxt(label_path), dtype=torch.long)

    # Build edge list based on similarity threshold
    edge_list = []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if sim_matrix[i][j] > threshold:
                edge_list.append((i, j))
                edge_list.append((j, i))  # undirected

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    x = torch.tensor(tfidf_matrix, dtype=torch.float)

    # PyG Data object
    data = Data(x=x, edge_index=edge_index, y=labels)
    return data, docs
