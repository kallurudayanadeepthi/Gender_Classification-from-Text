import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import BertTokenizer, BertModel
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.sparse import vstack, csr_matrix

from models.gcn import GCN
from models.graphsage import GraphSAGE
from models.gat import GAT

from Preprocess.build_graph_from_similarity import build_graph_from_similarity
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load labels and edges ===
labels = torch.tensor(np.loadtxt("data/graph/labels.txt"), dtype=torch.long)
num_nodes = labels.shape[0]

data, docs = build_graph_from_similarity(
    doc_path="data/gender_data_cleaned.txt",
    label_path="data/graph/labels.txt",
    threshold=0.7
)

print(f"\n Graph Summary:")
print(f"Number of Nodes: {data.num_nodes}")
print(f"Number of Edges: {data.num_edges}")
print(f"Average Degree: {data.num_edges / data.num_nodes:.2f}")



#def load_edge_index(path, max_node_id):
   # edge_list = []
   # with open(path, "r") as f:
        #for src, line in enumerate(f):
           # if src >= max_node_id:
                #continue
           # neighbors = [int(pair.split(":")[0]) for pair in line.strip().split()]
            #for dst in neighbors:
               # if dst < max_node_id:
                  #  edge_list.append([src, dst])
    #edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    #return edge_index 

#edge_index = load_edge_index("data/graph/adj_list.txt", num_nodes)

# === Load docs ===
#with open("data/gender_data_cleaned.txt", "r", encoding="utf-8") as f:
    #docs = [line for line in f.read().splitlines() if line.strip()]

# === Feature extractors ===
def get_tfidf(docs):
    tfidf = TfidfVectorizer(max_features=1000)
    mat = tfidf.fit_transform(docs)
    if mat.shape[0] < num_nodes:
        pad = csr_matrix((num_nodes - mat.shape[0], mat.shape[1]))
        mat = vstack([mat, pad])
    elif mat.shape[0] > num_nodes:
        mat = mat[:num_nodes]
    return torch.tensor(mat.toarray(), dtype=torch.float)

def get_sentiment(docs):
    analyzer = SentimentIntensityAnalyzer()
    scores = [list(analyzer.polarity_scores(doc).values()) for doc in docs]
    tensor = torch.tensor(scores, dtype=torch.float)
    if tensor.shape[0] < num_nodes:
        pad = torch.zeros((num_nodes - tensor.shape[0], 4))
        tensor = torch.cat([tensor, pad], dim=0)
    return tensor

def get_bert(docs):
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()
    vectors = []
    with torch.no_grad():
        for i, doc in enumerate(docs):
            enc = tokenizer(doc, return_tensors="pt", truncation=True, padding=True, max_length=128)
            out = model(**enc)
            cls = out.last_hidden_state[:, 0, :]
            vectors.append(cls.squeeze(0))
            if i % 500 == 0:
                print(f"Processed {i}/{len(docs)} docs with BERT...")
    tensor = torch.stack(vectors)
    if tensor.shape[0] < num_nodes:
        pad = torch.zeros((num_nodes - tensor.shape[0], tensor.shape[1]))
        tensor = torch.cat([tensor, pad], dim=0)
    return tensor

# === Training & Evaluation ===
results = []

def evaluate_confusion_matrix(model, data, test_idx, model_name):
    import os
    os.makedirs("output", exist_ok=True)
    
    model.eval()
    out = model(data)
    preds = out.argmax(dim=1)

    y_true = data.y[test_idx].cpu().numpy()
    y_pred = preds[test_idx].cpu().numpy()

    print(f"\n Confusion Matrix and Report for {model_name}")
    print(classification_report(y_true, y_pred, target_names=["Male", "Female"]))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Male", "Female"], yticklabels=["Male", "Female"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(f"output/confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.close()

def train_and_eval(model, data, train_idx, test_idx, name="Model"):
    model = model.to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    loss_list = []

    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out[train_idx], data.y[train_idx])
        loss.backward()
        optimizer.step()
        loss_list.append(loss.item())

    model.eval()
    pred = out.argmax(dim=1)
    y_true = data.y[test_idx].cpu().numpy()
    y_pred = pred[test_idx].cpu().numpy()

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n [{name}] Accuracy: {acc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

    # Plot loss
    plt.figure()
    plt.plot(range(1, 201), loss_list)
    plt.title(f"{name} Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(f"{name}_loss_curve.png")
    plt.close()
    evaluate_confusion_matrix(model, data, test_idx, name)


# === Feature Configs ===
feature_sets = [
    ("TF-IDF", lambda: get_tfidf(docs)),
    ("TF-IDF + Sentiment", lambda: torch.cat([get_tfidf(docs), get_sentiment(docs)], dim=1)),
    ("TF-IDF + Sentiment + BERT", lambda: torch.cat([get_tfidf(docs), get_sentiment(docs), get_bert(docs)], dim=1))
]

# === Data split once
idx = np.arange(num_nodes)
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=labels)
train_idx = torch.tensor(train_idx, dtype=torch.long)
test_idx = torch.tensor(test_idx, dtype=torch.long)

# === Run everything
for label, feature_fn in feature_sets:
    print(f"\n Running setup: {label}")
    x = feature_fn()
    data.x = x 
    
    for ModelClass in [GCN, GraphSAGE, GAT]:
        name = f"{ModelClass.__name__} [{label}]"
        model = ModelClass(in_channels=x.shape[1], hidden_channels=32, out_channels=2)
        train_and_eval(model, data, train_idx, test_idx, name)

# === Plot comparisons
df = pd.DataFrame(results)
metrics = ["Accuracy", "Precision", "Recall", "F1"]

for metric in metrics:
    plt.figure()
    plt.bar(df["Model"], df[metric])
    plt.xticks(rotation=45, ha='right')
    plt.title(f"{metric} Comparison")
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{metric.lower()}_comparison.png")
    plt.show()

print("\n Done! Results Table:")
print(df.to_string(index=False))
df.to_csv("results_summary.csv", index=False)

import networkx as nx
from torch_geometric.utils import to_networkx
import matplotlib.pyplot as plt

# Convert PyG Data to NetworkX and visualize first 50 nodes
G = to_networkx(data, to_undirected=True)
plt.figure(figsize=(8, 6))
nx.draw(G.subgraph(list(range(50))), node_size=20, edge_color='gray')
plt.title("Sample Graph (First 50 Nodes)")
plt.savefig("output/graph_visual_sample.png")
plt.show()

# === Degree Distribution Plot ===
degrees = [val for (node, val) in G.degree()]
plt.figure()
plt.hist(degrees, bins=30, color='skyblue', edgecolor='black')
plt.title("Degree Distribution of Graph")
plt.xlabel("Degree")
plt.ylabel("Number of Nodes")
plt.savefig("output/degree_distribution.png")
plt.show()

# === Top 10 Nodes by Degree ===
top_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10]
print("\n Top 10 Most Connected Nodes:")
for node, degree in top_nodes:
    print(f"Node {node} — Degree {degree}")


