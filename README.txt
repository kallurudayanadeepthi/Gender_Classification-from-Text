GENDER CLASSIFICATION FROM TEXT - PROJECT README


This project predicts the gender of blog authors using multiple machine learning and deep learning techniques.
We used different workflows including baseline models, sentiment analysis, ensemble learning, CNN, and GNNs.


PROJECT STRUCTURE

1. data_preprocessing.ipynb                - Cleans raw blog data
2. feature_extraction.ipynb                - Extracts BoW and TF-IDF features
3. baseline_models.ipynb                   - Trains Naive Bayes, SVM, and Decision Tree
4. sentiment polarity analysis.ipynb       - Sentiment analysis with logistic regression
5. ensemble model implementation.ipynb     - VotingClassifier (SVM + Naive Bayes)
6. CNNfinal.ipynb                          - CNN model for text classification
7. prepare_data.ipynb                      - Text preprocessing and graph preparation for GNNs
8. main.py                                 - Trains GCN, GraphSAGE, GAT using torch-geometric



HOW TO RUN EACH MODULE

STEP 1: DATA PREPROCESSING

File: data_preprocessing.ipynb

Description:
- Cleans the raw text by removing punctuation, URLs, numbers, special characters, and converting to lowercase.

How to Run:
1. Open Jupyter Notebook
2. Run data_preprocessing.ipynb
3. Output: gender_data_cleaned.txt

STEP 2: FEATURE EXTRACTION

File: feature_extraction.ipynb

Description:
- Generates Bag-of-Words and TF-IDF features using CountVectorizer and TfidfVectorizer.

How to Run:
1. Open feature_extraction.ipynb
2. Ensure gender_data_cleaned.txt is available
3. Output: bow_features.csv, tfidf_features.csv

STEP 3: BASELINE MODELS

File: baseline_models.ipynb

Description:
- Trains traditional ML models:
  - Naive Bayes (BoW)
  - SVM (TF-IDF)
  - Decision Tree (TF-IDF)

How to Run:
1. Open baseline_models.ipynb
2. Load features generated in Step 2
3. Run all cells
4. Output: Accuracy, Precision, Recall, F1-score

STEP 4: SENTIMENT ANALYSIS

File: sentiment polarity analysis.ipynb

Description:
- Uses VADER sentiment analyzer to extract sentiment features (positive, negative, neutral, compound)
- Trains Logistic Regression on sentiment + TF-IDF

How to Run:
1. Open sentiment polarity analysis.ipynb
2. Ensure gender_data_cleaned.txt is present
3. Run all cells
4. Output: Evaluation metrics, classification report

STEP 5: ENSEMBLE LEARNING

File: ensemble model implementation.ipynb

Description:
- Combines SVM and Naive Bayes using VotingClassifier (soft voting)

How to Run:
1. Open ensemble model implementation.ipynb
2. Train both models and run ensemble
3. Output: Final metrics for ensemble classifier

STEP 6: CONVOLUTIONAL NEURAL NETWORK (CNN)

File: CNNfinal.ipynb

Description:
- Trains a CNN for gender classification using tokenized blog text

How to Run:
1. Open CNNfinal.ipynb
2. Run all cells
3. Output: Accuracy, Loss plots, Classification results

STEP 7: GRAPH NEURAL NETWORKS (GCN, GraphSAGE, GAT)


Step A: Prepare Graph Data

File: prepare_data.ipynb

Description:
- Cleans text and builds document similarity graph
- Saves gender_data_cleaned.txt and labels.txt

How to Run:
1. Open and run prepare_data.ipynb

Step B: Train GNN Models

File: main.py

Description:
- Runs GCN, GraphSAGE, and GAT using torch_geometric
- Uses features: TF-IDF, TF-IDF+Sentiment, TF-IDF+Sentiment+BERT

How to Run:
1. Run:
   python main.py
2. Output:
   - Confusion matrices (PNG files)
   - Loss curves
   - Graph visualization
   - results_summary.csv


OUTPUT FILES

- gender_data_cleaned.txt               : Cleaned blog text
- bow_features.csv / tfidf_features.csv: Feature vectors
- results_summary.csv                   : Final evaluation metrics
- output/*.png                          : Confusion matrices, loss curves, graph plots

