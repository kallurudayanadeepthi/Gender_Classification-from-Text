import pandas as pd
from collections import Counter
import os

# Input path
INPUT_PATH = 'data/gender_data.csv'
#  Output path
OUTPUT_PATH = 'data/gender_data_cleaned.txt'

#  Settings
MIN_WORD_FREQ = 5  # remove words with freq < 5

# Load the cleaned CSV
df = pd.read_csv(INPUT_PATH)

# Extract text column
documents = df['clean_text'].dropna().astype(str).tolist()

# Count word frequencies across all documents
word_counter = Counter()
for doc in documents:
    word_counter.update(doc.split())

# Filter low-frequency words
frequent_words = {word for word, freq in word_counter.items() if freq >= MIN_WORD_FREQ}

# Save cleaned version to text file (1 doc per line)
with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    for doc in documents:
        words = [word for word in doc.split() if word in frequent_words]
        f.write(' '.join(words) + '\n')

print(f"Cleaned text saved to: {OUTPUT_PATH}")
print(f" Vocabulary size after filtering: {len(frequent_words)}")


