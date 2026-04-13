#-------------------------------------------------------------------------
# AUTHOR: Brian Tang
# FILENAME: vsm_search.py
# SPECIFICATION: Vector Space Model search engine with Average Precision evaluation
# FOR: CS 5180- Assignment #3
# TIME SPENT: 3 hours
#-----------------------------------------------------------*/

# importing required libraries
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# 1. Load the input files
# ---------------------------------------------------------
docs_df      = pd.read_csv("docs.csv")
queries_df   = pd.read_csv("queries.csv")
judgments_df = pd.read_csv("relevance_judgments.csv")

# ---------------------------------------------------------
# 2. Build the TF-IDF matrix for the documents
# ---------------------------------------------------------
# Requirement: remove stopwords only
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(docs_df["text"])   # shape: (num_docs, vocab_size)

# ---------------------------------------------------------
# 3. Process each query and compute AP values
# ---------------------------------------------------------
ap_scores = {}  # { query_id: AP_value }

for _, query_row in queries_df.iterrows():
    query_id   = query_row["query_id"]
    query_text = query_row["query_text"]

    # Transform the query into the same TF-IDF space as the documents
    query_vec = vectorizer.transform([query_text])   # shape: (1, vocab_size)

    # Compute cosine similarity between the query and every document
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()  # shape: (num_docs,)

    # Rank documents by similarity score (highest first)
    ranked_indices = similarities.argsort()[::-1]
    ranked_doc_ids = docs_df.iloc[ranked_indices]["doc_id"].tolist()

    # Build a relevance lookup for this query  { doc_id: "R" or "N" }
    query_judgments = judgments_df[judgments_df["query_id"] == query_id]
    relevance_map   = dict(zip(query_judgments["doc_id"], query_judgments["judgment"]))

    # ---------------------------------------------------------
    # 4. Compute Average Precision (AP)
    # ---------------------------------------------------------
    # AP = (1 / R) * sum of P@k for every rank k where the document is relevant
    # where R = total number of relevant documents for this query

    num_relevant = sum(1 for j in relevance_map.values() if j == "R")

    if num_relevant == 0:
        ap_scores[query_id] = 0.0
        continue

    relevant_found = 0   # running count of relevant docs seen so far
    precision_sum  = 0.0 # accumulates precision at each relevant rank

    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        judgment = relevance_map.get(doc_id, "N")
        if judgment == "R":
            relevant_found += 1
            precision_at_rank = relevant_found / rank  # P@k
            precision_sum    += precision_at_rank

    ap = precision_sum / num_relevant

    # Store the AP value for this query
    ap_scores[query_id] = ap

# ---------------------------------------------------------
# 5. Sort queries by AP in descending order
# ---------------------------------------------------------
sorted_queries = sorted(ap_scores.items(), key=lambda x: x[1], reverse=True)

# ---------------------------------------------------------
# 6. Print the sorted queries and their AP scores
# ---------------------------------------------------------
print("====================================================")
print("Queries sorted by Average Precision (AP):")
for query_id, ap in sorted_queries:
    query_text = queries_df.loc[queries_df["query_id"] == query_id, "query_text"].values[0]
    print(f"  {query_id} | AP = {ap:.4f} | Query: {query_text}")
print("====================================================")
