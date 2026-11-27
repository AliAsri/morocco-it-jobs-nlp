# Moroccan IT job market — NLP job classification and training recommendation

Master's project (MSc Big Data & AI, Ibn Tofail University, 2024–2025).

## Goal

Structure IT job postings collected from Moroccan job sites, classify them by role from their text, and match the
skills they require with Moroccan training programmes.

## What was done

- Merged 3 collected sources (461 + 1,623 + 929 postings), cleaned and deduplicated them into **2,958 postings**.
- French text preprocessing (NLTK tokenisation, Snowball stemming), TF-IDF on unigrams and bigrams (5,000 terms max).
- Compared three scikit-learn pipelines on a stratified 25 % test split (740 postings):

| Model | Accuracy |
|---|---:|
| Multinomial Naive Bayes | 86.2 % |
| Logistic Regression | 90.4 % |
| **LinearSVC** | **93.5 %** |

- Content-based recommendation: cosine similarity between a posting and **188 training programmes**, with the list
  of missing skills for the top matches.

## Limits

- Role labels were produced semi-automatically with rules, so accuracy partly measures agreement with those rules.
- The recommender is not evaluated with ranking metrics (Precision@K, NDCG) or user feedback.
- Raw postings are not redistributed in this repository.

## Stack

Python · pandas · NLTK · scikit-learn (TF-IDF, LinearSVC, Logistic Regression, Naive Bayes) · joblib · Matplotlib

## Author

Mohamed-Ali ASRI — [LinkedIn](https://linkedin.com/in/mohamed-ali-asri)
