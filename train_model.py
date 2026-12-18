
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "cleaned_products.csv")
MODEL_FILE = os.path.join(BASE_DIR, "recommendation_model.pkl")


def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            "cleaned_products.csv not found. "
            "Run combine_clean_data.py first."
        )

    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError("The cleaned dataset is empty.")

    for col in ["product_name", "category", "about_product"]:
        if col not in df.columns:
            df[col] = ""

    df["product_name"] = df["product_name"].fillna("").astype(str)
    df["category"] = df["category"].fillna("Other").astype(str)
    df["about_product"] = df["about_product"].fillna("").astype(str)

    # Keep every row so vector positions match the cleaned dataset.
    df["search_text"] = (
        (df["product_name"] + " ") * 2
        + df["category"] + " "
        + df["about_product"]
    ).str.strip().str.lower()

    if not df["search_text"].str.strip().any():
        raise ValueError("No searchable product text was found.")

    custom_stopwords = [
        "cm", "mm", "inch", "pack", "pcs", "set",
        "buy", "online", "product", "features"
    ]

    stop_words = list(
        text.ENGLISH_STOP_WORDS.union(custom_stopwords)
    )

    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        max_features=25000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1
    )

    product_vectors = vectorizer.fit_transform(df["search_text"])

    model_data = {
        "vectorizer": vectorizer,
        "product_vectors": product_vectors,
        "product_ids": (
            df["product_id"].fillna("").astype(str).tolist()
            if "product_id" in df.columns
            else df["product_name"].tolist()
        ),
        "model_name": "ShopSense TF-IDF Content-Based Recommender"
    }

    joblib.dump(model_data, MODEL_FILE)

    print("\nModel training completed successfully!")
    print("Products indexed:", len(df))
    print("Vocabulary size:", len(vectorizer.vocabulary_))
    print("Model saved:", MODEL_FILE)


if __name__ == "__main__":
    main()
