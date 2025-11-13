"""
task3_spacy_nlp.py
Perform NER and simple rule-based sentiment analysis on product reviews.
If no CSV is given, uses a small sample dataset.
Output: spacy_ner_sentiment_output.csv
"""

import spacy
import pandas as pd
import re
from collections import Counter
import sys
import os

# Optional: color output if user has colorama installed
try:
    from colorama import Fore, Style, init
    init(autoreset=True)
except ImportError:
    class Dummy:
        def __getattr__(self, name): return ''
    Fore = Style = Dummy()

# Small lexicons for simple rule-based sentiment
POS_WORDS = {"good","great","excellent","amazing","love","loved","best","fantastic","nice","perfect"}
NEG_WORDS = {"bad","terrible","awful","hate","horrible","worst","disappointed","disappointing","poor"}


def simple_sentiment(text: str) -> str:
    """Simple heuristic sentiment scorer."""
    words = re.findall(r"\w+", text.lower())
    pos = sum(w in POS_WORDS for w in words)
    neg = sum(w in NEG_WORDS for w in words)
    if pos > neg:
        return "positive"
    elif neg > pos:
        return "negative"
    return "neutral"


def extract_entities(nlp, text: str):
    """Return named entities from text as (entity_text, label_) pairs."""
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]


def main(reviews_csv_path=None):
    # Load spaCy English model
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print(Fore.RED + "spaCy model not found! Installing...")
        os.system("python -m spacy download en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")

    # Load dataset
    if not reviews_csv_path:
        reviews = [
            "I love the Acme X200 — it works great and is perfect for travel. Best purchase!",
            "Terrible battery life on the ZentoPhone 6; I'm disappointed and will return it.",
            "The new Acme X200 is okay, but I prefer the older model."
        ]
        df = pd.DataFrame({"review_text": reviews})
    else:
        df = pd.read_csv(reviews_csv_path)
        if "review_text" not in df.columns:
            raise ValueError("CSV must contain a 'review_text' column")

    # Process reviews
    results, all_entities = [], []
    for _, row in df.iterrows():
        text = str(row["review_text"])
        ents = extract_entities(nlp, text)
        sentiment = simple_sentiment(text)
        results.append({"text": text, "entities": ents, "sentiment": sentiment})
        all_entities += ents

    # Summarize entities
    counter = Counter([t for t, _ in all_entities])
    print(Fore.CYAN + "\nTop detected entities:")
    for ent, count in counter.most_common(10):
        print(f"  {ent:<20} {count}")

    # Print processed results
    for r in results:
        print(Fore.YELLOW + "\n--- REVIEW ---" + Style.RESET_ALL)
        print("Text:", r["text"])
        print("Entities:", r["entities"])
        print("Sentiment:", Fore.GREEN + r["sentiment"] + Style.RESET_ALL)

    # Save output
    out_df = pd.DataFrame([{
        "review_text": r["text"],
        "entities": ";".join(f"{t}__{lab}" for t, lab in r["entities"]),
        "sentiment": r["sentiment"]
    } for r in results])

    out_df.to_csv("spacy_ner_sentiment_output.csv", index=False)
    print(Fore.GREEN + "\n✅ Saved results to spacy_ner_sentiment_output.csv")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    main(path)

