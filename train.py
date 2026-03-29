import json
import pickle
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

try:
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize
except ImportError:
    stopwords = None
    PorterStemmer = None
    word_tokenize = None

try:
    from textblob import Word
except ImportError:
    Word = None

DATASET_PATH = Path("dataset.csv")
ARTIFACTS_DIR = Path("artifacts")
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "sentiment_model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MODEL_VERSION = 3

LOW_CONFIDENCE_THRESHOLD = 0.60
HIGH_CONFIDENCE_THRESHOLD = 0.78

ROADMAP_STEPS = [
    {
        "title": "Dataset",
        "status": "completed",
        "description": "Expanded the dataset with more balanced short and long positive and negative examples.",
    },
    {
        "title": "Data Cleaning",
        "status": "completed",
        "description": "Handled missing values, removed duplicates, normalized labels, and cleaned punctuation.",
    },
    {
        "title": "Feature Extraction (TF-IDF)",
        "status": "completed",
        "description": "Combined word-level and character-level TF-IDF features to improve short-text coverage.",
    },
    {
        "title": "Machine Learning Model",
        "status": "completed",
        "description": "Trained a Logistic Regression classifier and evaluated it with stratified cross-validation.",
    },
    {
        "title": "Prediction API",
        "status": "completed",
        "description": "Served predictions with confidence scores, confidence bands, and advisory text.",
    },
    {
        "title": "Website Interface",
        "status": "completed",
        "description": "Updated the frontend to show uncertainty clearly when the model is only leaning one way.",
    },
]

COMPLETED_TASKS = [step["title"] for step in ROADMAP_STEPS]
IN_PROGRESS_TASKS = [
    "Collect a larger real-world dataset from multiple domains for stronger generalization.",
    "Add a neutral class and automated tests for the API and model pipeline.",
]

FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "our",
    "ours",
    "she",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "us",
    "was",
    "we",
    "were",
    "will",
    "with",
    "you",
    "your",
}

NEGATION_TOKENS = {
    "no",
    "not",
    "never",
    "nor",
    "neither",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "isnt",
    "isn't",
    "wasnt",
    "wasn't",
    "cant",
    "can't",
    "wont",
    "won't",
    "couldnt",
    "couldn't",
    "shouldnt",
    "shouldn't",
}

POSITIVE_TERMS = {
    "amazing",
    "best",
    "charm",
    "clean",
    "easy",
    "enjoy",
    "excellent",
    "fantastic",
    "fast",
    "friendly",
    "good",
    "great",
    "happy",
    "helpful",
    "impressed",
    "incredible",
    "love",
    "nice",
    "perfect",
    "perfectly",
    "polished",
    "premium",
    "recommended",
    "reliable",
    "smooth",
    "stable",
    "superb",
    "upgrade",
    "value",
    "wonderful",
    "works",
}

NEGATIVE_TERMS = {
    "annoyed",
    "annoying",
    "awful",
    "bad",
    "broke",
    "broken",
    "buggy",
    "complicated",
    "confusing",
    "crash",
    "crashes",
    "dead",
    "disappointed",
    "frustrating",
    "garbage",
    "hate",
    "horrible",
    "laggy",
    "messy",
    "poor",
    "regret",
    "rude",
    "ruined",
    "slow",
    "terrible",
    "ugly",
    "unhappy",
    "unhelpful",
    "useless",
    "waste",
    "weak",
    "worst",
}

POSITIVE_PHRASES = {
    "five stars",
    "great value",
    "highly recommended",
    "like a charm",
    "not bad",
    "not too bad",
    "works perfectly",
}

NEGATIVE_PHRASES = {
    "do not buy",
    "not good",
    "not worth",
    "one star",
    "waste of money",
}

STEM_SUFFIXES = ("ingly", "edly", "ing", "ed", "ly", "es", "s")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_sentiment_label(label: str) -> str:
    cleaned = clean_text(label)
    mapping = {
        "positive": "Positive",
        "negative": "Negative",
        "neutral": "Neutral",
    }
    return mapping.get(cleaned, cleaned.title())


def clean_dataset(csv_path: str | Path = DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_columns = {"text", "sentiment"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=["text", "sentiment"]).drop_duplicates()
    df["text"] = df["text"].astype(str).map(clean_text)
    df["sentiment"] = df["sentiment"].astype(str).map(normalize_sentiment_label)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text", "sentiment"]).reset_index(drop=True)
    return df


def tokenize_text(text: str) -> list[str]:
    if word_tokenize is not None:
        try:
            return word_tokenize(text)
        except LookupError:
            pass
    return re.findall(r"\b\w+\b", text)


def get_stopwords() -> set[str]:
    if stopwords is not None:
        try:
            base_words = set(stopwords.words("english"))
            return base_words.difference(NEGATION_TOKENS)
        except LookupError:
            pass
    return FALLBACK_STOPWORDS.difference(NEGATION_TOKENS)


def stem_token(token: str) -> str:
    if PorterStemmer is not None:
        return PorterStemmer().stem(token)

    for suffix in STEM_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)]
    return token


def lemmatize_token(token: str) -> str:
    if Word is None:
        return token

    try:
        return str(Word(token).lemmatize())
    except Exception:
        return token


def preprocess_text(text: str) -> dict[str, list[str] | str]:
    cleaned = clean_text(text)
    tokens = tokenize_text(cleaned)
    stop_words = get_stopwords()
    filtered_tokens = [token for token in tokens if token not in stop_words]
    stemmed_tokens = [stem_token(token) for token in filtered_tokens]
    lemmatized_tokens = [lemmatize_token(token) for token in filtered_tokens]

    return {
        "clean_text": cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "stemmed_tokens": stemmed_tokens,
        "lemmatized_tokens": lemmatized_tokens,
    }


def prepare_text_for_model(text: str) -> str:
    preview = preprocess_text(text)
    normalized_tokens = preview["lemmatized_tokens"] or preview["filtered_tokens"]
    prepared_text = " ".join(normalized_tokens).strip()
    return prepared_text or preview["clean_text"]


def build_word_vectorizer(max_features: int = 2000) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=max_features,
    )


def build_char_vectorizer(max_features: int = 2000) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_features=max_features,
    )


def build_classifier() -> LogisticRegression:
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        C=3.0,
        random_state=42,
    )


def _prepare_feature_inputs(texts: Iterable[str]) -> tuple[list[str], list[str]]:
    word_texts = [prepare_text_for_model(text) for text in texts]
    char_texts = [clean_text(text) for text in texts]
    return word_texts, char_texts


def build_tfidf_features(texts: Iterable[str], max_features: int = 1000):
    raw_texts = [str(text) for text in texts if str(text).strip()]
    if not raw_texts:
        raise ValueError("At least one non-empty text sample is required for TF-IDF.")

    word_texts, char_texts = _prepare_feature_inputs(raw_texts)
    word_vectorizer = build_word_vectorizer(max_features=max_features)
    char_vectorizer = build_char_vectorizer(max_features=max_features)
    matrix = hstack(
        [
            word_vectorizer.fit_transform(word_texts),
            char_vectorizer.fit_transform(char_texts),
        ]
    )
    return matrix, {
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
    }


def fit_model_components(texts: list[str], labels: list[str]) -> dict:
    word_texts, char_texts = _prepare_feature_inputs(texts)
    word_vectorizer = build_word_vectorizer()
    char_vectorizer = build_char_vectorizer()

    features = hstack(
        [
            word_vectorizer.fit_transform(word_texts),
            char_vectorizer.fit_transform(char_texts),
        ]
    )

    classifier = build_classifier()
    classifier.fit(features, labels)

    return {
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "classifier": classifier,
    }


def get_confidence_level(confidence: float) -> str:
    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        return "high"
    if confidence >= LOW_CONFIDENCE_THRESHOLD:
        return "medium"
    return "low"


def _normalize_probability_map(probabilities: dict[str, float]) -> dict[str, float]:
    total = sum(probabilities.values())
    if total <= 0:
        class_count = len(probabilities)
        return {label: 1 / class_count for label in probabilities}
    return {label: score / total for label, score in probabilities.items()}


def build_lexicon_probabilities(cleaned_text: str) -> tuple[dict[str, float], int]:
    tokens = cleaned_text.split()
    positive_hits = 0
    negative_hits = 0

    index = 0
    while index < len(tokens):
        token = tokens[index]
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None

        if token in NEGATION_TOKENS and next_token in POSITIVE_TERMS:
            negative_hits += 3
            index += 2
            continue

        if token in NEGATION_TOKENS and next_token in NEGATIVE_TERMS:
            positive_hits += 3
            index += 2
            continue

        positive_hits += int(token in POSITIVE_TERMS)
        negative_hits += int(token in NEGATIVE_TERMS)
        index += 1

    for phrase in POSITIVE_PHRASES:
        if phrase in cleaned_text:
            positive_hits += 2

    for phrase in NEGATIVE_PHRASES:
        if phrase in cleaned_text:
            negative_hits += 2

    total_hits = positive_hits + negative_hits
    if total_hits == 0:
        return {"Positive": 0.5, "Negative": 0.5}, 0

    probabilities = _normalize_probability_map(
        {
            "Positive": float(positive_hits),
            "Negative": float(negative_hits),
        }
    )
    return probabilities, total_hits


def blend_probabilities(
    ml_probabilities: dict[str, float],
    lexicon_probabilities: dict[str, float],
    lexicon_hits: int,
) -> dict[str, float]:
    if lexicon_hits <= 0:
        return _normalize_probability_map(ml_probabilities)

    lexicon_weight = min(0.35, 0.18 * lexicon_hits)
    blended = {
        label: (1 - lexicon_weight) * ml_probabilities.get(label, 0.0)
        + lexicon_weight * lexicon_probabilities.get(label, 0.0)
        for label in ml_probabilities
    }
    return _normalize_probability_map(blended)


def build_prediction_advisory(label: str, confidence: float) -> str:
    confidence_level = get_confidence_level(confidence)

    if confidence_level == "high":
        return f"The text is strongly classified as {label.lower()}."
    if confidence_level == "medium":
        return f"The text leans {label.lower()}, but the class probabilities are still fairly close."
    return (
        f"The text is currently classified as {label.lower()}, but the model is uncertain and may need more data."
    )


def predict_from_components(text: str, model_components: dict) -> dict:
    processed_text = prepare_text_for_model(text)
    cleaned_text = clean_text(text)

    features = hstack(
        [
            model_components["word_vectorizer"].transform([processed_text]),
            model_components["char_vectorizer"].transform([cleaned_text]),
        ]
    )

    classifier = model_components["classifier"]
    ml_probability_values = classifier.predict_proba(features)[0]
    ml_probabilities = {
        str(label): float(score)
        for label, score in zip(classifier.classes_, ml_probability_values)
    }

    lexicon_probabilities, lexicon_hits = build_lexicon_probabilities(cleaned_text)
    blended_probabilities = blend_probabilities(ml_probabilities, lexicon_probabilities, lexicon_hits)

    predicted_label = max(blended_probabilities, key=blended_probabilities.get)
    confidence = round(float(blended_probabilities[predicted_label]), 4)

    return {
        "label": predicted_label,
        "confidence": confidence,
        "confidence_level": get_confidence_level(confidence),
        "advisory": build_prediction_advisory(predicted_label, confidence),
        "processed_text": processed_text,
        "probabilities": {
            label: round(float(score), 4)
            for label, score in blended_probabilities.items()
        },
        "ml_probabilities": {
            label: round(float(score), 4)
            for label, score in ml_probabilities.items()
        },
        "lexicon_hits": lexicon_hits,
    }


def _build_evaluation_metrics(texts: list[str], labels: list[str]) -> dict:
    label_counts = Counter(labels)
    min_class_count = min(label_counts.values())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("Each sentiment class needs at least 2 samples for evaluation.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_true_labels: list[str] = []
    all_predicted_labels: list[str] = []
    fold_accuracies: list[float] = []
    fold_f1_scores: list[float] = []

    for train_indices, test_indices in cv.split(texts, labels):
        train_texts = [texts[index] for index in train_indices]
        train_labels = [labels[index] for index in train_indices]
        test_texts = [texts[index] for index in test_indices]
        test_labels = [labels[index] for index in test_indices]

        fold_model = fit_model_components(train_texts, train_labels)
        fold_predictions = [
            predict_from_components(text, fold_model)["label"]
            for text in test_texts
        ]

        fold_accuracies.append(accuracy_score(test_labels, fold_predictions))
        fold_f1_scores.append(f1_score(test_labels, fold_predictions, average="macro"))
        all_true_labels.extend(test_labels)
        all_predicted_labels.extend(fold_predictions)

    return {
        "accuracy": round(float(sum(fold_accuracies) / len(fold_accuracies)), 4),
        "accuracy_std": round(float(pd.Series(fold_accuracies).std(ddof=0)), 4),
        "f1_macro": round(float(sum(fold_f1_scores) / len(fold_f1_scores)), 4),
        "cross_validation": {
            "folds": n_splits,
            "accuracy_mean": round(float(sum(fold_accuracies) / len(fold_accuracies)), 4),
            "accuracy_std": round(float(pd.Series(fold_accuracies).std(ddof=0)), 4),
            "f1_macro_mean": round(float(sum(fold_f1_scores) / len(fold_f1_scores)), 4),
        },
        "classification_report": classification_report(
            all_true_labels,
            all_predicted_labels,
            output_dict=True,
            zero_division=0,
        ),
        "class_distribution": {label: int(count) for label, count in label_counts.items()},
    }


def save_model_bundle(bundle: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with MODEL_ARTIFACT_PATH.open("wb") as artifact_file:
        pickle.dump(bundle, artifact_file)

    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(bundle["metrics"], metrics_file, indent=2)


def train_sentiment_model(csv_path: str | Path = DATASET_PATH) -> dict:
    df = clean_dataset(csv_path)
    if len(df) < 10:
        raise ValueError("The dataset needs at least 10 cleaned rows to train the model.")

    labels = df["sentiment"].tolist()
    texts = df["text"].tolist()
    label_counts = Counter(labels)
    if min(label_counts.values()) < 2:
        raise ValueError("Each sentiment class needs at least 2 samples to train the model.")

    metrics = _build_evaluation_metrics(texts, labels)
    model_components = fit_model_components(texts, labels)

    bundle = {
        "model_version": MODEL_VERSION,
        "word_vectorizer": model_components["word_vectorizer"],
        "char_vectorizer": model_components["char_vectorizer"],
        "classifier": model_components["classifier"],
        "labels": sorted(df["sentiment"].unique().tolist()),
        "dataset_rows": int(len(df)),
        "algorithm": "Hybrid LogisticRegression with word and character TF-IDF",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "confidence_thresholds": {
            "low": LOW_CONFIDENCE_THRESHOLD,
            "high": HIGH_CONFIDENCE_THRESHOLD,
        },
        "metrics": {
            **metrics,
            "note": "Metrics come from stratified cross-validation and are still limited by the small handcrafted dataset.",
        },
    }
    save_model_bundle(bundle)
    return bundle


def load_model_bundle(model_path: str | Path = MODEL_ARTIFACT_PATH) -> dict:
    artifact_path = Path(model_path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {artifact_path}.")

    with artifact_path.open("rb") as artifact_file:
        return pickle.load(artifact_file)


def ensure_model_bundle() -> dict:
    if MODEL_ARTIFACT_PATH.exists():
        bundle = load_model_bundle()
        required_keys = {"word_vectorizer", "char_vectorizer", "classifier"}
        if bundle.get("model_version") == MODEL_VERSION and required_keys.issubset(bundle):
            return bundle
    return train_sentiment_model()


def predict_sentiment(text: str, bundle: dict | None = None) -> dict:
    if not text or not text.strip():
        raise ValueError("Text input cannot be empty.")

    active_bundle = bundle or ensure_model_bundle()
    model_components = {
        "word_vectorizer": active_bundle["word_vectorizer"],
        "char_vectorizer": active_bundle["char_vectorizer"],
        "classifier": active_bundle["classifier"],
    }
    result = predict_from_components(text, model_components)
    result.pop("ml_probabilities", None)
    return result


def main() -> None:
    bundle = train_sentiment_model()

    print("Roadmap status:")
    for step in ROADMAP_STEPS:
        print(f"- {step['title']}: {step['status']}")

    print(f"\nCleaned dataset rows: {bundle['dataset_rows']}")
    print(f"Model: {bundle['algorithm']}")
    print(f"Cross-validation accuracy: {bundle['metrics']['accuracy']}")
    print(f"Accuracy std: {bundle['metrics']['accuracy_std']}")
    print(f"Saved model artifact: {MODEL_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
