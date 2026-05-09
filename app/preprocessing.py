import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import nltk
from nltk.corpus import stopwords

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

nltk.download("stopwords", quiet=True)
STOPWORDS_EXTRA = {"rt", "amp", "reuters", "afp", "ap"}.union(set(stopwords.words("english")))


@dataclass
class PreprocessArtifacts:
    word_to_idx: Dict[str, int]
    max_sequence_length: int
    num_classes: int
    labels_sorted: List[int]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\b(reuters|afp|ap|bloomberg|associated press)\b", " ", text)
    text = re.sub(r"[^a-záéíóúñüç0-9\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    cleaned = clean_text(text)
    tokens = re.findall(r"[a-záéíóúñüç]+", cleaned, flags=re.IGNORECASE)
    return [token for token in tokens if token not in STOPWORDS_EXTRA and len(token) > 1]


def load_dataset(dataset_path: str) -> pd.DataFrame:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"No encuentro {dataset_path}. Ajusta DATASET_PATH o monta el CSV en Docker."
        )

    df = pd.read_csv(dataset_path, on_bad_lines="skip")
    required_columns = {"Class Index", "Title", "Description"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Faltan columnas esperadas en el CSV: {sorted(missing_columns)}")

    df = df.rename(columns={"Class Index": "label", "Title": "title", "Description": "description"})
    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["text"] = (df["title"].str.strip() + " " + df["description"].str.strip()).str.strip()
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    df["clean_text"] = df["text"].apply(clean_text)
    df["tokens"] = df["text"].apply(tokenize)
    df["token_count"] = df["tokens"].str.len()
    df = df[df["token_count"] >= 3].reset_index(drop=True)

    return df


def build_artifacts(df: pd.DataFrame) -> PreprocessArtifacts:
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["label"],
    )
    _val_df, _test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["label"],
    )

    all_tokens = [t for doc in train_df["tokens"] for t in doc]
    word_freq = {}
    for token in all_tokens:
        word_freq[token] = word_freq.get(token, 0) + 1

    vocab = [word for word, freq in word_freq.items() if freq >= 5]
    word_to_idx = {word: idx + 1 for idx, word in enumerate(sorted(vocab))}
    word_to_idx["<UNK>"] = 0

    max_sequence_length = int(df["token_count"].max())
    if max_sequence_length > 256:
        max_sequence_length = 256

    labels_sorted = sorted(df["label"].unique().tolist())
    num_classes = len(labels_sorted)

    return PreprocessArtifacts(
        word_to_idx=word_to_idx,
        max_sequence_length=max_sequence_length,
        num_classes=num_classes,
        labels_sorted=labels_sorted,
    )


def texts_to_sequences_and_pad(
    texts: List[List[str]],
    word_to_idx: Dict[str, int],
    max_len: int,
    max_vocab: int | None = None,
) -> np.ndarray:
    sequences = []
    unk_idx = word_to_idx.get("<UNK>", 0)
    for doc_tokens in texts:
        seq = [word_to_idx.get(token, unk_idx) for token in doc_tokens]
        if max_vocab is not None:
            seq = [idx if idx < max_vocab else unk_idx for idx in seq]
        sequences.append(seq)

    padded = np.zeros((len(sequences), max_len), dtype=np.int32)
    for i, seq in enumerate(sequences):
        trunc = seq[:max_len]
        padded[i, : len(trunc)] = trunc
    return padded


def preprocess_text(
    text: str,
    artifacts: PreprocessArtifacts,
    max_len: int | None = None,
    max_vocab: int | None = None,
) -> np.ndarray:
    tokens = tokenize(text)
    length = max_len or artifacts.max_sequence_length
    padded = texts_to_sequences_and_pad([tokens], artifacts.word_to_idx, length, max_vocab=max_vocab)
    return padded
