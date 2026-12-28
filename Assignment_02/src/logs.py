"""HDFS_v1 loading, tokenization and sequence classifier."""
from pathlib import Path
import re
import zipfile
import pandas as pd
import numpy as np
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.model_selection import train_test_split
from src.common import SEED

def parse_events(value):
    tokens = re.split(r"[\s,]+", str(value).strip().strip("[]").strip())
    tokens = [t.strip("'\"") for t in tokens]
    if any(not re.fullmatch(r"E\d+", t) for t in tokens):
        raise ValueError("Expected event IDs like E5 E22 E9 or [E5,E22,E9]")
    return tuple(tokens)

def load_hdfs(folder="data"):
    folder = Path(folder)
    def read(name, cols):
        if (folder/"HDFS_v1.zip").exists():
            with zipfile.ZipFile(folder/"HDFS_v1.zip") as z:
                with z.open("preprocessed/"+name) as f:
                    return pd.read_csv(f, usecols=cols)
        return pd.read_csv(folder/"preprocessed"/name, usecols=cols)

    traces = read("Event_traces.csv", ["BlockId","Features"])
    labels = read("anomaly_label.csv", ["BlockId","Label"])
    templates = read("HDFS.log_templates.csv", ["EventId","EventTemplate"])
    full = traces.merge(labels, on="BlockId", validate="one_to_one")
    assert len(full)==len(traces)==len(labels)
    full["y"] = full.Label.map({"Normal":0,"Anomaly":1})
    assert full.y.notna().all()
    sample, _ = train_test_split(full, train_size=150_000, stratify=full.y,
                                 random_state=SEED)
    return sample.reset_index(drop=True), templates.set_index("EventId").EventTemplate.to_dict()

def counts(rows, vocab):
    x = np.zeros((len(rows), len(vocab)), dtype=np.float64)
    for i, row in enumerate(rows):
        for event in row:
            if event in vocab:
                x[i,vocab[event]-2] += 1
    return x

class LogGRU(nn.Module):
    def __init__(self, size, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(size, 16, padding_idx=0)
        self.gru = nn.GRU(16, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, final = self.gru(packed)
        return self.head(final[-1]).squeeze(1)

