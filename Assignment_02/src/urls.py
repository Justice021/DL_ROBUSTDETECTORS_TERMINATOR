"""Offline URL classification. No URL is opened or resolved."""
import re
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.common import best_threshold, SEED

class URLCNN(nn.Module):
    def __init__(self, size, kernel=5):
        super().__init__()
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(128, 1))

    def forward(self, x, lengths):
        z = self.embedding(x).transpose(1, 2)
        h = torch.relu(self.conv(z))
        # Suppress responses to windows made entirely of padding.
        valid = torch.arange(h.size(2), device=x.device) < lengths.to(x.device)[:, None]
        pooled = h.masked_fill(~valid[:, None, :], 0).amax(dim=2)
        return self.head(pooled).squeeze(1)

def normalize(s):
    return re.sub(r"^(?:https?://)?(?:www\.)?", "", s.lower()).removesuffix("/")

def fit_baseline(train, y, valid, valid_y, grid=(.1, 1, 10)):
    # A train-only vocabulary cap keeps memory and serialized size predictable.
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3,5),
        lowercase=False, max_features=100_000, min_df=3, dtype=np.float32)
    x = vectorizer.fit_transform(train)
    v = vectorizer.transform(valid)
    best = -1
    scores = {}
    for c in grid:
        lr = LogisticRegression(C=c, class_weight="balanced", random_state=SEED,
                                solver="liblinear", max_iter=300)
        lr.fit(x, y)
        prob = lr.predict_proba(v)[:,1]
        ap = average_precision_score(valid_y, prob)
        print(f"C {c:4g}     validation AP {ap:.7f}", flush=True)
        scores[str(c)] = ap
        if ap > best:
            best = ap
            model = lr
            threshold = best_threshold(valid_y, prob)
    return vectorizer, model, threshold, scores

def defang(s):
    """Render strings as inert text, including in exported notebook output."""
    return s.replace(":", "[:]").replace(".", "[.]").replace("/", "[/]")

