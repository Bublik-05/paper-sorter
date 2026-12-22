"""Step 3. Turn papers into numbers, group them with K-Means, describe the groups."""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from text_cleaning import lemma, remove_latex, tokenize

MINILM_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM_FOLDER = Path(__file__).parent / "models" / "minilm"

METHODS = {
    "tfidf": "TF-IDF (baseline)",
    "lsa": "Cleaning + TF-IDF + LSA",
    "minilm": "MiniLM sentence embeddings",
    "combined": "MiniLM + LSA",
}
LSA_WEIGHT = 0.75       # chosen on the validation papers, see results/tuning.csv
LSA_SIZE = 50
NEIGHBORS = 5
MIXED_SHARE = 0.15       # share of papers "between two groups", see results/second_group.csv
MAX_PAPERS = 100_000
MAX_GROUPS = 50
LARGE_COLLECTION = 5_000
VECTOR_FIT_SAMPLE = 20_000
CALIBRATION_SAMPLE = 512


def check_papers(papers):
    """Keep only usable rows and explain the problem if the table is wrong."""
    if not {"title", "abstract"} <= set(papers.columns):
        raise ValueError("The table must have the columns 'title' and 'abstract'.")
    papers = papers.copy()
    for column in ("title", "abstract"):
        papers[column] = (papers[column].fillna("").astype(str)
                          .str.replace(r"\s+", " ", regex=True).str.strip())
    papers = papers[(papers["title"] != "") & (papers["abstract"] != "")]
    papers = papers.drop_duplicates(["title", "abstract"]).reset_index(drop=True)
    if len(papers) < 10:
        raise ValueError("At least 10 different papers with a title and an abstract are needed.")
    if len(papers) > MAX_PAPERS:
        raise ValueError(f"Too many papers: the limit is {MAX_PAPERS}.")
    return papers


def join_text(papers):
    return (papers["title"] + ". " + papers["abstract"]).tolist()


@lru_cache(maxsize=1)
def minilm():
    """Load the ready neural network. It is downloaded once (about 90 MB)."""
    from sentence_transformers import SentenceTransformer
    if not (MINILM_FOLDER / "model.safetensors").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(MINILM_NAME, revision=MINILM_REVISION, local_dir=MINILM_FOLDER,
                          allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*"])
    return SentenceTransformer(str(MINILM_FOLDER), device="cpu", local_files_only=True)


def embed(texts, progress=None):
    if progress:
        progress(30, "Preparing MiniLM…")
    model = minilm()
    cleaned = [remove_latex(text) for text in texts]
    options = dict(batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    if progress is None:
        return model.encode(cleaned, **options)
    batches = []
    for start in range(0, len(cleaned), 512):
        end = min(start + 512, len(cleaned))
        batches.append(model.encode(cleaned[start:end], **options))
        progress(30 + 35 * end // len(cleaned), f"Encoding papers ({end:,} of {len(cleaned):,})…")
    return np.concatenate(batches, axis=0)


class Vectorizer:
    """Text -> numbers. fit_transform() learns, transform() only applies."""

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError("Unknown method.")
        self.method = method

    def fit_transform(self, texts, progress=None):
        large = len(texts) > LARGE_COLLECTION
        fit_texts = texts
        if len(texts) > VECTOR_FIT_SAMPLE:
            rows = np.random.default_rng(42).choice(len(texts), VECTOR_FIT_SAMPLE, replace=False)
            fit_texts = [texts[row] for row in rows]
        dtype = np.float32 if large else np.float64
        if self.method == "tfidf":
            self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                         max_features=15_000, sublinear_tf=True, dtype=dtype)
            if fit_texts is not texts:
                self.tfidf.fit(fit_texts)
                return self.tfidf.transform(texts)
            return self.tfidf.fit_transform(texts)
        if self.method in ("lsa", "combined"):
            many = len(texts) >= 50
            self.tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                         min_df=3 if many else 1, max_df=0.5 if many else 1.0,
                                         max_features=15_000, sublinear_tf=True, dtype=dtype)
            words = self.tfidf.fit_transform(fit_texts)
            self.svd = TruncatedSVD(min(LSA_SIZE, min(words.shape) - 1), random_state=42).fit(words)
        return self.transform(texts, progress)

    def transform(self, texts, progress=None):
        if self.method == "tfidf":
            return self.tfidf.transform(texts)
        if self.method == "minilm":
            return embed(texts, progress) if progress else embed(texts)
        lsa = normalize(self.svd.transform(self.tfidf.transform(texts)))
        if self.method == "lsa":
            return lsa
        semantic = embed(texts, progress) if progress else embed(texts)
        return normalize(np.hstack([semantic, LSA_WEIGHT * lsa]))


def choose_k(vectors):
    """Try several numbers of groups and keep the best Silhouette.

    For a big collection the search starts from 5. With k = 2 the Silhouette is
    highest, but the answer is useless: "computer science" and "physics".
    """
    n = vectors.shape[0]
    if n > LARGE_COLLECTION:
        rows = np.random.default_rng(42).choice(n, 3000, replace=False)
        vectors = vectors[rows]
    first = 5 if n >= 200 else 2
    last = min(15, max(first, n // 5))
    rows = []
    for k in range(first, last + 1):
        labels = KMeans(k, n_init=5, random_state=42).fit_predict(vectors)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(vectors, labels, metric="cosine",
                                 sample_size=min(n, 3000), random_state=42)
        rows.append({"k": k, "silhouette": float(score)})
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("The texts are too similar to choose a number of groups.")
    return int(table.loc[table["silhouette"].idxmax(), "k"]), table


def nearest(vectors, collection, count):
    """Cosine similarity with the most similar papers: (similarities, row numbers)."""
    size = collection.shape[0]
    batch_size = max(1, 2_000_000 // size)
    scores, neighbors = [], []
    transposed = collection.T
    for start in range(0, vectors.shape[0], batch_size):
        similarity = vectors[start:start + batch_size] @ transposed
        similarity = similarity.toarray() if hasattr(similarity, "toarray") else np.asarray(similarity)
        candidates = np.argpartition(-similarity, count - 1, axis=1)[:, :count]
        values = np.take_along_axis(similarity, candidates, axis=1)
        order = np.argsort(-values, axis=1)
        scores.append(np.take_along_axis(values, order, axis=1))
        neighbors.append(np.take_along_axis(candidates, order, axis=1))
    return np.vstack(scores), np.vstack(neighbors)


def find_keywords(texts, labels, count=8):
    """Words that are frequent inside a group and rare outside it."""
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2), min_df=3 if len(texts) >= 50 else 1,
                                 max_features=20_000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()

    # Show "learning" and not "learn": take the most common spelling of each lemma.
    spelling = {}
    for word, number in Counter(re.findall(r"[a-z]{3,}", " ".join(map(remove_latex, texts)).lower())).most_common():
        spelling.setdefault(lemma(word), word)

    result = {}
    for group in np.unique(labels):
        inside = np.asarray(matrix[labels == group].mean(axis=0)).ravel()
        outside = np.asarray(matrix[labels != group].mean(axis=0)).ravel()
        chosen = []
        for i in np.argsort(outside - inside)[:80]:
            words = set(terms[i].split())
            # "neural network" already contains "neural": do not repeat words.
            if any(words & set(other.split()) for other in chosen):
                continue
            chosen.append(terms[i])
            if len(chosen) == count:
                break
        result[int(group)] = [" ".join(spelling.get(w, w) for w in term.split()) for term in chosen]
    return result


class PaperClusters:
    """The whole model: vectors + K-Means + keywords + "no suitable group" check."""

    def fit(self, papers, method="combined", k=None, progress=None):
        self.papers = check_papers(papers)
        self._group_summary = None
        large = len(self.papers) > LARGE_COLLECTION
        if k is not None and not 2 <= k <= min(MAX_GROUPS, len(self.papers) - 1):
            raise ValueError(f"Choose between 2 and {min(MAX_GROUPS, len(self.papers) - 1)} groups.")
        self.method = method
        texts = join_text(self.papers)
        self.vectorizer = Vectorizer(method)
        if progress:
            progress(20, "Preparing text and computing document vectors…")
        self.vectors = self.vectorizer.fit_transform(texts, progress)
        if progress:
            progress(68, "Finding research groups…")
        self.k_table = None
        if k is None:
            k, self.k_table = choose_k(self.vectors)
        estimator = (MiniBatchKMeans(k, n_init=3, batch_size=2048, random_state=42)
                     if large else KMeans(k, n_init=20, random_state=42))
        self.kmeans = estimator.fit(self.vectors)
        self.labels = self.kmeans.labels_
        if progress:
            progress(80, "Finding group keywords…")
        rng = np.random.default_rng(42)
        if large:
            samples = []
            for group in np.unique(self.labels):
                members = np.flatnonzero(self.labels == group)
                samples.append(rng.choice(members, min(300, len(members)), replace=False))
            keywords_rows = np.concatenate(samples)
            self.keywords = find_keywords([texts[row] for row in keywords_rows], self.labels[keywords_rows])
        else:
            self.keywords = find_keywords(texts, self.labels)

        # How similar is an ordinary paper to its neighbours? The least similar 5%
        # give the border: a new paper below it does not fit the collection.
        count = min(NEIGHBORS, len(texts) - 1)
        if progress:
            progress(88, "Checking similarity between papers…")
        queries = (rng.choice(len(texts), CALIBRATION_SAMPLE, replace=False)
                   if large else np.arange(len(texts)))
        similarity, rows = nearest(self.vectors[queries], self.vectors, count + 1)
        self.closeness = np.array([
            scores[neighbors != query][:count].mean()
            for query, scores, neighbors in zip(queries, similarity, rows)
        ])
        self.threshold = float(np.quantile(self.closeness, 0.05))
        self.find_mixed()
        return self

    def find_mixed(self):
        """Some papers stand between two groups. Remember how small the difference
        between the two nearest groups is for the 15% most doubtful papers."""
        self.mixed_border = float(np.quantile(self.two_nearest(self.vectors)[1], MIXED_SHARE))
        self.second = self.second_group(self.vectors)

    def two_nearest(self, vectors):
        """Number of the second nearest group and how much farther it is than the first."""
        distance = self.kmeans.transform(vectors)
        order = np.argsort(distance, axis=1)
        nearest_two = np.take_along_axis(distance, order[:, :2], axis=1)
        return order[:, 1], nearest_two[:, 1] - nearest_two[:, 0]

    def second_group(self, vectors):
        """The second group of a mixed paper, or -1 if the paper has one clear group."""
        group, difference = self.two_nearest(vectors)
        return np.where(difference <= self.mixed_border, group, -1)

    @property
    def k(self):
        return self.kmeans.n_clusters

    def predict(self, papers):
        """Groups for new papers. The model does not learn here."""
        vectors = self.vectorizer.transform(join_text(papers))
        similarity, rows = nearest(vectors, self.vectors, min(NEIGHBORS, len(self.papers)))
        closeness = similarity.mean(axis=1)
        return {"group": self.kmeans.predict(vectors), "closeness": closeness,
                "fits": closeness >= self.threshold, "second": self.second_group(vectors),
                "neighbors": rows, "similarity": similarity}

    def names(self):
        """{1: "stars / galaxies / stellar", ...}"""
        return {group + 1: " / ".join(self.keywords.get(group, [])[:3]) or f"Group {group + 1}"
                for group in range(self.k)}

    def groups(self):
        """One row per group: size, keywords and the most typical papers."""
        cached = getattr(self, "_group_summary", None)
        if cached is not None:
            return cached
        distance = self.kmeans.transform(self.vectors)
        names = self.names()
        rows = []
        for group in range(self.k):
            members = np.flatnonzero(self.labels == group)
            typical = members[np.argsort(distance[members, group])[:3]]
            row = {"group": group + 1, "papers": len(members),
                   "name": names[group + 1],
                   "keywords": ", ".join(self.keywords.get(group, [])),
                   "typical": self.papers["title"].iloc[typical].tolist()}
            if "topic" in self.papers:
                shares = self.papers["topic"].iloc[members].value_counts(normalize=True).head(2)
                row["topics"] = ", ".join(f"{name} {share:.0%}" for name, share in shares.items())
            rows.append(row)
        self._group_summary = rows
        return rows
