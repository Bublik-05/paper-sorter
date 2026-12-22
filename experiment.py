"""Step 4. Compare the methods, save the tables and the ready model for the site.

The topic labels (astro-ph, cs, ...) are NEVER given to the models.
They are used only here, to measure how well the groups match the real topics.

Run:  python experiment.py        (about 10-20 minutes on an ordinary computer)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize

import clustering
from clustering import LSA_WEIGHT, METHODS, PaperClusters, Vectorizer, check_papers, join_text

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
TOPICS = 10
REPEATS = 5

# The neural network is slow, so every text is encoded only once.
_embed, _cache = clustering.embed, {}


def cached_embed(texts):
    new = [text for text in dict.fromkeys(texts) if text not in _cache]
    if new:
        _cache.update(zip(new, _embed(new)))
    return np.array([_cache[text] for text in texts])


clustering.embed = cached_embed


def read(name):
    return check_papers(pd.read_csv(ROOT / "data" / f"{name}.csv"))


def save(table, name):
    table.to_csv(RESULTS / f"{name}.csv", index=False)
    print(f"\n--- {name} ---\n{table.round(3).to_string(index=False)}", flush=True)


def tune_weight(train, validation):
    """How much should LSA matter next to MiniLM? Decided on validation papers only."""
    a, b = join_text(train), join_text(validation)
    lsa = Vectorizer("lsa")
    lsa_a, lsa_b = lsa.fit_transform(a), lsa.transform(b)
    mini_a, mini_b = cached_embed(a), cached_embed(b)
    rows = []
    for weight in (0, 0.25, 0.5, 0.75, 1, 1.5):
        x = normalize(np.hstack([mini_a, weight * lsa_a]))
        y = normalize(np.hstack([mini_b, weight * lsa_b]))
        scores = [adjusted_rand_score(validation["topic"],
                                      KMeans(TOPICS, n_init=10, random_state=seed).fit(x).predict(y))
                  for seed in range(3)]
        rows.append({"lsa_weight": weight, "validation_ari": np.mean(scores)})
    save(pd.DataFrame(rows), "tuning")


def compare_methods(train, test):
    """Final numbers: learn on parts of train, measure on test papers never seen before."""
    rows, stability = [], []
    for method in METHODS:
        scores, test_labels = [], []
        for seed in range(REPEATS):
            part = train.sample(frac=0.8, random_state=seed)      # another sample every time
            vectorizer = Vectorizer(method)
            vectors = vectorizer.fit_transform(join_text(part))
            kmeans = KMeans(TOPICS, n_init=10, random_state=seed).fit(vectors)
            labels = kmeans.predict(vectorizer.transform(join_text(test)))
            test_labels.append(labels)
            scores.append((adjusted_rand_score(test["topic"], labels),
                           normalized_mutual_info_score(test["topic"], labels)))
        pairs = [adjusted_rand_score(test_labels[i], test_labels[j])
                 for i in range(REPEATS) for j in range(i)]
        ari, nmi = np.array(scores).T
        auto = PaperClusters().fit(train, method)
        auto_ari = adjusted_rand_score(test["topic"], auto.predict(test)["group"])
        rows.append({"method": METHODS[method], "ari": ari.mean(), "ari_std": ari.std(),
                     "nmi": nmi.mean(), "stability": np.mean(pairs),
                     "auto_k": auto.k, "auto_ari": auto_ari})
        stability.append(auto.k_table.assign(method=method))
    save(pd.DataFrame(rows), "comparison")
    save(pd.concat(stability), "k_search")


def check_unknown(train, test, outside):
    """Does the model notice papers that do not belong to the collection?"""
    rows = []
    for method in METHODS:
        model = PaperClusters().fit(train, method, TOPICS)
        rows.append({"method": METHODS[method],
                     "false_alarms": 1 - model.predict(test)["fits"].mean(),
                     "far_fields_found": 1 - model.predict(outside)["fits"].mean()})
    save(pd.DataFrame(rows), "unknown_far")

    # Harder: remove one arXiv topic from training and check whether it is noticed.
    rows = []
    for topic in sorted(train["topic"].unique()):
        model = PaperClusters().fit(train[train["topic"] != topic], "combined", TOPICS - 1)
        found = 1 - model.predict(test[test["topic"] == topic])["fits"].mean()
        rows.append({"hidden_topic": topic, "found": found})
    save(pd.DataFrame(rows), "unknown_near")


def check_second_group(train, validation):
    """Is the second group useful? The share of mixed papers is chosen on validation papers."""
    model = PaperClusters().fit(train, "combined", TOPICS)
    home = pd.crosstab(model.papers["topic"], model.labels).idxmax(axis=1)   # usual group of a topic
    vectors = model.vectorizer.transform(join_text(validation))
    first, usual = model.kmeans.predict(vectors), validation["topic"].map(home).to_numpy()
    rows = []
    for share in (0.05, 0.1, 0.15, 0.2, 0.3):
        second, difference = model.two_nearest(vectors)
        mixed = difference <= np.quantile(model.two_nearest(model.vectors)[1], share)
        rows.append({"share": share, "mixed_first_right": np.mean(first[mixed] == usual[mixed]),
                     "mixed_second_right": np.mean(second[mixed] == usual[mixed]),
                     "clear_first_right": np.mean(first[~mixed] == usual[~mixed])})
    save(pd.DataFrame(rows), "second_group")


def save_site_model(train, test):
    model = PaperClusters().fit(train, "combined", TOPICS)
    groups = model.predict(test)["group"]
    table = pd.crosstab(test["topic"], groups + 1)
    table.columns = [f"group {c}" for c in table.columns]
    save(table.reset_index(), "topics_vs_groups")
    save(pd.DataFrame(model.groups()), "groups")
    model.map = TSNE(2, random_state=42, init="pca", metric="cosine").fit_transform(model.vectors)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "site_model.joblib", compress=3)
    (RESULTS / "info.json").write_text(json.dumps(
        {"train": len(train), "test": len(test), "topics": TOPICS, "lsa_weight": LSA_WEIGHT}, indent=2))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    train, validation, test = read("train"), read("validation"), read("test")
    outside = check_papers(pd.read_csv(ROOT / "data" / "outside_examples.csv"))
    tune_weight(train, validation)
    compare_methods(train, test)
    check_unknown(train, test, outside)
    check_second_group(train, validation)
    save_site_model(train, test)
