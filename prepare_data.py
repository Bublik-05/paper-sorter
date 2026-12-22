"""Step 1. Take a small balanced sample from ArXiv-10 and split it in three parts.

train      - the models learn on these papers
validation - used to choose settings (for example the weight of LSA)
test       - used ONCE, for the final numbers in the report

Run:  python prepare_data.py --source ../ML/ArXiv-10.csv
"""
import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
TRAIN, VALIDATION, TEST = 500, 200, 200     # papers per topic


def load_source(path):
    papers = pd.read_csv(path).rename(columns={"label": "topic"})
    papers = papers.drop_duplicates("abstract")
    # Very short abstracts are placeholders such as "We describe one."
    return papers[papers["abstract"].str.len() >= 200]


def split(papers):
    # The file is sorted by topic, so it must be shuffled first.
    papers = papers.sample(frac=1, random_state=1)
    number = papers.groupby("topic").cumcount()      # 0, 1, 2... inside each topic
    a, b, c = TRAIN, TRAIN + VALIDATION, TRAIN + VALIDATION + TEST
    return {
        "train": papers[number < a],
        "validation": papers[(number >= a) & (number < b)],
        "test": papers[(number >= b) & (number < c)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=Path(__file__).parent.parent / "ML" / "ArXiv-10.csv")
    parts = split(load_source(parser.parse_args().source))
    DATA.mkdir(exist_ok=True)
    for name, part in parts.items():
        # Shuffle again so that the topics are mixed inside the file.
        part = part.sample(frac=1, random_state=2)[["title", "abstract", "topic"]]
        part.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8")
        print(f"{name}: {len(part)} papers, {part['topic'].nunique()} topics")
