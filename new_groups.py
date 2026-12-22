"""New groups for papers from areas that are not in the collection.

The 10 main groups never change. If a paper does not fit any of them, the program
suggests a name from fields.txt, and the user decides whether to create the group.
Nothing is trained here: MiniLM compares the meaning of the paper with every name.
"""
import json
import threading
from functools import lru_cache
from pathlib import Path

import clustering

ROOT = Path(__file__).parent
FIELDS = ROOT / "fields.txt"                    # one name per line, easy to extend
SAVED = ROOT / "saved" / "new_groups.json"      # the groups survive a restart
lock = threading.Lock()


def load():
    """{"Law": [{"title": ..., "abstract": ...}, ...], ...}"""
    return json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}


def save(groups):
    SAVED.parent.mkdir(exist_ok=True)
    temporary = SAVED.with_suffix(".tmp")
    temporary.write_text(json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(SAVED)


@lru_cache(maxsize=8)
def name_vectors(names):
    return clustering.embed(list(names))


def suggest(title, abstract):
    """The name that is closest in meaning: from fields.txt or from the groups made by the user."""
    fields = [line.strip() for line in FIELDS.read_text(encoding="utf-8").splitlines() if line.strip()]
    names = tuple(dict.fromkeys(list(load()) + fields))
    similarity = name_vectors(names) @ clustering.embed([f"{title}. {abstract}"])[0]
    return names[int(similarity.argmax())]


def add(name, title, abstract):
    """Put a paper into a new group. The group is created if it does not exist."""
    name, title, abstract = (" ".join(text.split()) for text in (name, title, abstract))
    if not name or len(name) > 40:
        raise ValueError("The group name must have from 1 to 40 characters.")
    if not title or not abstract:
        raise ValueError("Please fill in both the title and the abstract.")
    with lock:
        groups = load()
        name = next((old for old in groups if old.casefold() == name.casefold()), name)
        paper = {"title": title, "abstract": abstract}
        if paper not in groups.setdefault(name, []):
            groups[name].append(paper)
        save(groups)
    return name


def delete(name):
    with lock:
        groups = load()
        groups.pop(name, None)
        save(groups)
