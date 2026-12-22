import json
import re
from pathlib import Path
from urllib.parse import urlencode

from flask import request


LANGUAGES = ("en", "ru")
COOKIE = "paper_sorter_language"
with (Path(__file__).parent / "translations_ru.json").open(encoding="utf-8") as stream:
    RUSSIAN = json.load(stream)


def language():
    chosen = request.args.get("lang")
    if chosen in LANGUAGES:
        return chosen
    saved = request.cookies.get(COOKIE)
    return saved if saved in LANGUAGES else "en"


def tr(message, **values):
    translated = RUSSIAN.get(message, message) if language() == "ru" else message
    return translated.format(**values) if values else translated


def language_link(code):
    params = request.args.to_dict(flat=False)
    params["lang"] = [code]
    return "?" + urlencode(params, doseq=True)


def tr_message(message):
    """Translate fixed and parameterized messages returned by the model."""
    if language() == "ru":
        patterns = (
            (r"Too many rows: (\d+)\. The limit of the site is (\d+)\.",
             "Too many rows: {count}. The limit of the site is {limit}.", ("count", "limit")),
            (r"Too many papers: the limit is (\d+)\.",
             "Too many papers: the limit is {limit}.", ("limit",)),
            (r"Choose between 2 and (\d+) groups\.",
             "Choose between 2 and {limit} groups.", ("limit",)),
            (r"The file is too big: the limit is (\d+) MiB\.",
             "The file is too big: the limit is {limit} MiB.", ("limit",)),
            (r"Encoding papers \(([\d,]+) of ([\d,]+)\)…",
             "Encoding papers ({count} of {total})…", ("count", "total")),
        )
        for pattern, template, keys in patterns:
            match = re.fullmatch(pattern, message)
            if match:
                return tr(template, **dict(zip(keys, match.groups())))
    return tr(message)
