"""Step 5. The web site. Run:  python app.py   and open http://127.0.0.1:5000"""
import io
import json
import re
import threading
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, abort, redirect, render_template, request, url_for
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

import new_groups
from clustering import LARGE_COLLECTION, MAX_PAPERS, METHODS, PaperClusters, check_papers
from localization import COOKIE, LANGUAGES, language, language_link, tr, tr_message

ROOT = Path(__file__).parent
SITE_MODEL = ROOT / "models" / "site_model.joblib"
PAGE = 25                       # papers on one page
MAX_UPLOAD = MAX_PAPERS
MAX_UPLOAD_MB = 256
MAP_SAMPLE = 2_000
OTHER_NAMES = {"title": ["paper title", "article title", "document title", "name"],
               "abstract": ["summary", "annotation", "description"], "topic": ["label"]}
TOPIC_NAMES = {"astro-ph": "Astrophysics", "cond-mat": "Condensed matter", "cs": "Computer science",
               "eess": "Electrical engineering", "hep-ph": "Particle physics (phenomenology)",
               "hep-th": "Particle physics (theory)", "math": "Mathematics", "physics": "General physics",
               "quant-ph": "Quantum physics", "stat": "Statistics"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
busy = threading.Lock()
upload_progress = {}
state = {"model": None, "name": "", "main": True}     # the collection that is open now


@app.after_request
def remember_language(response):
    chosen = request.args.get("lang")
    if chosen in LANGUAGES:
        response.set_cookie(COOKIE, chosen, max_age=31536000, httponly=True, samesite="Lax")
    return response


@app.template_filter("plain")
def plain(text):
    """Make titles with LaTeX easier to read."""
    return re.sub(r"[${}]|\\(?=[a-zA-Z])", "", text)


def current():
    """The open collection. After the start it is the ArXiv-10 sample."""
    if state["model"] is None:
        if not SITE_MODEL.exists():
            abort(503, "The model is not ready yet. Run 'python experiment.py' first.")
        # joblib files can run code, so only our own file from experiment.py is opened here.
        state.update(model=joblib.load(SITE_MODEL), name="ArXiv-10 sample", main=True, elapsed_seconds=None)
    return state["model"]


def read_table(data):
    """Read a CSV file made by a person: other column names and old Excel files are fine.

    Returns the table and the number of damaged rows that were skipped."""
    damaged = []
    if data.startswith(b"PK"):
        raise ValueError("This is an Excel or Word file. Open it in Excel and choose Save as - CSV.")
    try:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1251")            # ordinary "CSV" from Excel on our computers
        papers = pd.read_csv(io.StringIO(text), sep=None, engine="python",
                             on_bad_lines=damaged.append, nrows=MAX_UPLOAD + 1)
    except Exception as problem:
        raise ValueError("This file cannot be read. It must be a CSV table.") from problem
    if len(damaged) > len(papers) / 5:
        raise ValueError("Too many rows of this file are damaged. Please check how it was saved.")
    papers = papers.loc[:, ~papers.columns.astype(str).str.startswith("Unnamed")]     # empty columns
    papers.columns = [str(column).strip().lower() for column in papers.columns]
    for name, others in OTHER_NAMES.items():
        for other in others:
            if name not in papers and other in papers:
                papers = papers.rename(columns={other: name})
    return papers, len(damaged)


def check_english(papers):
    letters = "".join((papers["title"] + papers["abstract"]).astype(str).head(200))
    latin = len(re.findall("[a-zA-Z]", letters))
    if latin < 0.7 * sum(letter.isalpha() for letter in letters):
        raise ValueError("The papers must be in English. Other languages are not supported yet.")


def draw_map(model):
    """Put every paper on a flat picture: similar papers are placed close together."""
    model.map_rows = slice(None)
    if len(model.papers) > LARGE_COLLECTION:
        rng = np.random.default_rng(42)
        representatives = np.array([rng.choice(np.flatnonzero(model.labels == group))
                                    for group in np.unique(model.labels)])
        remaining = np.setdiff1d(np.arange(len(model.papers)), representatives)
        selected = rng.choice(remaining, MAP_SAMPLE - len(representatives), replace=False)
        model.map_rows = np.sort(np.concatenate([representatives, selected]))
    vectors = model.vectors[model.map_rows]
    if hasattr(vectors, "toarray"):
        if len(model.papers) > LARGE_COLLECTION and vectors.shape[1] > 50:
            # Keep enough dimensions for t-SNE while avoiding a dense TF-IDF matrix.
            vectors = TruncatedSVD(50, random_state=42).fit_transform(vectors)
        else:
            vectors = vectors.toarray()
    perplexity = min(30, (len(vectors) - 1) / 3)
    return TSNE(2, random_state=42, init="pca", metric="cosine", perplexity=perplexity).fit_transform(vectors)


@app.context_processor
def common():
    return {"collection": tr(state["name"]) if state["main"] else state["name"],
            "is_main": state["main"], "lang": language(), "tr": tr,
            "language_link": language_link, "tr_message": tr_message,
            "elapsed_seconds": state.get("elapsed_seconds"),
            "damaged": state.get("damaged", 0), "repeated": state.get("repeated", 0), "methods": METHODS, "topic_names": TOPIC_NAMES}


@app.get("/")
def home():
    model = current()
    return render_template("home.html", model=model, groups=model.groups(),
                           new_groups=new_groups.load() if state["main"] else {})


@app.get("/map.json")
def map_json():
    model = current()
    rows = getattr(model, "map_rows", slice(None))
    points = [[round(float(x), 4), round(float(y), 4), int(group) + 1, int(second) + 1, plain(title)]
              for (x, y), group, second, title in zip(model.map, model.labels[rows], model.second[rows],
                                                      model.papers["title"].iloc[rows])]
    return Response(json.dumps(points), mimetype="application/json")


@app.get("/group/<int:number>")
def group(number):
    model = current()
    if not 1 <= number <= model.k:
        abort(404, "There is no such group.")
    mixed = "mixed" in request.args           # papers of other groups that are also close to this one
    papers = model.papers.assign(main=model.labels + 1, second=model.second + 1)
    total_mixed = int((papers["second"] == number).sum())
    papers = papers[papers["second" if mixed else "main"] == number]
    query = request.args.get("q", "").strip()
    if query:
        found = (papers["title"] + " " + papers["abstract"]).str.contains(query, case=False, regex=False)
        papers = papers[found]
    pages = max(1, -(-len(papers) // PAGE))
    page = min(max(request.args.get("page", 1, int), 1), pages)
    return render_template("group.html", group=model.groups()[number - 1], query=query, found=len(papers),
                           papers=papers.iloc[(page - 1) * PAGE:page * PAGE].to_dict("records"),
                           page=page, pages=pages, names=model.names(), mixed=mixed, total_mixed=total_mixed)


@app.route("/check", methods=["GET", "POST"])
def check():
    model = current()
    title = request.form.get("title", "").strip()[:1000]
    abstract = request.form.get("abstract", "").strip()[:20_000]
    result = error = None
    if request.method == "POST":
        if not title or not abstract:
            error = "Please fill in both the title and the abstract."
        else:
            answer = model.predict(pd.DataFrame([{"title": title, "abstract": abstract}]))
            number = int(answer["group"][0])
            neighbors = [{"title": model.papers["title"].iloc[row], "group": int(model.labels[row]) + 1,
                          "similarity": float(similarity)}
                         for row, similarity in zip(answer["neighbors"][0], answer["similarity"][0])]
            groups, second = model.groups(), int(answer["second"][0])
            result = {"group": groups[number], "second": groups[second] if second >= 0 else None,
                      "fits": bool(answer["fits"][0]), "closeness": float(answer["closeness"][0]), "neighbors": neighbors}
            # New groups are kept only for the main collection.
            if state["main"]:
                result["name"] = new_groups.suggest(title, abstract)
                result["already"] = len(new_groups.load().get(result["name"], []))
    return render_template("check.html", title=title, abstract=abstract, result=result, error=error,
                           names=model.names(), threshold=model.threshold)


@app.post("/new-group")
def add_to_new_group():
    try:
        name = new_groups.add(request.form.get("name", ""), request.form.get("title", "")[:1000],
                              request.form.get("abstract", "")[:20_000])
    except ValueError as problem:
        return render_template("error.html", text=str(problem)), 400
    return redirect(url_for("new_group", name=name))


@app.get("/new-group")
def new_group():
    name = request.args.get("name", "")
    groups = new_groups.load()
    if name not in groups:
        abort(404, "There is no such group.")
    return render_template("new_group.html", name=name, papers=groups[name])


@app.post("/new-group/delete")
def delete_new_group():
    new_groups.delete(request.form.get("name", ""))
    return redirect(url_for("home"))


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html", error=None, limit=MAX_UPLOAD, limit_mb=MAX_UPLOAD_MB)
    if not busy.acquire(blocking=False):
        return render_template("upload.html", error="Another file is being processed. Please wait.",
                               limit=MAX_UPLOAD, limit_mb=MAX_UPLOAD_MB), 409
    progress_id = None

    def report(percent, stage):
        if progress_id:
            upload_progress[progress_id] = {"percent": percent, "stage": stage}

    try:
        started = perf_counter()
        file = request.files.get("file")
        candidate = request.form.get("progress_id", "")
        if re.fullmatch(r"[a-f0-9-]{36}", candidate):
            progress_id = candidate
        report(10, "Reading the CSV file…")
        if not file or not file.filename:
            raise ValueError("Please choose a CSV file.")
        papers, damaged = read_table(file.read())
        if len(papers) > MAX_UPLOAD:
            raise ValueError(f"Too many rows: {len(papers)}. The limit of the site is {MAX_UPLOAD}.")
        rows = len(papers)
        papers = check_papers(papers)
        check_english(papers)
        wanted = request.form.get("k", "").strip()
        if wanted and not wanted.isdigit():
            raise ValueError("The number of groups must be a whole number.")
        model = PaperClusters().fit(papers, request.form.get("method", "combined"),
                                    int(wanted) if wanted else None, progress=report if progress_id else None)
        report(95, "Drawing the map…")
        model.map = draw_map(model)
        state.update(model=model, name=file.filename, main=False, damaged=damaged,
                     repeated=rows - len(papers), elapsed_seconds=perf_counter() - started)
        return redirect(url_for("home"))
    except ValueError as problem:
        return render_template("upload.html", error=str(problem), limit=MAX_UPLOAD, limit_mb=MAX_UPLOAD_MB), 400
    finally:
        upload_progress.pop(progress_id, None)
        busy.release()


@app.get("/upload/progress/<uuid:progress_id>")
def progress_status(progress_id):
    status = upload_progress.get(str(progress_id))
    if status:
        return {**status, "stage": tr_message(status["stage"])}, 200, {"Cache-Control": "no-store"}
    return "", 204, {"Cache-Control": "no-store"}


@app.post("/reset")
def reset():
    if not busy.acquire(blocking=False):
        return render_template("error.html", text="A collection is being processed. Please wait."), 409
    try:
        state["model"] = None
    finally:
        busy.release()
    return redirect(url_for("home"))


@app.get("/export.csv")
def export():
    model = current()
    table = model.papers.copy()
    table.insert(0, "group_number", model.labels + 1)
    table.insert(1, "second_group", [int(g) + 1 if g >= 0 else "" for g in model.second])
    table.insert(2, "group_keywords", [", ".join(model.keywords[int(g)]) for g in model.labels])
    if state["main"]:
        added = [{"group_number": "new", "group_keywords": name, **paper}
                 for name, papers in new_groups.load().items() for paper in papers]
        table = pd.concat([table.astype(object), pd.DataFrame(added)], ignore_index=True).fillna("")
    for column in table.select_dtypes(exclude="number"):
        # A cell that starts with = + - @ would be run by Excel as a formula.
        table[column] = table[column].astype(str).str.replace(r"^([=+\-@])", r"'\1", regex=True)
    def csv_chunks():
        yield "\ufeff"
        for start in range(0, len(table), 2_000):
            yield table.iloc[start:start + 2_000].to_csv(index=False, header=start == 0)

    return Response(csv_chunks(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=groups.csv"})


@app.get("/results")
def results():
    def read(name):
        path = ROOT / "results" / f"{name}.csv"
        return pd.read_csv(path).to_dict("records") if path.exists() else []
    return render_template("results.html", **{name: read(name) for name in
                           ("comparison", "unknown_far", "unknown_near", "topics_vs_groups", "groups")})


@app.get("/about")
def about():
    return render_template("about.html")


@app.errorhandler(404)
@app.errorhandler(413)
@app.errorhandler(503)
def problem(error):
    text = f"The file is too big: the limit is {MAX_UPLOAD_MB} MiB." if error.code == 413 else error.description
    return render_template("error.html", text=text), error.code


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=5000)
