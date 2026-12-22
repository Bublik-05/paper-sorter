"""Run:  python -m unittest -v"""
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import app as site
import new_groups
from clustering import PaperClusters, check_papers
from text_cleaning import remove_latex, tokenize

DATA = Path(__file__).parent / "data"


def sample(per_topic=15, topics=("astro-ph", "quant-ph", "stat")):
    papers = pd.read_csv(DATA / "train.csv")
    return pd.concat([papers[papers["topic"] == t].head(per_topic) for t in topics])


class Cleaning(unittest.TestCase):
    def test_latex_and_stop_words(self):
        self.assertEqual(remove_latex(r"mass $10^5 M_\odot$ of \emph stars"), "mass of stars")
        self.assertEqual(tokenize("We show which galaxies have networks"), ["galaxy", "network"])


class Data(unittest.TestCase):
    def test_parts_do_not_overlap(self):
        a, b, c = [set(pd.read_csv(DATA / f"{n}.csv")["abstract"]) for n in ("train", "validation", "test")]
        self.assertFalse(a & b or a & c or b & c)


class Model(unittest.TestCase):
    def test_topics_are_not_used_for_learning(self):
        papers = sample()
        a = PaperClusters().fit(papers, "lsa", 3)
        b = PaperClusters().fit(papers.assign(topic="same"), "lsa", 3)
        self.assertEqual(a.labels.tolist(), b.labels.tolist())

    def test_prediction_does_not_change_the_model(self):
        papers = sample()
        for method in ("tfidf", "lsa", "minilm", "combined"):
            with self.subTest(method):
                model = PaperClusters().fit(papers, method, 3)
                before = model.kmeans.cluster_centers_.copy()
                answer = model.predict(check_papers(papers))
                self.assertEqual(answer["group"].tolist(), model.labels.tolist())
                self.assertTrue((before == model.kmeans.cluster_centers_).all())

    def test_far_paper_is_noticed(self):
        model = PaperClusters().fit(sample(60), "combined", 3)
        bread = pd.read_csv(DATA / "outside_examples.csv").query("field == 'cooking'")
        self.assertFalse(model.predict(bread)["fits"][0])

    def test_second_group(self):
        model = PaperClusters().fit(sample(), "lsa", 3)
        mixed = model.second >= 0
        self.assertTrue(0 < mixed.mean() < 0.3)
        self.assertFalse((model.second == model.labels).any())

    def test_bad_tables(self):
        with self.assertRaises(ValueError):
            check_papers(pd.DataFrame({"text": ["a"]}))
        with self.assertRaises(ValueError):
            check_papers(pd.DataFrame({"title": ["a"] * 50, "abstract": ["b"] * 50}))


class Site(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(setattr, new_groups, "SAVED", new_groups.SAVED)
        new_groups.SAVED = Path(folder.name) / "new_groups.json"      # do not touch the real file
        self.client = site.app.test_client()
        model = PaperClusters().fit(sample(), "lsa", 3)
        model.map = site.draw_map(model)
        site.state.update(model=model, name="test", main=True)

    def test_pages(self):
        for page in ("/", "/map.json", "/group/1", "/group/1?q=star&page=9", "/group/1?mixed=1", "/check", "/upload",
                     "/results", "/about", "/export.csv"):
            with self.subTest(page):
                self.assertEqual(self.client.get(page).status_code, 200)
        self.assertEqual(self.client.get("/group/99").status_code, 404)

    def test_check_paper(self):
        text = self.client.post("/check", data={"title": "Stars", "abstract": "Bright stars in a galaxy <b>x</b>"}).text
        self.assertIn("Closest papers", text)
        self.assertIn(f"1. {site.state['model'].names()[1]}</a>", self.client.post("/check", data=dict(
            zip(("title", "abstract"), site.state["model"].papers.loc[site.state["model"].labels == 0, ["title", "abstract"]].iloc[0]))).text)
        self.assertNotIn("<b>x</b>", text)
        self.assertIn("Please fill in", self.client.post("/check", data={"title": "a"}).text)

    def test_user_can_disagree(self):
        star = site.state["model"].papers.iloc[0]
        text = self.client.post("/check", data={"title": star["title"], "abstract": star["abstract"]}).text
        self.assertNotIn("does not fit", text)
        self.assertIn("Not the right group?", text)

    def test_new_group(self):
        model = PaperClusters().fit(sample(60), "combined", 3)
        model.map = site.draw_map(model)
        site.state["model"] = model
        before = model.labels.copy()
        law = pd.read_csv(DATA / "outside_examples.csv").query("field == 'law'").iloc[0]
        paper = {"title": law["title"], "abstract": law["abstract"]}
        self.assertIn("new area: <b>Law</b>", self.client.post("/check", data=paper).text)

        for name in ("Law", " law "):                                  # the second time changes nothing
            self.assertEqual(self.client.post("/new-group", data={**paper, "name": name}).status_code, 302)
        self.assertEqual(new_groups.load(), {"Law": [paper]})
        self.assertIn("your group <b>Law</b>", self.client.post("/check", data=paper).text)
        self.assertIn("New groups", self.client.get("/").text)
        self.assertIn(law["title"], self.client.get("/new-group?name=Law").text)
        self.assertIn(law["title"], self.client.get("/export.csv").text)
        self.assertTrue((before == site.state["model"].labels).all())  # old papers stay where they were

        self.assertEqual(self.client.post("/new-group", data={**paper, "name": " "}).status_code, 400)
        self.client.post("/new-group/delete", data={"name": "Law"})
        self.assertEqual(self.client.get("/new-group?name=Law").status_code, 404)

    def test_upload(self):
        def send(data, k="3"):
            return self.client.post("/upload", data={"file": (io.BytesIO(data), "my.csv"), "method": "lsa", "k": k})
        good = sample().to_csv(index=False).encode()
        self.assertEqual(send(good).status_code, 302)
        self.assertEqual(site.state["name"], "my.csv")
        self.assertEqual(send(good, "500").status_code, 400)
        excel = sample().rename(columns={"title": " Title", "abstract": "Summary"})
        excel[" Title"] += " \u2013 test"
        self.assertEqual(send(excel.to_csv(index=False, sep=";").encode("cp1251", "ignore")).status_code, 302)
        self.assertTrue(site.state["model"].papers["title"].str.endswith("\u2013 test").all())
        self.assertEqual(send((site.ROOT / "static" / "example.csv").read_bytes(), "5").status_code, 302)
        self.assertEqual(send(good + b'a,b,c,d,e,f\n' + good.split(b"\n", 1)[1]).status_code, 302)
        self.assertIn("45 repeated or empty, 1 damaged", self.client.get("/").text)
        russian = pd.DataFrame({"title": [f"Статья {i}" for i in range(20)], "abstract": "Текст о науке"})
        self.assertIn("must be in English", send(russian.to_csv(index=False).encode()).text)
        self.assertIn("Excel", send(b"PK\x03\x04").text)
        self.assertEqual(send(b"title;text\na;b").status_code, 400)
        self.assertEqual(send(b"\xff\xfe\x00").status_code, 400)


if __name__ == "__main__":
    unittest.main()
