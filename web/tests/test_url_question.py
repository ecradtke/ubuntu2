"""A question containing the link of a stored article must show its excerpts and answer.

Run: python -m pytest web/tests   (needs web/requirements.txt and pytest; no services required)
"""
import sys
from pathlib import Path

import ollama
import qdrant_client
from qdrant_client.models import Distance, PointStruct, VectorParams
from streamlit.testing.v1 import AppTest

WEB = Path(__file__).resolve().parents[1]
URL = "https://example.social/@someone/123"


class FakeOllama:
    prompts = []

    def __init__(self, *a, **k):
        pass

    def embed(self, model, input):
        return {"embeddings": [[1.0, 0.0]]}

    def chat(self, model, messages, stream):
        self.prompts.append(messages[-1]["content"])
        yield {"message": {"content": "Translated text"}, "done": True}


def test_link_to_stored_article(monkeypatch):
    # The linked article is the worst vector match, so only the exact URL lookup can find it (top_k is 6).
    points = [PointStruct(id=i, vector=[1.0, 0.0], payload={
        "title": f"Other {i}", "feed": "Feed", "url": f"https://x/{i}", "text": f"text {i}",
        "published_at": 1798500000}) for i in range(1, 9)]
    points.append(PointStruct(id=99, vector=[-1.0, 0.0], payload={
        "title": "Linked", "feed": "Mastodon", "url": URL, "text": "Bonjour le monde", "published_at": 1798500000}))
    db = qdrant_client.QdrantClient(":memory:")
    db.create_collection("rss_articles", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    db.upsert("rss_articles", points)
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda *a, **k: db)
    monkeypatch.setattr(ollama, "Client", FakeOllama)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    monkeypatch.syspath_prepend(str(WEB))
    monkeypatch.chdir(WEB)

    at = AppTest.from_file(str(WEB / "app.py"), default_timeout=60).run()
    at.chat_input[0].set_value(f"Translate this article {URL} to english").run()
    assert not at.exception, at.exception
    shown = [m.value for m in at.markdown]
    assert f"**[Linked]({URL})** *(Mastodon • Dec 28, 2026)*" in shown
    assert "Translated text" in shown
    prompt = FakeOllama.prompts[-1]
    assert prompt.index("Bonjour le monde") < prompt.index("https://x/")

    at.run()  # drawn again from the chat history
    assert not at.exception, at.exception
    assert f"**[Linked]({URL})** *(Mastodon • Dec 28, 2026)*" in [m.value for m in at.markdown]
