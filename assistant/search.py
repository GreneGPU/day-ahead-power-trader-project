"""Finding the right text for a question (the R in RAG).

With Azure AI Search: words and meaning together (hybrid search). The meaning comes from an embedding model on Azure.
Without it, as on a laptop or in the tests: full text search in the same Postgres database.
"""
from __future__ import annotations

from functools import lru_cache
import os

from . import spending
from .database import connect

INDEX, SIZE = "morning-note", 1536


def with_postgres(question: str, count: int) -> list[dict]:
    # Any of the words may match, and those that match more or rarer words come first.
    with connect() as db:
        rows = db.execute("""
            with asked as (select replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery as q)
            select id, title, url, body from documents, asked where words @@ q
            order by ts_rank_cd(words, q, 1) desc, day desc nulls last limit %s""", [question, count]).fetchall()
    return [dict(zip(("id", "title", "url", "body"), row)) for row in rows]


@lru_cache(maxsize=1)
def identity():
    """On Azure the app signs in as itself, so there is no key to leak."""
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential()


@lru_cache(maxsize=1)
def clients():
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    address, credential = os.environ["ASK_SEARCH_URL"], identity()
    return SearchIndexClient(address, credential), SearchClient(address, INDEX, credential)


def embed(texts: list[str]) -> list[list[float]]:
    from .agent import model_client

    answer = model_client().embeddings.create(model=os.environ["ASK_EMBEDDING_MODEL"], input=texts, dimensions=SIZE)
    spending.add_embedding(answer.usage.prompt_tokens)
    return [item.embedding for item in answer.data]


def with_azure(question: str, count: int) -> list[dict]:
    from azure.search.documents.models import VectorizedQuery

    near = VectorizedQuery(vector=embed([question])[0], k_nearest_neighbors=20, fields="meaning")
    found = clients()[1].search(search_text=question, vector_queries=[near], select=["id", "title", "url", "body"], top=count)
    return [{key: item[key] for key in ("id", "title", "url", "body")} for item in found]


def search(question: str, count: int = 5) -> list[dict]:
    return (with_azure if os.environ.get("ASK_SEARCH_URL") else with_postgres)(question, count)


def update_index() -> int:
    """Send new text to Azure AI Search and take away text that is gone. Returns how many were sent."""
    if not os.environ.get("ASK_SEARCH_URL"):
        return 0
    from azure.search.documents.indexes import models as m

    indexes, documents = clients()
    text = lambda name: m.SearchField(name=name, type="Edm.String", searchable=True, analyzer_name="en.microsoft")
    indexes.create_or_update_index(m.SearchIndex(
        name=INDEX,
        fields=[m.SearchField(name="id", type="Edm.String", key=True), text("title"), text("body"), m.SearchField(name="url", type="Edm.String"),
                m.SearchField(name="meaning", type="Collection(Edm.Single)", searchable=True, hidden=True, vector_search_dimensions=SIZE, vector_search_profile_name="near")],
        vector_search=m.VectorSearch(algorithms=[m.HnswAlgorithmConfiguration(name="graph")], profiles=[m.VectorSearchProfile(name="near", algorithm_configuration_name="graph")])))
    with connect() as db:
        gone = [key for key, in db.execute("select id from app.indexed except select id from documents")]
        new = db.execute("select id, title, url, body from documents where id not in (select id from app.indexed)").fetchall()
        for start in range(0, len(new), 50):
            part = new[start:start + 50]
            vectors = embed([f"{title}\n{body}" for _, title, _, body in part])
            sent = documents.upload_documents([dict(id=key, title=title, url=url, body=body, meaning=vector) for (key, title, url, body), vector in zip(part, vectors)])
            if not all(item.succeeded for item in sent):
                raise RuntimeError("Azure AI Search refused some of the text.")
            with db.cursor() as cursor:
                cursor.executemany("insert into app.indexed values (%s) on conflict do nothing", [(row[0],) for row in part])
        if gone:
            documents.delete_documents([{"id": key} for key in gone])
            db.execute("delete from app.indexed where id = any(%s)", [gone])
    return len(new)
