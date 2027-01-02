"""The chat. The parts that need its database run when ASK_DATABASE_URL points at an empty Postgres, as on GitHub:

    docker compose up -d database
    ASK_DATABASE_URL=postgresql://ask:only-on-this-computer@localhost:5433/ask python -m pytest tests/test_ask.py
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from types import SimpleNamespace as Item

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("openai")
from fastapi.testclient import TestClient  # noqa: E402
import httpx  # noqa: E402
from openai import APITimeoutError, BadRequestError  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

from assistant import agent, app as chat, database, search, spending  # noqa: E402
from assistant.backtest import run_strategy  # noqa: E402
from assistant.documents import LONGEST, miss_documents, page_documents  # noqa: E402
from tests import ask_quality  # noqa: E402

needs_database = pytest.mark.skipif(not os.environ.get("ASK_DATABASE_URL"), reason="no database")


@pytest.fixture(scope="module")
def loaded():
    os.environ.setdefault("ASK_READER_PASSWORD", "only-in-tests")
    database.load()
    database.load()  # loading again must change nothing


class FakeModel:
    """Plays back a list of turns: tool calls as (name, arguments), or a text. Keeps what it was sent."""

    def __init__(self, *turns):
        self.turns, self.sent, self.responses = list(turns), [], self

    def create(self, **request):
        self.sent.append({**request, "input": list(request["input"])})
        usage = Item(input_tokens=1000, output_tokens=100)
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return self.told(Item(output=[Item(type="message")], output_text=turn, usage=usage))
        return self.told(Item(output=[Item(type="function_call", name=name, arguments=json.dumps(arguments), call_id=f"call-{i}") for i, (name, arguments) in enumerate(turn)], output_text="", usage=usage))

    @contextmanager
    def told(self, response):
        yield [Item(type="response.reasoning_summary_text.delta", delta="Hm."), *(Item(type="response.output_text.delta", delta=part) for part in response.output_text.split()),
               Item(type="response.completed", response=response)]


def a_bill():
    return spending.Bill(None)


def results(request):
    return [json.loads(item["output"]) for item in request["input"] if isinstance(item, dict) and item.get("type") == "function_call_output"]


def test_pages_become_short_texts_with_links():
    rows = page_documents(database.read)
    assert len({row[0] for row in rows}) == len(rows) > 40
    assert all(len(body) < LONGEST * 2 and "{" not in body and url.startswith("/") for _, _, url, _, body in rows)
    assert any(title == "Morning note: How the paper trading works" and "100 MWh" in body for _, title, _, _, body in rows)


def test_strategy_test_gives_the_same_answer_as_the_lab():
    import api.index as site
    from intraday_power_quant.custom_strategy import CustomStrategyRequest

    ours = run_strategy(formula="signal = forecast_rank", lower=10, upper=90)
    lab = site.custom_strategy(CustomStrategyRequest(signal="formula", formula="signal = forecast_rank", lower=10, upper=90, evaluation="full"))
    assert ours["profit_dkk"] == round(lab["summary"]["total_cashflow"])
    assert run_strategy(name="Night long, evening short", days=30)["days"] == 30
    for wrong in ({"name": "nope"}, {"formula": "signal = forecast"}, {"formula": "__import__('os')", "lower": 0, "upper": 1}):
        with pytest.raises(ValueError):
            run_strategy(**wrong)


@needs_database
def test_database_holds_what_the_site_shows(loaded):
    summary = json.loads(database.read("public/data/paper/summary.json"))
    score = json.loads(database.read("public/data/daily/score.json"))
    one = lambda text: json.loads(database.query(text)["rows"][0])
    paper = one("select sum(profit_dkk) as total, count(*) as days from paper_trading")
    assert paper["total"] == pytest.approx(summary["traded"]["total"], abs=200) and paper["days"] == len(summary["book"])
    first = score["days"][0]
    assert one(f"select miss from days where day = '{first['day']}'")["miss"] == pytest.approx(first["miss"], abs=0.01)
    assert one("select min(extract(hour from time)) as first, max(extract(hour from time)) as last from prices where day = '2026-07-15'") == {"first": 0, "last": 23}


@needs_database
@pytest.mark.parametrize("text", [
    "delete from prices", "with gone as (delete from prices returning 1) select * from gone", "select 1; drop table prices",
    "select * from app.usage", "select set_config('role', session_user, true) from app.usage", "select pg_read_file('/etc/passwd')",
    "select passwd from pg_shadow", "select 1) q; drop table prices; --", "select lo_from_bytea(0, 'x')"])
def test_questions_cannot_change_or_reach_anything_else(loaded, text):
    before = database.query("select count(*) from prices")
    with pytest.raises(ValueError):
        database.query(text)
    assert database.query("select count(*) from prices") == before


@needs_database
def test_queries_are_cut_off(loaded):
    many = database.query("select * from prices")
    assert len(many["rows"]) == database.ROWS and many["more_rows_left_out"]
    assert len(database.query("select repeat('x', 100000) as x")["rows"][0]) == database.LONGEST_ROW


@needs_database
def test_agent_looks_up_then_answers_with_its_sources(loaded):
    model = FakeModel([("search_notes", {"question": "how does the paper trading work"}), ("query_database", {"sql": "select nothing from nowhere"})],
                      [("query_database", {"sql": "select max(day) as day from notes"})], "It is a battery [2]. Not a source [99].")
    *steps, last = agent.answer("How does it work?", [{"role": "user", "content": "Hi"}], a_bill(), model)
    assert [step["tool"] for step in steps if step["type"] == "step"] == ["search_notes", "query_database", "query_database"]
    assert [step["type"] for step in steps][:5] == ["thinking", "step", "step", "looked", "thinking"]  # told while it happens
    assert "".join(step["text"] for step in steps if step["type"] == "text") == "Itisabattery[2].Notasource[99]."
    assert [source["number"] for source in last["sources"]] == [1] and last["sources"][0]["url"].startswith("/")
    found, failed, worked = results(model.sent[-1])
    assert found[0]["number"] == 2 and "nowhere" in failed["error"] and "day" in worked["rows"][0]
    with database.connect() as db:
        newest = db.execute("select max(day) from notes").fetchone()[0]
    assert f"text [1]:\nMorning note for {newest:%A} {newest.day} {newest:%B %Y} (the newest)" in model.sent[0]["instructions"]
    assert "paper_trading(" in model.sent[0]["instructions"] and model.sent[0]["store"] is False


@needs_database
def test_settings_that_an_older_model_refuses_are_left_out(loaded, monkeypatch):
    for reasons in ("yes", "no"):
        monkeypatch.setenv("ASK_MODEL_REASONS", reasons)
        model = FakeModel("Hello.")
        list(agent.answer("Hi", [], a_bill(), model))
        assert ("reasoning" in model.sent[0]) == ("include" in model.sent[0]) == (reasons == "yes")


@needs_database
def test_goes_on_without_the_summary_when_the_model_does_not_give_one(loaded, monkeypatch):
    class Strict(FakeModel):
        def create(self, **request):
            if "summary" in request["reasoning"]:
                raise BadRequestError("Unsupported parameter: reasoning.summary", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
            return super().create(**request)

    monkeypatch.setattr(agent, "summaries", {"summary": "auto"})
    assert list(agent.answer("Hi", [], a_bill(), Strict("Hello.")))[-1]["text"] == "Hello." and not agent.summaries


@needs_database
def test_settings_changed_by_a_query_do_not_last(loaded):
    for _ in range(3):
        assert "5s" in database.query("select current_setting('statement_timeout') as before, set_config('statement_timeout', '0', false) as x")["rows"][0]


@needs_database
def test_ready_before_the_next_load(loaded):
    assert database.prepare() is True
    with database.connect() as db:
        db.execute("update app.loaded set at = now() - interval '7 hours'")
    assert database.prepare() is False


def test_a_visitor_is_the_address_azure_adds():
    class Request:
        client = None

        def __init__(self, *lines):
            self.headers = Headers(raw=[(b"x-forwarded-for", line.encode()) for line in lines])

    assert chat.visitor(Request("made-up, 1.2.3.4")) == chat.visitor(Request("made-up", "1.2.3.4:5555")) == "1.2.3.4"
    assert chat.visitor(Request("2001:db8:1:2::3")) == chat.visitor(Request("[2001:db8:1:2:ffff::9]:80")) != chat.visitor(Request("2001:db8:1:3::3"))


@needs_database
def test_a_question_the_safety_filter_stops_gets_a_plain_answer(loaded):
    class Filtered:
        class responses:
            create = staticmethod(lambda **_: (_ for _ in ()).throw(BadRequestError(
                "content_filter", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)))

    (only,) = agent.answer("Hi", [], a_bill(), Filtered)
    assert only["type"] == "error" and "safety filter" in only["text"]


@needs_database
def test_a_question_cannot_go_on_for_ever(loaded, monkeypatch):
    def ask(seconds, *turns):  # with this long for each answer from the model
        monkeypatch.setattr(agent, "time", Item(monotonic=lambda: len(model.sent) * seconds))
        model = FakeModel(*turns)
        return list(agent.answer("Slow", [], a_bill(), model))[-1], model

    look = [("query_database", {"sql": "select 1"})]
    assert "too long" in ask(58, look)[0]["text"] and "too long" in ask(70, look)[0]["text"]
    last, model = ask(40, look, "Enough.")
    assert "too long" in last["text"]  # the second answer came after 80 seconds
    assert [sent["tool_choice"] for sent in model.sent] == ["auto", "none"] and model.sent[1]["timeout"] == 20

    class Silent:
        class responses:
            create = staticmethod(lambda **_: (_ for _ in ()).throw(APITimeoutError(httpx.Request("POST", "http://x"))))

    monkeypatch.undo()
    bill = a_bill()
    assert "too long" in list(agent.answer("Slow", [], bill, Silent))[-1]["text"] and bill.open > 0.02


@needs_database
def test_many_questions_at_once_stay_within_the_limits(loaded, monkeypatch):
    monkeypatch.setattr(spending, "LIMIT", 15.0)
    with database.connect() as db:
        db.execute("truncate app.usage, app.visitors, app.spending")
    with ThreadPoolExecutor(20) as pool:
        same = list(pool.map(lambda _: database.count_question("7.7.7.7", 5, 20, 60), range(20)))
        others = list(pool.map(lambda n: database.count_question(f"7.7.8.{n}", 5, 20, 60), range(40)))
        bills = list(pool.map(lambda _: spending.open_bill(), range(40)))
    assert same.count(None) == 1 and same.count("busy") == 19 and others.count(None) == 19
    assert sum(bill is not None for bill in bills) == 10 and spent() == 15


@needs_database
def test_agent_stops_looking_after_some_rounds(loaded):
    model = FakeModel(*[[("query_database", {"sql": "select 1"})]] * agent.STEPS, "Enough.")
    assert list(agent.answer("Loop", [], a_bill(), model))[-1]["text"] == "Enough."
    assert model.sent[-1]["tool_choice"] == "none"


@needs_database
def test_web_address_streams_and_limits(loaded, monkeypatch):
    monkeypatch.setitem(chat.state, "ready", True)
    monkeypatch.setitem(chat.state, "loaded", float("inf"))
    monkeypatch.setattr(chat, "EACH", 2)
    with database.connect() as db:
        db.execute("truncate app.usage, app.visitors, app.spending")
    monkeypatch.setattr(agent, "model_client", lambda: FakeModel([("query_database", {"sql": "select 1"})], "One."))
    client = TestClient(chat.app)  # without "with", so nothing is loaded in the background
    ask = lambda address="1.2.3.4", **headers: client.post("/ask", json={"question": "How much?"}, headers={"x-forwarded-for": f"made-up, {address}", **headers})
    assert [json.loads(line)["type"] for line in ask().text.splitlines()] == ["thinking", "step", "looked", "thinking", "text", "answer"]
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert ask(origin="https://elsewhere.example").status_code == 403
    assert ask().status_code == 200 and ask().status_code == 429
    with database.connect() as db:  # refused questions are not counted, and the address is not kept
        assert db.execute("select questions from app.usage").fetchall() == [(2,)]
        assert "1.2.3.4" not in str(db.execute("select * from app.visitors").fetchall())
    with database.connect() as db:
        assert db.execute("select busy_until from app.visitors").fetchall() == [(None,)]  # the turn is given back
        db.execute("truncate app.usage, app.visitors")
    count = lambda address, seconds=60: database.count_question(address, 2, 20, seconds)
    assert [count("9.9.9.9"), count("9.9.9.9"), count("8.8.8.8")] == [None, "busy", None]  # another tab, and another visitor
    database.answered("9.9.9.9")
    assert [count("9.9.9.9", 0), count("9.9.9.9")] == [None, "visitor"]
    monkeypatch.setattr(chat, "A_DAY", 2)
    assert "today" in ask("5.6.7.8").json()["detail"]


@needs_database
def test_the_quality_test_does_not_use_up_the_visitors_questions(loaded, monkeypatch):
    monkeypatch.setitem(chat.state, "ready", True)
    monkeypatch.setitem(chat.state, "loaded", float("inf"))
    monkeypatch.setattr(agent, "model_client", lambda: FakeModel("One."))
    monkeypatch.setattr(database, "count_question", lambda *_: "visitor")
    ask = lambda key: TestClient(chat.app).post("/ask", json={"question": "How much?"}, headers={"x-test-key": key}).status_code
    key = "k" * 48
    assert [ask(""), ask(key)] == [429, 429]  # a chat without a key takes none, not even an empty one
    monkeypatch.setenv("ASK_TEST_KEY", key)
    monkeypatch.setenv("ASK_TEST_UNTIL", "1")
    assert ask(key) == 429  # too late
    monkeypatch.setenv("ASK_TEST_UNTIL", "99999999999")
    assert [ask(key), ask("wrong"), ask("")] == [200, 429, 429]


@needs_database
def test_quality_test_tells_right_from_wrong(loaded):
    with database.connect() as db:
        cases = {case.question: case for case in ask_quality.cases(db, run_strategy)}
        days, miss, simple = db.execute("select count(*), avg(miss), avg(miss_day_before) from days where miss is not null and miss_day_before is not null").fetchone()
        one_day = db.execute("select miss, miss_day_before from days where day = '2026-12-30'").fetchone()
    assert len(cases) == 22
    better = cases["Is your forecast better than guessing the day before's price?"]
    said = lambda text, *urls: {"type": "answer", "text": text, "sources": [{"url": url} for url in urls]}
    right = said(f"Yes, over {days} days it missed by {miss:.1f}, against {simple:.1f}.")
    wrong = said("Yes. On 30 December it missed by {:.1f}, against {:.1f}.".format(*one_day))  # what the chat once said
    assert not ask_quality.problems(better, right) and ask_quality.problems(better, wrong)
    assert ask_quality.problems(better, {"type": "error", "text": "That took too long"})
    turns = lambda *answers: ask_quality.try_case(better, lambda _, left=iter(answers): (next(left), 1.0))[0]
    assert turns(right) and turns(wrong, right, right) and not turns(wrong, wrong) and not turns(wrong, right, wrong)
    assert {13.96e6, 1004.02, 82.6} <= set(ask_quality.numbers("13.96 million, 1,004.02 and 82,6"))
    oil = cases["How do you measure the oil in the tanks from space?"]
    assert ask_quality.problems(oil, said("From shadows in satellite images.")) == ["does not link to /oil.html"]
    for text in ("The site says the price was 90.", "According to the morning note, it was 90."):
        assert ask_quality.DIRECT(said(text))
    assert not ask_quality.DIRECT(said("The price was 90 [1]."))


@needs_database
def test_a_failed_answer_is_told_and_hides_the_reason(loaded, monkeypatch):
    monkeypatch.setitem(chat.state, "ready", True)
    monkeypatch.setitem(chat.state, "loaded", float("inf"))
    monkeypatch.setattr(agent, "model_client", lambda: FakeModel())
    said = json.loads(TestClient(chat.app).post("/ask", json={"question": "How much?"}).text)
    assert said["type"] == "error" and "pop" not in said["text"]


@needs_database
def test_search_finds_the_note_and_the_method(loaded):
    assert "Oil from space" in search.search("How do you measure the oil in the tanks?")[0]["title"]
    assert any("28 December" in item["title"] for item in search.search("morning note 28 December"))


def spent():
    with database.connect() as db:
        return db.execute("select dkk from app.spending").fetchone()[0]


@needs_database
def test_chat_stops_when_the_money_for_the_month_is_used(loaded, monkeypatch):
    monkeypatch.setattr(spending, "LIMIT", 2.0)
    with database.connect() as db:
        db.execute("truncate app.spending")
    first = spending.open_bill()
    assert spent() == spending.MOST and spending.open_bill() is None  # two at once cannot both use the last of it
    first.add(Item(input_tokens=10_000, output_tokens=1000))
    first.settle()
    assert spent() == pytest.approx(spending.cost(10_000, 1000))
    lost = spending.open_bill()
    lost.expect(2000, "x" * 20_000)  # no usage came back
    lost.settle()
    assert spent() == pytest.approx(2 * spending.cost(10_000, 0) + spending.cost(0, 3000))
    monkeypatch.setattr(spending, "LIMIT", spending.MOST)

    monkeypatch.setitem(chat.state, "ready", True)
    monkeypatch.setitem(chat.state, "loaded", float("inf"))
    monkeypatch.setattr(agent, "model_client", lambda: pytest.fail("the model was used"))
    monkeypatch.setattr(database, "count_question", lambda *_: None)
    refused = TestClient(chat.app).post("/ask", json={"question": "How much?"})
    assert refused.status_code == 429 and "month" in refused.json()["detail"]


@needs_database
def test_the_heaviest_question_costs_less_than_what_is_set_aside(loaded):
    class Greedy(FakeModel):
        def told(self, answer):
            request = self.sent[-1]
            sent = len(request["instructions"]) + len(json.dumps(request["tools"])) + len(json.dumps(request["input"], default=str))
            # Two characters a token is a lot for text and numbers. Its own earlier output comes back as input.
            answer.usage = Item(input_tokens=sent // 2 + (len(self.sent) - 1) * agent.OUTPUT, output_tokens=agent.OUTPUT)
            return super().told(answer)

    big = ("query_database", {"sql": "select p.*, repeat('x', 1500) as x from prices p"})
    model, bill = Greedy(*[[big] * 3] * agent.STEPS, "Done."), a_bill()
    model.turns += ["Done."]
    assert list(agent.answer("x" * 500, [{"role": "user", "content": "y" * 2000}] * 6, bill, model))[-1]["type"] == "answer"
    results_sent = [item["output"] for item in model.sent[-1]["input"] if item_is_result(item)]
    assert sum(map(len, results_sent)) < agent.ALL_RESULTS + 1000 and max(map(len, results_sent)) < agent.ONE_RESULT + 100
    print("heaviest question, DKK:", bill.spent)
    assert 0.3 < bill.spent < spending.MOST


def item_is_result(item):
    return isinstance(item, dict) and item.get("type") == "function_call_output"


def test_the_big_misses_are_explained():
    found = database.read_json("notes/big_misses")
    rows = miss_documents(found)
    assert len(rows) == len(found["days"]) + 1 and miss_documents(None) == []
    worst = next(row for row in rows if row[3] == "2026-12-03")
    assert "3 December 2026" in worst[1]
    for words in ("too low", "the largest miss", "Germany 2", "Watt-Logic"):
        assert words in worst[4]
    assert all("nan" not in row[4] and "None" not in row[4] for row in rows)
