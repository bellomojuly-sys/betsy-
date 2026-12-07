"""Stock parser logic, tested with a fake model (no Ollama needed)."""

from pathlib import Path

import pytest

from betsy.profile import load_profile
from betsy.stock_parser import ParsedItem, ParsedMessage, build_parser, build_system_prompt, numbers_in

ROOT = Path(__file__).resolve().parent.parent
VONK = load_profile(ROOT / "data" / "profiles" / "bistro-vonk.json")
KIEM = load_profile(ROOT / "data" / "profiles" / "cafe-kiem.json")


class FakeModel:
    """Returns a fixed answer and remembers what it was asked."""

    def __init__(self, items: list[ParsedItem]):
        self.answer = ParsedMessage(items=items)
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.answer


def item(said, product_id, status, quantity=None, question=None):
    return ParsedItem(said=said, product_id=product_id, status=status, quantity=quantity, question=question)


def run(profile, items, message="test message"):
    model = FakeModel(items)
    return build_parser(profile, model).invoke({"message": message}), model


def test_counts_become_stock():
    result, _ = run(VONK, [item("tomatoes 1 box", "P-001", "count", 1), item("salmon 2kg", "P-010", "count", 2)])
    assert result["stock"] == {"P-001": 1, "P-010": 2}
    assert result["questions"] == []


def test_out_is_zero_and_enough_is_listed():
    result, _ = run(KIEM, [item("munt op", "C-009", "out"), item("melk genoeg", "C-003", "enough")])
    assert result["stock"] == {"C-009": 0}
    assert result["enough"] == ["C-003"]


def test_unclear_amount_asks_and_writes_no_stock():
    # FR-STK-02: missing quantity -> a question, no stock for that item.
    result, _ = run(KIEM, [item("melk bijna op", "C-003", "unclear", question="How many litres of milk are left?")])
    assert result["stock"] == {}
    assert result["questions"] == ["How many litres of milk are left?"]


def test_enough_with_a_number_in_the_message_is_not_trusted():
    # The model said "enough" but the words contain a number: never skip an order on that.
    result, _ = run(VONK, [item("tomatoes 1 box", "P-001", "enough")])
    assert result["enough"] == []
    assert result["stock"] == {}
    assert len(result["questions"]) == 1


def test_quantity_wins_over_enough():
    result, _ = run(VONK, [item("tomatoes 1 box", "P-001", "enough", 1)])
    assert result["stock"] == {"P-001": 1}
    assert result["enough"] == []


def test_merged_item_asks_and_writes_no_stock():
    # The model merged two products into one item: write nothing for it, ask instead.
    result, _ = run(VONK, [item("salmon 2kg cod 1", "P-010", "count", 2)], message="salmon 2kg cod 1")
    assert result["stock"] == {}
    assert result["questions"] == ["I could not split 'salmon 2kg cod 1'. How much is left of each product?"]


def test_dropped_number_asks():
    # The model returned salmon but forgot "cod 1": the unread number becomes a question.
    result, _ = run(VONK, [item("salmon 2kg", "P-010", "count", 2)], message="salmon 2kg cod 1")
    assert result["stock"] == {"P-010": 2}
    assert result["questions"] == ["I could not read 'cod 1' in your message. Which product and how much?"]


def test_all_numbers_read_gives_no_extra_question():
    result, _ = run(
        VONK,
        [item("tomatoes 1 box", "P-001", "count", 1), item("mince 3", "P-009", "count", 3)],
        message="tomatoes 1 box, mince 3",
    )
    assert result["questions"] == []


def test_numbers_in_reads_decimal_comma():
    assert numbers_in("melk nog 10 liter, kaas 1,5 kg") == [10.0, 1.5]


def test_count_without_number_asks():
    result, _ = run(VONK, [item("butter", "P-014", "count", None)])
    assert result["stock"] == {}
    assert len(result["questions"]) == 1


def test_unknown_product_asks_and_writes_no_stock():
    # FR-STK-02: unknown product -> a question, no stock.
    result, _ = run(VONK, [item("the green stuff", None, "unclear", question="Salad mix or herbs?")])
    assert result["stock"] == {}
    assert result["questions"] == ["Salad mix or herbs?"]


def test_invented_product_id_is_rejected():
    # The model may answer with an ID that is not in this restaurant's catalog.
    result, _ = run(VONK, [item("croissants 4", "C-005", "count", 4)])
    assert result["stock"] == {}
    assert len(result["questions"]) == 1


def test_model_gets_system_prompt_with_catalog_and_the_message():
    _, model = run(VONK, [], message="tomatoes 1 box")
    (system, prompt), (human, text) = model.calls[0]
    assert (system, human, text) == ("system", "human", "tomatoes 1 box")
    assert "P-001 | Tomatoes | box 6 kg" in prompt


@pytest.mark.parametrize("profile", [VONK, KIEM], ids=["vonk", "kiem"])
def test_prompt_comes_from_the_profile(profile):
    # FR-PRF-04: same code for every restaurant; only the profile changes.
    prompt = build_system_prompt(profile)
    assert all(p.id in prompt for p in profile.products)


def test_no_restaurant_names_in_agent_code():
    # FR-PRF-04: 0 restaurant names or IDs in agent code.
    forbidden = ["vonk", "kiem", "r-vonk", "r-kiem"]
    for path in (ROOT / "betsy").glob("*.py"):
        if path.name in ("try_parser.py", "try_agent.py"):  # command-line helpers: restaurant is an argument
            continue
        text = path.read_text(encoding="utf-8").lower()
        assert not any(word in text for word in forbidden), path.name
