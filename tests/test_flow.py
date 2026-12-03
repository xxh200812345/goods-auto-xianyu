import pytest

from src import models
from src.publisher.xianyu import Publisher
from src.reviewer.cli import review_item


@pytest.fixture
def conn():
    return models.connect(":memory:")


def _pending(conn):
    i = models.add_item(conn, ["a.jpg"], batch_id="b1", title="t", description="d",
                        suggested_price=50.0)
    models.transition(conn, i, "identified")
    models.transition(conn, i, "pending_review")
    return i


def test_json_roundtrip_and_invalid_transition(conn):
    i = models.add_item(conn, ["a.jpg", "b.jpg"])
    assert models.get_item(conn, i)["image_paths"] == ["a.jpg", "b.jpg"]
    with pytest.raises(models.InvalidTransition):
        models.transition(conn, i, "approved")


def test_review_change_price_approves(conn):
    i = _pending(conn)
    status = review_item(conn, models.get_item(conn, i), ask=lambda _: "88", show=lambda _: None)
    item = models.get_item(conn, i)
    assert status == "approved" and item["final_price"] == 88.0


def test_review_skip(conn):
    i = _pending(conn)
    review_item(conn, models.get_item(conn, i), ask=lambda _: "s", show=lambda _: None)
    assert models.get_item(conn, i)["status"] == "skipped"


def test_publisher_dry_run_only_touches_approved(conn):
    pending = _pending(conn)
    ok = _pending(conn)
    models.transition(conn, ok, "approved", final_price=60.0)
    logs, sleeps = [], []
    r = Publisher(conn, "dry_run", sleep=sleeps.append, log=logs.append).run()
    assert r == {"ok": 1, "failed": 0}
    assert models.get_item(conn, ok)["status"] == "approved"
    assert models.get_item(conn, pending)["status"] == "pending_review"
    assert all(1.2 <= s <= 45 for s in sleeps)
