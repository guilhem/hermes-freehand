from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from freehand import ledger


def test_own_subtree_and_tree_keep_canonical_buckets_and_unknown_cost():
    store = ledger.Ledger()
    store.note_agent("root", model="A", provider="p", harness="hybrid", depth=0)
    store.note_agent("child", parent_session_id="root", model="B", depth=1)
    store.note_agent("child", provider="p", harness="executor")
    store.note_agent("leaf", parent_session_id="child", depth=2)
    store.note_agent("elsewhere")
    store.add_usage("root", "agent", model="A", input_tokens=8, cache_read_tokens=9,
                    cache_write_tokens=3, output_tokens=2, reasoning_tokens=1, cost_usd=0.25)
    store.add_usage("child", "agent", model="B", input_tokens=3)
    store.add_usage("child", "digest", model="A", output_tokens=5, cost_usd=0, cost_status="included")
    store.add_usage("elsewhere", "advisor", model="C", input_tokens=50)
    assert store.root_of("leaf") == "root"
    assert store.root_of("unknown") == "unknown"
    assert store.own("root") == {"agents": 1, "by_kind": {"agent": {
        "calls": 1, "input_tokens": 8, "cache_read_tokens": 9, "cache_write_tokens": 3,
        "output_tokens": 2, "reasoning_tokens": 1, "cost_usd": 0.25, "cost_unknown": False,
    }}, "by_model": {"A": store.own("root")["by_kind"]["agent"]}}
    result = store.subtree("root")
    assert result["agents"] == 3
    assert set(result["by_kind"]) == {"agent", "digest"}
    assert result["by_kind"]["agent"]["calls"] == 2
    assert result["by_kind"]["agent"]["input_tokens"] == 11
    assert result["by_kind"]["agent"]["cost_usd"] == 0.25
    assert result["by_kind"]["agent"]["cost_unknown"] is True
    assert result["by_model"]["A"]["output_tokens"] == 7
    assert result["by_model"]["A"]["cost_unknown"] is False
    assert store.subtree("child")["agents"] == 2
    assert store.own("unknown") == {"agents": 0, "by_kind": {}, "by_model": {}}
    tree = store.tree("root")
    assert [row["session_id"] for row in tree] == ["root", "child", "leaf"]
    assert tree[1].items() >= {"parent_session_id": "root", "model": "B", "provider": "p",
                               "harness": "executor", "depth": 1}.items()
    assert tree[1]["own"] == store.own("child")
    assert store.latest_root() == "elsewhere"


def test_reservation_is_idempotent_after_limit_and_pooled_by_root():
    store = ledger.Ledger()
    assert store.reserve_consult("one", 0, "id") == (False, 0)
    assert store.reserve_consult("one", 1, "id") == (True, 1)
    assert store.reserve_consult("one", 1, "other") == (False, 1)
    assert store.reserve_consult("one", 1, "id") == (True, 1)
    assert store.reserve_consult("two", 1, "id") == (True, 1)
    assert store.consults_used("one") == store.consults_used("two") == 1


def test_late_lineage_reconciles_nested_reservations_and_retries():
    store = ledger.Ledger()
    assert store.reserve_consult("old", 2, "old-request") == (True, 1)
    assert store.reserve_consult("leaf", 2, "leaf-request") == (True, 1)
    assert store.reserve_consult("other-root", 2, "other-request") == (True, 1)
    store.note_agent("leaf", parent_session_id="middle")
    store.note_agent("middle", parent_session_id="old")
    assert store.consults_used("old") == store.consults_used("leaf") == 2
    assert store.reserve_consult("middle", 2, "leaf-request") == (True, 2)
    assert store.reserve_consult("middle", 2, "fresh") == (False, 2)
    assert store.consults_used("other-root") == 1
    assert store.reserve_consult("leaf", 3, "fresh") == (True, 3)


def test_duplicate_requests_count_once_when_old_roots_join():
    store = ledger.Ledger()
    assert store.reserve_consult("root", 1, "replayed") == (True, 1)
    assert store.reserve_consult("child", 1, "replayed") == (True, 1)
    store.note_agent("child", parent_session_id="root")
    assert store.consults_used("root") == 1
    assert store.reserve_consult("child", 2, "new") == (True, 2)
    assert store.consults_used("root") == 2


def test_descendants_excludes_node_without_subtracting_its_cost_or_usage(monkeypatch):
    store = ledger.Ledger()
    store.add_usage("root", "agent", model="A", input_tokens=99)
    store.note_agent("child", parent_session_id="root")
    store.note_agent("leaf", parent_session_id="child")
    store.add_usage("leaf", "agent", model="A", input_tokens=3, cost_usd=1.5)
    store.add_usage("unrelated", "agent", model="A", input_tokens=50)
    statements = []
    real_open = ledger._open

    def traced_open():
        conn = real_open()
        conn.set_trace_callback(statements.append)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(ledger, "_open", traced_open)
        summary = store.descendants("root")
    reads = [stmt for stmt in statements if stmt.lstrip().upper().startswith(("SELECT", "WITH"))]
    assert len(reads) == 1
    assert summary == {"agents": 2, "by_kind": store.own("leaf")["by_kind"],
                       "by_model": store.own("leaf")["by_model"]}
    assert store.descendants("leaf") == store.descendants("unknown") == {
        "agents": 0, "by_kind": {}, "by_model": {},
    }


def test_concurrent_reservations_cannot_exceed_limit():
    workers = 16
    start = Barrier(workers)
    limit = 5

    def reserve(i):
        # Separate instances represent independent users of the same ledger.
        store = ledger.Ledger()
        start.wait(timeout=10)
        return store.reserve_consult("root", limit, str(i))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(reserve, range(workers)))
    assert sorted(used for ok, used in results if ok) == list(range(1, limit + 1))
    assert all(used == limit for ok, used in results if not ok)
    assert ledger.Ledger().consults_used("root") == limit


def test_concurrent_usage_writes_lose_no_deltas():
    store = ledger.Ledger()

    def report(_):
        store.note_agent("child", parent_session_id="parent")
        store.add_usage("child", "agent", model="m", calls=2, input_tokens=7)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(report, range(40)))
    result = store.subtree("parent")
    assert result["agents"] == 2
    assert result["by_model"]["m"]["calls"] == 80
    assert result["by_model"]["m"]["input_tokens"] == 280


def test_late_child_updates_do_not_change_most_recent_root():
    store = ledger.Ledger()
    store.note_agent("third-party-child", parent_session_id="older")
    store.note_agent("newer")
    store.note_agent("late", parent_session_id="older")
    assert store.latest_root() == "newer"
