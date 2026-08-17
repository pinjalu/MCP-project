"""End-to-end test of the full Bug Investigation Engine: a real, throwaway
git repo with a working checkout implementation, a real regression
committed on top of it, and a real application log entry - investigated
purely from a free-text bug description, with no test name given up front.

Story: "Why is the checkout API failing?" The system has to figure out on
its own that this means checkout.py, find test_checkout_total, run it,
discover it fails, connect that failure to the commit that broke
calculate_total(), and corroborate it with a matching log line - producing
a "confirmed" root cause assessment backed by three independent evidence
sources.
"""

import asyncio
import json
import subprocess

from mcp_project.bug_models import BugInvestigationStore
from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server
from mcp_project.test_history import TestRunStore

CHECKOUT_WORKING = (
    "class CheckoutError(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def calculate_total(items):\n"
    "    if not items:\n"
    "        raise CheckoutError('Cart is empty')\n"
    "    return sum(items)\n"
)

CHECKOUT_BROKEN = (
    "class CheckoutError(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def calculate_total(items):\n"
    "    raise CheckoutError('Cart is empty')\n"
)

TEST_CHECKOUT = (
    "from checkout import calculate_total\n"
    "\n"
    "\n"
    "def test_checkout_total():\n"
    "    assert calculate_total([10, 20, 30]) == 60\n"
)

PAYMENT_UNRELATED = "def charge(amount):\n    return True\n"
TEST_PAYMENT_UNRELATED = "from payment import charge\n\n\ndef test_charge():\n    assert charge(10) is True\n"


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_investigate_checkout_api_failure_end_to_end(tmp_path):
    # --- commit A: a working checkout implementation, plus an unrelated module ---
    _run_git(["init", "-q", "-b", "main"], tmp_path)
    _run_git(["config", "user.email", "test@example.com"], tmp_path)
    _run_git(["config", "user.name", "Test User"], tmp_path)

    (tmp_path / "checkout.py").write_text(CHECKOUT_WORKING)
    (tmp_path / "test_checkout.py").write_text(TEST_CHECKOUT)
    (tmp_path / "payment.py").write_text(PAYMENT_UNRELATED)
    (tmp_path / "test_payment.py").write_text(TEST_PAYMENT_UNRELATED)
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Initial checkout implementation"], tmp_path)

    # --- commit B: the regression ---
    (tmp_path / "checkout.py").write_text(CHECKOUT_BROKEN)
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Update checkout total calculation"], tmp_path)

    # --- a real application log, present in the working tree (not committed - like real prod logs) ---
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "application.log").write_text(
        "2026-08-17T10:40:00 INFO Server started\n"
        "2026-08-17T10:42:31 ERROR Checkout total calculation failed with CheckoutError\n"
    )

    registry = ProjectRegistry()
    mcp = create_server(registry, TestRunStore(), BugInvestigationStore())
    project_id = _payload(_call(mcp, "register_project", {"path": str(tmp_path)}))["project_id"]

    # --- the actual investigation: no test name given, just a description ---
    report = _payload(
        _call(
            mcp,
            "start_bug_investigation",
            {"project_id": project_id, "bug_description": "Why is the checkout API failing?"},
        )
    )

    # --- context: deterministic keyword extraction, not NLU ---
    assert "checkout" in report["context"]["identified_keywords"]
    assert "/checkout" in report["context"]["possible_endpoints"]

    # --- related code: checkout.py found, payment.py NOT dragged in ---
    related_files = {c["file"] for c in report["related_code"]}
    assert "checkout.py" in related_files
    assert "payment.py" not in related_files
    checkout_entry = next(c for c in report["related_code"] if c["file"] == "checkout.py")
    assert checkout_entry["relevance"] == "high"

    # --- related tests: test_checkout.py found, test_payment.py excluded ---
    related_test_files = {t["file"] for t in report["related_tests"]}
    assert "test_checkout.py" in related_test_files
    assert "test_payment.py" not in related_test_files

    # --- the related test was actually RUN (not just listed) and failed ---
    evidence_types = {e["type"] for e in report["evidence"]}
    assert "test" in evidence_types
    assert "stack_trace" in evidence_types

    stack_trace_evidence = next(e for e in report["evidence"] if e["type"] == "stack_trace")
    assert stack_trace_evidence["file"] == "checkout.py"

    # --- errors: the log entry was found and correlated ---
    assert any("Checkout total calculation failed" in e["message"] for e in report["errors"])

    # --- recent_changes: both commits touched checkout.py (A created it, B broke it) and both
    # legitimately appear - but payment.py, changed in neither in a way that matters here, never does ---
    assert any(c["message"] == "Update checkout total calculation" for c in report["recent_changes"])
    assert any(c["message"] == "Initial checkout implementation" for c in report["recent_changes"])
    assert all("payment.py" not in c["files"] for c in report["recent_changes"])

    # --- timeline: git + log + test events all present ---
    timeline_types = {e["type"] for e in report["timeline"]}
    assert "git_commit" in timeline_types
    assert "log" in timeline_types
    assert "test_failure" in timeline_types

    # --- root cause: three independent evidence sources agree -> confirmed/high ---
    assessment = report["root_cause_assessment"]
    assert assessment["status"] == "confirmed"
    assert assessment["confidence"] == "high"
    assert "checkout.py" in assessment["candidate_cause"]
    assert len(assessment["supporting_evidence"]) >= 3

    # --- limitations are honest, not silent ---
    assert isinstance(report["limitations"], list)

    # --- stage getters independently confirm the same stored data ---
    investigation_id = report["investigation_id"]
    context_again = _payload(_call(mcp, "get_bug_context", {"investigation_id": investigation_id}))
    assert context_again == report["context"]
