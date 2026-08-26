"""Run a static-analysis scan and then ask the LLM to investigate specific
findings from it - one terminal command, one process (register -> scan ->
investigate), so the finding_ids the scan just produced are still valid
when investigate_finding() looks them up (finding_store is in-memory, per
process - see registry.py's own docstring; a separate script run would
not see them).

Separate from run_static_analysis.py (no LLM at all) and call_tool.py
(the pattern+LLM code-review scan via start_bug_scan_task) - this is the
one script that chains run_static_analysis's findings straight into
investigate_finding(), the same Phase 2 AI investigation server.py exposes.

By default this prints a PLAIN-ENGLISH summary per finding - no raw JSON,
no nested evidence/hypothesis objects - just: is it a real bug, why, what's
known for sure, what's still unclear. Pass --json-only for the full
machine-readable result instead (e.g. to pipe into another tool).

Run (from the project root, with the venv active):
    .venv\\Scripts\\python.exe scripts/investigate_findings.py <project_path> [options]

    --rule CODE        Only investigate findings whose static-analysis rule
                        matches CODE (e.g. F601, S324) - exact match against
                        each finding's evidence metadata.
    --file SUBSTRING    Only investigate findings whose file path contains
                        SUBSTRING.
    --finding-id ID     Only investigate this one exact finding_id (repeat
                        the flag for more than one). Overrides --max.
    --max N             Cap on how many matched findings get investigated
                        (default 5) - each one is a real LLM call, so this
                        is a safety limit against accidentally investigating
                        dozens at once. Ignored if --finding-id is given.
    --model MODEL       Passed straight through to investigate_finding()
                        (default: llm_client.CHAT_MODEL).
    --provider PROVIDER 'ollama' (default), 'openai', 'grok', or 'groq'.
    --json-only         Print only the final JSON array of full results -
                        no plain-English summary, no progress text. Safe
                        to redirect straight to a file.

Examples:
    .venv\\Scripts\\python.exe scripts/investigate_findings.py C:\\Users\\Empiric\\BSA_chatbot --rule F601
    .venv\\Scripts\\python.exe scripts/investigate_findings.py C:\\Users\\Empiric\\BSA_chatbot --finding-id unified-finding-1
"""

import argparse
import asyncio
import json

from mcp_project.core import llm_client
from mcp_project.core.server import create_server

_VERDICT_WORDS = {
    True: "YES - likely a real bug",
    False: "NO - likely not a bug",
    None: "UNCERTAIN - could not determine",
}


def call(mcp, name: str, arguments: dict) -> dict | list:
    result = asyncio.run(mcp.call_tool(name, arguments))
    blocks = [json.loads(block.text) for block in result.content if hasattr(block, "text")]
    if result.is_error:
        raise RuntimeError(blocks[0] if len(blocks) == 1 else blocks)
    return blocks[0] if len(blocks) == 1 else blocks


def _matches(finding: dict, args) -> bool:
    if args.finding_id:
        return finding["finding_id"] in args.finding_id
    if args.rule:
        rules = {ev.get("metadata", {}).get("rule") for ev in finding.get("evidence", [])}
        if args.rule not in rules:
            return False
    if args.file:
        if args.file not in (finding.get("location") or {}).get("file", ""):
            return False
    return True


def _plain_summary(finding: dict, verdict: dict) -> str:
    """Turns one investigate_finding() result into a short, plain-English
    block - no field names, no nested JSON, no evidence_ids. Mirrors the
    same facts/hypotheses/unknowns the JSON carries, just written as
    sentences instead of a data structure."""
    loc = finding["location"]
    lines = [
        f"FINDING: {finding['title']}",
        f"LOCATION: {loc['file']}:{loc['line']}",
        "",
        f"Is this a real bug?  {_VERDICT_WORDS[verdict['is_likely_bug']]}",
        f"Confidence: {verdict['confidence']}",
    ]
    if verdict["escalated"]:
        lines.append("(First check was uncertain, so it looked at more surrounding code - this is the second, wider check.)")
    lines.append("")

    if verdict["root_cause"]:
        lines += ["Why:", f"  {verdict['root_cause']}", ""]

    if verdict["facts"]:
        lines.append("What we know for sure:")
        lines += [f"  - {fact['statement']}" for fact in verdict["facts"]]
        lines.append("")

    if verdict["unknowns"]:
        lines.append("Still unclear:")
        lines += [f"  - {u['question']}" for u in verdict["unknowns"]]
        lines.append("")

    if verdict["is_likely_bug"] is None and verdict.get("raw_response"):
        lines += [
            "The AI's answer couldn't be understood this time (a formatting problem, not a content problem).",
            "What it actually said:",
            f"  {verdict['raw_response']}",
            "",
        ]

    if verdict["limitations"]:
        lines.append("Notes:")
        lines += [f"  - {lim}" for lim in verdict["limitations"]]
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project_path", help="Local folder to register, scan, and investigate")
    parser.add_argument("--rule", help="Only investigate findings with this static-analysis rule code (e.g. F601)")
    parser.add_argument("--file", help="Only investigate findings whose file path contains this substring")
    parser.add_argument("--finding-id", action="append", help="Only investigate this exact finding_id (repeatable)")
    parser.add_argument("--max", type=int, default=5, help="Cap on findings investigated (default 5, ignored with --finding-id)")
    parser.add_argument("--model", default=llm_client.CHAT_MODEL)
    parser.add_argument("--provider", default=llm_client.CHAT_PROVIDER)
    parser.add_argument("--json-only", action="store_true", help="Print only the final JSON array of full results (no plain-English summary)")
    args = parser.parse_args()

    mcp = create_server()

    def note(msg: str) -> None:
        if not args.json_only:
            print(msg)

    note(f"Registering {args.project_path} ...")
    project = call(mcp, "register_project", {"path": args.project_path})
    project_id = project["project_id"]

    note("Running static analysis (Ruff/Bandit, no LLM) ...")
    scan = call(mcp, "run_static_analysis", {"project_id": project_id})
    findings = [f for f in scan["findings"] if _matches(f, args)]
    if not args.finding_id:
        findings = findings[: args.max]

    if not findings:
        note("No findings matched the given filter(s).")
        if args.json_only:
            print(json.dumps([], indent=2))
        return

    note(f"Investigating {len(findings)} finding(s) with the LLM (model={args.model}, provider={args.provider}) ...\n")
    results = []
    for f in findings:
        verdict = call(
            mcp,
            "investigate_finding",
            {"project_id": project_id, "finding_id": f["finding_id"], "model": args.model, "provider": args.provider},
        )
        results.append(verdict)
        if not args.json_only:
            print(_plain_summary(f, verdict))
            print("-" * 60)

    if args.json_only:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
