"""Call MCP tools directly from a terminal - no LLM, no chat loop, no
browser, no subprocess.

This bypasses chat_bridge.run_chat_turn (and therefore ask_ollama/
llm_client) entirely - the same way web/app.py's _call_tool() does for the
Run Tests panel - by building the server in-process with create_server()
and calling mcp.call_tool() directly, exactly like tests/test_integration.py
does. Useful for testing a tool's own behavior (does start_bug_scan_task
actually start and finish? does get_bug_scan_task_status report progress
correctly?) without spending any chat-model requests and without depending
on a browser tab staying connected for however long a scan takes.

Every store here (ProjectRegistry, BugScanTaskStore, ...) is in-memory (see
registry.py's own docstring) and built fresh inside main() below - so a
project registered by one run of this script does NOT exist in the next
run. That's why this file runs a whole multi-step SEQUENCE in one process
(register -> start scan -> poll until done) rather than being a single
one-shot "call one tool and exit" CLI - each step needs the project_id (or
task_id) a previous step in the SAME process produced.

Run (from the project root, with the venv active):
    .venv\\Scripts\\python.exe scripts/call_tool.py <project_path> [--live] [--max-files N]

    --live       Actually call the LLM for the batch review (real cost,
                 real rate-limit exposure) instead of the default dry_run=True
                 (pattern-scan only, zero LLM calls - the fast/free way to
                 confirm the TOOL PLUMBING itself works).

Examples:
    .venv\\Scripts\\python.exe scripts/call_tool.py C:\\Users\\Empiric\\BSA_chatbot
    .venv\\Scripts\\python.exe scripts/call_tool.py C:\\Users\\Empiric\\BSA_chatbot --live --max-files 10
"""

import argparse
import asyncio
import json
import time

from mcp_project.core.server import create_server


def call(mcp, name: str, arguments: dict) -> dict | list:
    """Same contract as web/app.py's _call_tool: parses every text content
    block as JSON and raises with the tool's own error message on failure,
    instead of a generic MCP-level exception."""
    result = asyncio.run(mcp.call_tool(name, arguments))
    blocks = [json.loads(block.text) for block in result.content if hasattr(block, "text")]
    if result.is_error:
        raise RuntimeError(blocks[0] if len(blocks) == 1 else blocks)
    return blocks[0] if len(blocks) == 1 else blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project_path", help="Local folder to register and scan")
    parser.add_argument("--live", action="store_true", help="Use a real LLM review instead of dry_run's pattern-only scan")
    parser.add_argument("--max-files", type=int, default=None, help="Cap on files reviewed (only matters with --live)")
    args = parser.parse_args()

    mcp = create_server()

    print(f"Registering {args.project_path} ...")
    project = call(mcp, "register_project", {"path": args.project_path})
    print(json.dumps(project, indent=2))

    scan_args = {"project_id": project["project_id"], "dry_run": not args.live}
    if args.max_files:
        scan_args["max_files"] = args.max_files

    print(f"\nStarting bug scan (dry_run={not args.live}) ...")
    task = call(mcp, "start_bug_scan_task", scan_args)
    task_id = task["task_id"]
    print(f"task_id={task_id}")

    while True:
        status = call(mcp, "get_bug_scan_task_status", {"task_id": task_id, "wait_seconds": 5})
        print(f"[{time.strftime('%H:%M:%S')}] status={status['status']}  steps={status['steps'][-1:]}")
        if status["status"] != "running":
            print("\nFinal report:")
            print(json.dumps(status["result"], indent=2))
            break


if __name__ == "__main__":
    main()
