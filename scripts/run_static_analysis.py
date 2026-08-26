"""Call the run_static_analysis MCP tool directly from a terminal - no LLM,
no chat loop, no browser. Runs Ruff and Bandit (whichever are actually
installed - see static_analyzers.py) against a project's real source code.

Separate from call_tool.py's start_bug_scan_task flow: that tool's pattern
pre-filter + LLM review has never called into Ruff/Bandit - this is the
one, distinct tool that does (see static_analysis_service.py).

Run (from the project root, with the venv active):
    .venv\\Scripts\\python.exe scripts/run_static_analysis.py <project_path>

    --json-only  Print ONLY the final run_static_analysis result, as a
                 single JSON object - no progress sentences, no
                 registration block. Use this when redirecting to a file
                 (e.g. `> output.json`) so the file is valid JSON on its
                 own, loadable with json.load() with no cleanup needed.

Examples:
    .venv\\Scripts\\python.exe scripts/run_static_analysis.py C:\\Users\\Empiric\\BSA_chatbot
    .venv\\Scripts\\python.exe scripts/run_static_analysis.py C:\\Users\\Empiric\\BSA_chatbot --json-only > output.json
"""

import argparse
import asyncio
import json

from mcp_project.core.server import create_server


def call(mcp, name: str, arguments: dict) -> dict | list:
    result = asyncio.run(mcp.call_tool(name, arguments))
    blocks = [json.loads(block.text) for block in result.content if hasattr(block, "text")]
    if result.is_error:
        raise RuntimeError(blocks[0] if len(blocks) == 1 else blocks)
    return blocks[0] if len(blocks) == 1 else blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project_path", help="Local folder to register and analyze")
    parser.add_argument(
        "--json-only", action="store_true",
        help="Print only the final result as one JSON object (no progress text) - safe to redirect straight to a .json file",
    )
    args = parser.parse_args()

    mcp = create_server()

    if not args.json_only:
        print(f"Registering {args.project_path} ...")
    project = call(mcp, "register_project", {"path": args.project_path})
    if not args.json_only:
        print(json.dumps(project, indent=2))
        print("\nRunning static analysis (Ruff/Bandit, no LLM) ...")

    result = call(mcp, "run_static_analysis", {"project_id": project["project_id"]})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
