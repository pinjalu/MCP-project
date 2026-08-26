"""Call the run_static_analysis MCP tool directly from a terminal - no LLM,
no chat loop, no browser. Runs Ruff and Bandit (whichever are actually
installed - see static_analyzers.py) against a project's real source code.

Separate from call_tool.py's start_bug_scan_task flow: that tool's pattern
pre-filter + LLM review has never called into Ruff/Bandit - this is the
one, distinct tool that does (see static_analysis_service.py).

Run (from the project root, with the venv active):
    .venv\\Scripts\\python.exe scripts/run_static_analysis.py <project_path>

Example:
    .venv\\Scripts\\python.exe scripts/run_static_analysis.py C:\\Users\\Empiric\\BSA_chatbot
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
    args = parser.parse_args()

    mcp = create_server()

    print(f"Registering {args.project_path} ...")
    project = call(mcp, "register_project", {"path": args.project_path})
    print(json.dumps(project, indent=2))

    print("\nRunning static analysis (Ruff/Bandit, no LLM) ...")
    result = call(mcp, "run_static_analysis", {"project_id": project["project_id"]})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
