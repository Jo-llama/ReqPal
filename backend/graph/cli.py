# backend/graph/cli.py — import a BPMN file and print sanity checks.
#
#   python -m backend.graph.cli import tests/data/onboarding.bpmn --project-id 1
#   python -m backend.graph.cli show --project-id 1

from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

from . import neo4j_client
from .bpmn_parser import parse_bpmn
from .process_graph import get_handoffs, get_paths, get_process_graph, import_model


def _show(driver, project_id: int) -> None:
    g = get_process_graph(driver, project_id)
    print(f"\n{len(g['nodes'])} steps, {len(g['edges'])} flows in project {project_id}\n")
    print("Paths (start -> end):")
    for p in get_paths(driver, project_id):
        cond = f"   [{', '.join(p['conditions'])}]" if p["conditions"] else ""
        print(f"  {p['process']}: " + " -> ".join(p["steps"]) + cond)
    print("\nHandoffs between participants:")
    for h in get_handoffs(driver, project_id):
        print(f"  {h['from_participant']} / {h['from_step']}  --{h['message']}-->  "
              f"{h['to_participant']} / {h['to_step']}")


def main(argv=None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m backend.graph.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="Import a BPMN file into Neo4j")
    imp.add_argument("path")
    imp.add_argument("--project-id", type=int, required=True)
    imp.add_argument("--json", action="store_true", help="Print the graph as JSON instead")
    show = sub.add_parser("show", help="Print paths and handoffs for a project")
    show.add_argument("--project-id", type=int, required=True)
    args = ap.parse_args(argv)

    driver = neo4j_client.get_driver()
    if driver is None:
        print("NEO4J_URI is not set. Start Neo4j with `docker compose up -d neo4j` and set it in .env.",
              file=sys.stderr)
        return 1

    try:
        if args.cmd == "import":
            with open(args.path, "rb") as f:
                model = parse_bpmn(f.read())
            counts = import_model(driver, model, args.project_id, os.path.basename(args.path))
            print("Imported:", counts)
            if args.json:
                print(json.dumps(get_process_graph(driver, args.project_id), indent=2))
                return 0
        _show(driver, args.project_id)
    finally:
        neo4j_client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
