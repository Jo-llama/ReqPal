# backend/graph/process_graph.py — write a parsed BPMN model into Neo4j and read it back.
#
# Graph model (all nodes carry project_id, and `key` = "<project_id>:<bpmn id>"):
#
#   (:Participant {name})-[:OWNS]->(:Process {name})-[:HAS_STEP]->(:Step)
#   (:Step:Task | :Step:Gateway | :Step:Event {name, bpmn_type, lane})
#   (:Step)-[:NEXT {flow_id, name, condition}]->(:Step)          sequence flow inside a pool
#   (:Step)-[:SENDS_MESSAGE {flow_id, name}]->(:Step)             message flow between pools
#
# Step 2 of the plan will attach Requirement, UserStory, Stakeholder and Chunk nodes to Steps.

from __future__ import annotations

from typing import Any, Dict, List

from .bpmn_parser import ProcessModel
from .neo4j_client import database

CONSTRAINTS = [
    "CREATE CONSTRAINT step_key IF NOT EXISTS FOR (n:Step) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT process_key IF NOT EXISTS FOR (n:Process) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT participant_key IF NOT EXISTS FOR (n:Participant) REQUIRE n.key IS UNIQUE",
    "CREATE INDEX step_project IF NOT EXISTS FOR (n:Step) ON (n.project_id)",
]


def _key(project_id: int, bpmn_id: str) -> str:
    return f"{project_id}:{bpmn_id}"


def ensure_schema(driver) -> None:
    for stmt in CONSTRAINTS:
        driver.execute_query(stmt, database_=database())


def import_model(driver, model: ProcessModel, project_id: int, source_name: str = "") -> Dict[str, int]:
    """Replace this BPMN file's graph for the project with `model`. Idempotent."""
    ensure_schema(driver)
    source = model.definitions_id
    db = database()

    processes = [{"key": _key(project_id, p.id), "bpmn_id": p.id, "name": p.name,
                  "participant_key": _key(project_id, "participant:" + (p.participant or p.id)),
                  "participant": p.participant or p.name}
                 for p in model.processes]
    steps = [{"key": _key(project_id, s.id), "bpmn_id": s.id, "name": s.name, "bpmn_type": s.bpmn_type,
              "kind": s.kind, "lane": s.lane or "", "process_key": _key(project_id, s.process_id)}
             for s in model.steps]
    flows = [{"source": _key(project_id, f.source), "target": _key(project_id, f.target),
              "flow_id": f.id, "name": f.name, "condition": f.condition, "kind": f.kind}
             for f in model.flows]

    with driver.session(database=db) as session:
        session.execute_write(_write_model, project_id, source, source_name, processes, steps, flows)

    return {"processes": len(processes), "steps": len(steps),
            "sequence_flows": sum(f["kind"] == "sequence" for f in flows),
            "message_flows": sum(f["kind"] == "message" for f in flows)}


def _write_model(tx, project_id, source, source_name, processes, steps, flows):
    # Clear what an earlier import of the same BPMN file created for this project.
    tx.run("""
        MATCH (n) WHERE (n:Step OR n:Process OR n:Participant)
          AND n.project_id = $pid AND n.source = $source
        DETACH DELETE n
    """, pid=project_id, source=source)

    tx.run("""
        UNWIND $processes AS p
        MERGE (pt:Participant {key: p.participant_key})
          SET pt.name = p.participant, pt.project_id = $pid, pt.source = $source
        CREATE (pr:Process {key: p.key, bpmn_id: p.bpmn_id, name: p.name,
                            project_id: $pid, source: $source, source_name: $source_name})
        MERGE (pt)-[:OWNS]->(pr)
    """, processes=processes, pid=project_id, source=source, source_name=source_name)

    # Cypher can't parameterise labels, so run once per kind from a fixed whitelist (never user input).
    for kind in ("Task", "Gateway", "Event"):
        tx.run(f"""
            UNWIND $steps AS s
            WITH s WHERE s.kind = $kind
            MATCH (pr:Process {{key: s.process_key}})
            CREATE (st:Step:{kind} {{key: s.key, bpmn_id: s.bpmn_id, name: s.name, bpmn_type: s.bpmn_type,
                                     lane: s.lane, project_id: $pid, source: $source}})
            CREATE (pr)-[:HAS_STEP]->(st)
        """, steps=steps, kind=kind, pid=project_id, source=source)

    tx.run("""
        UNWIND $flows AS f
        WITH f WHERE f.kind = 'sequence'
        MATCH (a:Step {key: f.source}), (b:Step {key: f.target})
        CREATE (a)-[:NEXT {flow_id: f.flow_id, name: f.name, condition: f.condition}]->(b)
    """, flows=flows)
    tx.run("""
        UNWIND $flows AS f
        WITH f WHERE f.kind = 'message'
        MATCH (a:Step {key: f.source}), (b:Step {key: f.target})
        CREATE (a)-[:SENDS_MESSAGE {flow_id: f.flow_id, name: f.name}]->(b)
    """, flows=flows)


# ----------------------------
# Read side
# ----------------------------

def get_process_graph(driver, project_id: int) -> Dict[str, List[Dict[str, Any]]]:
    """Nodes and edges for a project's process map (shape suits vis-network / cytoscape)."""
    db = database()
    nodes, _, _ = driver.execute_query("""
        MATCH (pt:Participant)-[:OWNS]->(pr:Process)-[:HAS_STEP]->(s:Step)
        WHERE s.project_id = $pid
        RETURN s.key AS id, s.name AS name, s.bpmn_type AS bpmn_type,
               [l IN labels(s) WHERE l <> 'Step'][0] AS kind,
               s.lane AS lane, pr.name AS process, pt.name AS participant
        ORDER BY participant, id
    """, pid=project_id, database_=db)
    edges, _, _ = driver.execute_query("""
        MATCH (a:Step)-[r:NEXT|SENDS_MESSAGE]->(b:Step)
        WHERE a.project_id = $pid
        RETURN a.key AS source, b.key AS target, type(r) AS type, r.name AS name,
               r.condition AS condition
        ORDER BY source, target
    """, pid=project_id, database_=db)
    return {"nodes": [r.data() for r in nodes], "edges": [r.data() for r in edges]}


def get_paths(driver, project_id: int) -> List[Dict[str, Any]]:
    """Every start-to-end path through each process (BPMN 'variants')."""
    records, _, _ = driver.execute_query("""
        MATCH (pr:Process)-[:HAS_STEP]->(start:Event {bpmn_type: 'startEvent'})
        WHERE pr.project_id = $pid
        MATCH path = (start)-[:NEXT*]->(end:Event {bpmn_type: 'endEvent'})
        RETURN pr.name AS process, [n IN nodes(path) | n.name] AS steps,
               [r IN relationships(path) WHERE r.condition <> '' | r.condition] AS conditions
        ORDER BY process, size(steps)
    """, pid=project_id, database_=database())
    return [r.data() for r in records]


def get_handoffs(driver, project_id: int) -> List[Dict[str, Any]]:
    """Message flows between participants: where work crosses an organisational boundary."""
    records, _, _ = driver.execute_query("""
        MATCH (pa:Participant)-[:OWNS]->(:Process)-[:HAS_STEP]->(a:Step)-[m:SENDS_MESSAGE]->(b:Step)
              <-[:HAS_STEP]-(:Process)<-[:OWNS]-(pb:Participant)
        WHERE a.project_id = $pid
        RETURN pa.name AS from_participant, a.name AS from_step, m.name AS message,
               pb.name AS to_participant, b.name AS to_step
        ORDER BY from_participant, from_step
    """, pid=project_id, database_=database())
    return [r.data() for r in records]


def delete_project_graph(driver, project_id: int) -> int:
    _, summary, _ = driver.execute_query("""
        MATCH (n) WHERE (n:Step OR n:Process OR n:Participant) AND n.project_id = $pid
        DETACH DELETE n
    """, pid=project_id, database_=database())
    return summary.counters.nodes_deleted
