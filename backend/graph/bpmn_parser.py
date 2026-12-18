# backend/graph/bpmn_parser.py — turn a BPMN 2.0 XML file into a plain Python model.
#
# Pure parsing, no Neo4j. Kept separate so it can be unit-tested and reused.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from defusedxml import ElementTree as ET

BPMN_NS = "http://www.omg.org/spec/BPMN/20100524/MODEL"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"

TASK_TYPES = {
    "task", "userTask", "serviceTask", "manualTask", "scriptTask",
    "businessRuleTask", "sendTask", "receiveTask", "callActivity", "subProcess",
}


def _local(tag: str) -> str:
    """'{ns}userTask' -> 'userTask'."""
    return tag.rsplit("}", 1)[-1]


def _kind(bpmn_type: str) -> Optional[str]:
    """Map a BPMN element type to one of our step kinds, or None if it is not a step."""
    if bpmn_type in TASK_TYPES:
        return "Task"
    if bpmn_type.endswith("Gateway"):
        return "Gateway"
    if bpmn_type.endswith("Event"):
        return "Event"
    return None


@dataclass
class Step:
    id: str
    name: str
    bpmn_type: str          # e.g. "task", "exclusiveGateway", "startEvent"
    kind: str               # "Task" | "Gateway" | "Event"
    process_id: str
    lane: Optional[str] = None


@dataclass
class Flow:
    id: str
    source: str
    target: str
    name: str = ""
    condition: str = ""
    kind: str = "sequence"  # "sequence" | "message"


@dataclass
class Process:
    id: str
    name: str
    participant: Optional[str] = None


@dataclass
class ProcessModel:
    definitions_id: str
    processes: List[Process] = field(default_factory=list)
    steps: List[Step] = field(default_factory=list)
    flows: List[Flow] = field(default_factory=list)

    def step(self, step_id: str) -> Step:
        return next(s for s in self.steps if s.id == step_id)


def parse_bpmn(xml: bytes | str) -> ProcessModel:
    """Parse BPMN 2.0 XML. Raises ValueError if it is not a BPMN definitions document."""
    if isinstance(xml, str):
        xml = xml.encode("utf-8")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ValueError(f"Not valid XML: {e}") from e

    if _local(root.tag) != "definitions" or not root.tag.startswith("{" + BPMN_NS):
        raise ValueError("Not a BPMN 2.0 file (missing bpmn:definitions root)")

    ns = {"bpmn": BPMN_NS}
    model = ProcessModel(definitions_id=root.get("id") or "definitions")

    # Pools: participant -> process
    participant_by_process: Dict[str, str] = {}
    for p in root.iterfind(".//bpmn:collaboration/bpmn:participant", ns):
        if p.get("processRef"):
            participant_by_process[p.get("processRef")] = p.get("name") or p.get("id")

    for proc in root.iterfind("bpmn:process", ns):
        pid = proc.get("id")
        participant = participant_by_process.get(pid)
        model.processes.append(Process(id=pid, name=proc.get("name") or participant or pid,
                                       participant=participant))

        # Lanes: flowNodeRef -> lane name
        lane_of: Dict[str, str] = {}
        for lane in proc.iterfind(".//bpmn:laneSet/bpmn:lane", ns):
            for ref in lane.iterfind("bpmn:flowNodeRef", ns):
                lane_of[(ref.text or "").strip()] = lane.get("name") or lane.get("id")

        for el in proc:
            t = _local(el.tag)
            kind = _kind(t)
            if kind:
                sid = el.get("id")
                model.steps.append(Step(id=sid, name=(el.get("name") or sid).strip(), bpmn_type=t,
                                        kind=kind, process_id=pid, lane=lane_of.get(sid)))
            elif t == "sequenceFlow":
                cond = el.find("bpmn:conditionExpression", ns)
                model.flows.append(Flow(id=el.get("id"), source=el.get("sourceRef"),
                                        target=el.get("targetRef"), name=el.get("name") or "",
                                        condition=(cond.text or "").strip() if cond is not None else ""))

    for mf in root.iterfind(".//bpmn:collaboration/bpmn:messageFlow", ns):
        model.flows.append(Flow(id=mf.get("id"), source=mf.get("sourceRef"), target=mf.get("targetRef"),
                                name=mf.get("name") or "", kind="message"))

    # Drop flows pointing at things we did not model (e.g. a message flow to a whole pool).
    known = {s.id for s in model.steps}
    model.flows = [f for f in model.flows if f.source in known and f.target in known]
    return model
