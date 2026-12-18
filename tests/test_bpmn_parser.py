import pytest

from backend.graph.bpmn_parser import parse_bpmn
from tests.conftest import read_data


@pytest.fixture(scope="module")
def model():
    return parse_bpmn(read_data("onboarding.bpmn"))


def test_processes_and_participants(model):
    assert {(p.id, p.participant) for p in model.processes} == {
        ("Process_Customer", "Customer"),
        ("Process_Company", "Company"),
    }


def test_step_kinds(model):
    kinds = {}
    for s in model.steps:
        kinds[s.kind] = kinds.get(s.kind, 0) + 1
    assert kinds == {"Task": 10, "Gateway": 1, "Event": 4}


def test_gateway_conditions(model):
    conds = {f.target: f.condition for f in model.flows if f.source == "Comp_GW_Risk"}
    assert conds == {
        "Comp_Task_ManualReview": 'risk == "high"',
        "Comp_Task_AutoApprove": 'risk == "low"',
    }


def test_message_flows(model):
    msgs = [f for f in model.flows if f.kind == "message"]
    assert len(msgs) == 3
    assert model.step(msgs[0].source).process_id != model.step(msgs[0].target).process_id


def test_lanes():
    xml = b"""<?xml version="1.0"?>
    <bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" id="D">
      <bpmn:process id="P">
        <bpmn:laneSet><bpmn:lane id="L1" name="Compliance"><bpmn:flowNodeRef>T1</bpmn:flowNodeRef></bpmn:lane></bpmn:laneSet>
        <bpmn:userTask id="T1" name="Review" />
        <bpmn:serviceTask id="T2" name="Score" />
        <bpmn:sequenceFlow id="F1" sourceRef="T1" targetRef="T2" />
      </bpmn:process>
    </bpmn:definitions>"""
    m = parse_bpmn(xml)
    assert m.step("T1").lane == "Compliance" and m.step("T1").bpmn_type == "userTask"
    assert m.step("T2").lane is None
    assert [(f.source, f.target) for f in m.flows] == [("T1", "T2")]


@pytest.mark.parametrize("bad", [b"not xml", b"<html><body/></html>"])
def test_rejects_non_bpmn(bad):
    with pytest.raises(ValueError):
        parse_bpmn(bad)


def test_rejects_entity_expansion():
    bomb = b"""<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>
    <bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL">&b;</bpmn:definitions>"""
    with pytest.raises(Exception):
        parse_bpmn(bomb)
