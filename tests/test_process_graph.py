"""Integration tests against a real Neo4j. Skipped unless NEO4J_URI is set:

    docker compose up -d neo4j
    NEO4J_URI=bolt://localhost:7687 NEO4J_PASSWORD=reqpal-dev-password pytest tests/test_process_graph.py
"""
import os

import pytest

from backend.graph import neo4j_client, process_graph
from backend.graph.bpmn_parser import parse_bpmn
from tests.conftest import read_data

pytestmark = pytest.mark.skipif(not os.getenv("NEO4J_URI"), reason="NEO4J_URI not set")

PID = 990001  # a project id no real project uses


@pytest.fixture(scope="module")
def driver():
    d = neo4j_client.get_driver()
    process_graph.import_model(d, parse_bpmn(read_data("onboarding.bpmn")), PID, "onboarding.bpmn")
    yield d
    process_graph.delete_project_graph(d, PID)
    neo4j_client.close()


def test_graph_shape(driver):
    g = process_graph.get_process_graph(driver, PID)
    assert len(g["nodes"]) == 15
    assert sum(e["type"] == "NEXT" for e in g["edges"]) == 14
    assert sum(e["type"] == "SENDS_MESSAGE" for e in g["edges"]) == 3


def test_reimport_is_idempotent(driver):
    process_graph.import_model(driver, parse_bpmn(read_data("onboarding.bpmn")), PID, "onboarding.bpmn")
    assert len(process_graph.get_process_graph(driver, PID)["nodes"]) == 15


def test_paths_follow_gateway(driver):
    company = [p for p in process_graph.get_paths(driver, PID) if p["process"] == "Company"]
    assert len(company) == 2
    assert {p["conditions"][0] for p in company} == {'risk == "high"', 'risk == "low"'}


def test_handoffs(driver):
    hs = process_graph.get_handoffs(driver, PID)
    assert sorted((h["from_participant"], h["message"]) for h in hs) == [
        ("Company", "Request KYC docs"),
        ("Company", "Send decision"),
        ("Customer", "Submit onboarding form"),
    ]
