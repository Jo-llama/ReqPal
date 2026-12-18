# backend/graph/neo4j_client.py — one shared Neo4j driver, configured from env.
#
# Neo4j is optional: if NEO4J_URI is not set, graph features are switched off
# and the rest of ReqPal works as before.

from __future__ import annotations

import os
from typing import Optional

_driver = None


def is_enabled() -> bool:
    return bool((os.getenv("NEO4J_URI") or "").strip())


def get_driver():
    """Return the shared driver, or None when Neo4j is not configured."""
    global _driver
    if not is_enabled():
        return None
    if _driver is None:
        from neo4j import GraphDatabase

        _driver = GraphDatabase.driver(
            os.environ["NEO4J_URI"].strip(),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
        )
    return _driver


def database() -> Optional[str]:
    return (os.getenv("NEO4J_DATABASE") or "").strip() or None


def status() -> dict:
    """Small health summary for /health."""
    if not is_enabled():
        return {"enabled": False}
    try:
        get_driver().verify_connectivity()
        return {"enabled": True, "connected": True}
    except Exception as e:  # pragma: no cover - depends on a live server
        return {"enabled": True, "connected": False, "error": str(e)[:200]}


def close() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None
