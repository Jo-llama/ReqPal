import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = os.path.join(os.path.dirname(__file__), "data")


def read_data(name: str) -> bytes:
    with open(os.path.join(DATA, name), "rb") as f:
        return f.read()
