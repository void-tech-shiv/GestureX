from gesturex.demo import CONNECTIONS

def test_topology():
    assert len(CONNECTIONS)==21
    assert {i for edge in CONNECTIONS for i in edge}==set(range(21))
    assert all(a!=b for a,b in CONNECTIONS)
