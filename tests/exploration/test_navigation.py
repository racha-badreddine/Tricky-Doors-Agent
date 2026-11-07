from tricky_doors.exploration.navigation import first_hop
from tricky_doors.memory.world_model import WorldModel


def test_first_hop_multi_step():
    w = WorldModel()
    w.state.transitions = {"a/to_b": "b", "b/to_c": "c", "a/to_x": "x"}
    assert first_hop(w, "a", "c") == "to_b"
    assert first_hop(w, "a", "a") is None
    assert first_hop(w, "c", "a") is None        # no known path back
