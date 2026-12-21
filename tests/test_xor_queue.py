import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import xor_queue  # noqa: E402


def test_parse_seeds():
    assert xor_queue.parse_seeds("0-3") == [0, 1, 2, 3]
    assert xor_queue.parse_seeds("0,3,5-6") == [0, 3, 5, 6]


def test_init_and_claim_order(tmp_path):
    args = type("A", (), dict(queue=str(tmp_path), config="c.yaml", tag="t", seeds="0-1", arms=["A", "R"],
                                script="xor_recall.py", extra=[]))
    xor_queue.init(args)
    assert len(list((tmp_path / "pending").iterdir())) == 4
    # a GPU worker restricted to R never takes an A job
    job = xor_queue.claim(tmp_path, ["R"])
    assert json.loads(job.read_text())["arm"] == "R"
    # a CPU worker takes A first
    job = xor_queue.claim(tmp_path, ["A", "R"])
    spec = json.loads(job.read_text())
    assert spec["arm"] == "A" and spec["argv"][-1] == "t_A_seed0"
    assert len(list((tmp_path / "running").iterdir())) == 2
