import json

import pytest
from scripts.audit_toy import newest, report, window


def test_equal_budget_reverse_scan_and_partial_line(tmp_path, capsys):
    m = tmp_path / "metrics.jsonl"
    e = tmp_path / "episodes.jsonl"

    def metric(i):
        return {
            "iteration": i,
            "samples": 16 if i == 1 else 8,
            "episodes": 1,
            "collect_s": 1,
            "update_s": 1,
            "optimizer_steps": 1,
            "kl_stop": True,
            "stop_kl": 0.04 if i == 3 else None,
        }

    def episode(i):
        return {
            "iteration": i,
            "scene": "toy_l0_4",
            "reached": False,
            "captured": False,
            "settled": False,
            "reason": "timeout",
            "distance_m": 3.0,
            "toy_events": 0,
            "extra": "步" * 90000,
        }

    m.write_text("".join(json.dumps(metric(i)) + "\n" for i in range(1, 4)) + '{"iter')
    e.write_text("".join(json.dumps(episode(i), ensure_ascii=False) + "\n" for i in range(1, 5)))
    assert [r["iteration"] for r in newest(e)] == [4, 3, 2, 1]
    metrics, rows = window(tmp_path, 16)
    assert [r["iteration"] for r in rows] == [3, 2]
    report(rows, metrics)
    text = capsys.readouterr().out
    assert "拒绝批有记录 1" in text and "诊断覆盖 0/2" in text
    assert len(window(tmp_path, 16, 1)[1]) == 1
    with pytest.raises(ValueError, match="rollouts"):
        window(tmp_path, 10)
    e.write_text("")
    with pytest.raises(ValueError, match="counts"):
        window(tmp_path, 16)
