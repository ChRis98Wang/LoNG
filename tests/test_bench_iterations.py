import json

import pytest

from scripts.bench_iterations import describe, paired, read_window


def test_compatible_iterations_only(tmp_path, capsys):
    rows = [
        {
            "iteration": i,
            "stage": "brake",
            "collect_s": 6.0,
            "update_s": 4.0,
            "samples": 512 * 64,
            "optimizer_steps": 12,
            "kl_stop": False,
            "accepted_samples": 512 * 64 * 3,
            "previous_iter_wall_s": 10.4,
        }
        for i in range(4)
    ]
    rows[1]["profile_tof_ms"] = 345
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"iter')
    baseline = read_window(tmp_path, 4)
    describe(baseline)
    result = [dict(r, collect_s=5.0) for r in baseline]
    result[0]["stage"] = "walk"
    result[1]["kl_stop"] = True
    result[2]["optimizer_steps"] = 1
    paired(baseline, result)
    text = capsys.readouterr().out
    assert "匹配轮数 1/4" in text and "用时变化 -10.0%" in text
    assert "345.00 ms  n=1" in text and "10.400 s" in text
    with pytest.raises(ValueError):
        read_window(tmp_path, 5)
    assert read_window(tmp_path, 1, 2)[0]["iteration"] == 2
