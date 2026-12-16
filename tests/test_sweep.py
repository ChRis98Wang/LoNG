import csv
from unittest.mock import Mock

import pytest

from long_t1.sweep import main


def result(success, failure=0., slip=0., phase=0.):
    return dict(success_rate=success, failure_rate=failure, timeout_rate=1 - success - failure,
                mean_distance_m=1., slip_m_s=slip, phase_mae=phase, mean_duration_s=4.)


@pytest.fixture
def cli(tmp_path):
    path = tmp_path / "test.pt"
    path.touch()
    return ["--checkpoint", str(path), "--csv", str(tmp_path / "phase.csv"), "--seed", "12",
            "--episodes", "4", "--scene", "post", "--duty", "0.6", "--frequency-hz", "1.65"]


def test_paired_grid_and_independent_holdout(cli, tmp_path, capsys):
    mock = Mock(side_effect=[result(0., 0.), result(.5, .5), result(.5, .25, .1),
                             result(.5, .25, .02, .5), result(.5, .25, .02, .1), result(0.)])
    main(cli + ["--hind-shift", "-0.02", "0", "0.02", "0.03", "0.04",
                "--holdout-seed", "100"], evaluator=mock)
    assert [call.args[1:] for call in mock.call_args_list] == [(4, 12, "post")] * 5 + [(4, 100, "post")]
    assert mock.call_args.kwargs == dict(device="cpu", frequency_hz=1.65, duty=.6, hind_shift=.04)
    with (tmp_path / "phase.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [float(row["hind_shift"]) for row in rows] == [.04, .03, .02, 0., -.02, .04]
    assert rows[-1]["split"] == "holdout" and rows[-1]["meets_min_success"] == "False"
    assert "留出复测未通过" in capsys.readouterr().out


def test_no_qualified_candidate(cli, capsys):
    mock = Mock(return_value=result(0., 1.))
    main(cli + ["--holdout-seed", "100"], evaluator=mock)
    assert mock.call_count == 3
    assert "未通过基本到达率" in capsys.readouterr().out


def test_search_cartesian_product(cli, capsys):
    mock = Mock(return_value=result(1.))
    main(cli + ["--frequency-hz", "1.65", "1.75", "--duty", "0.58", "0.6"], evaluator=mock)
    assert mock.call_count == 12
    assert "--seed 1016" in capsys.readouterr().out


def test_overlapping_seed_ranges_are_rejected(cli):
    mock = Mock()
    with pytest.raises(SystemExit):
        main(cli + ["--holdout-seed", "14"], evaluator=mock)
    mock.assert_not_called()


def test_checkpoint_must_stay_frozen(cli, tmp_path):
    def replace_snapshot(*args, **kwargs):
        new = tmp_path / "new.pt"
        new.touch()
        new.replace(tmp_path / "test.pt")
        return result(1.)

    with pytest.raises(RuntimeError, match="Checkpoint changed"):
        main(cli, evaluator=replace_snapshot)
