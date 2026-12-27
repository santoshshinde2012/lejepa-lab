"""Results, command line and charts."""

from pathlib import Path

import numpy as np
import pytest

from poc.experiments import ALL_EXPERIMENTS
from poc.experiments.by_hand import ByHand
from poc.results import ResultStore

ROOT = Path(__file__).resolve().parents[1]


def test_results_round_trip(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "results")
    store.save("x", {"a": np.float64(1.5), "b": np.arange(3)})
    assert store.load("x") == {"a": 1.5, "b": [0, 1, 2]}


def test_results_reject_what_json_cannot_hold(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="cannot store"):
        ResultStore(tmp_path).save("x", {"a": object()})


def test_experiment_names_are_unique_and_numbered() -> None:
    names = [e.name for e in ALL_EXPERIMENTS]
    assert len(set(names)) == len(names)
    assert [n[:2] for n in names] == [f"{i:02d}" for i in range(1, len(names) + 1)]
    assert len(names) == 6


def test_by_hand_experiment_is_deterministic() -> None:
    assert ByHand(1).run() == ByHand(1).run()
    assert ByHand(1).run()["collapse"]["mse_collapsed"] == 0.0


def test_draw_all_accepts_any_result_reader_and_figure_registry(tmp_path: Path) -> None:
    from poc.figures import by_hand_sigreg, draw_all

    store = ResultStore(ROOT / "results")

    class Reader:
        def load(self, name: str) -> object:
            return store.load(name)

    drawn = list(draw_all(Reader(), tmp_path, figures={"by_hand": by_hand_sigreg}))
    assert drawn == [tmp_path / "by_hand.png"]
    assert drawn[0].stat().st_size > 0


def test_cli_list_and_run_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from poc.__main__ import main

    main(["list"])
    listed = capsys.readouterr().out
    assert "by_hand" in listed and "latent_rollout" in listed

    monkeypatch.setattr("poc.__main__.describe_machine", lambda: {"cpu": "test"})
    store = ResultStore(tmp_path / "results")
    main(["run", "by_hand"], store=store, figures_dir=tmp_path / "figures", threads=1)
    assert (tmp_path / "results" / "00_machine.json").exists()
    assert len(store.load("01_by_hand")["clouds"]) == 3


def test_every_registered_chart_is_drawn(tmp_path: Path) -> None:
    """Every chart in the FIGURES registry is drawn and saved as a PNG in the given folder."""
    from poc.figures import FIGURES, draw_all

    store = ResultStore(ROOT / "results")
    drawn = list(draw_all(store, tmp_path))
    assert {p.name for p in drawn} == {f"{name}.png" for name in FIGURES}
    assert all(p.stat().st_size > 0 for p in drawn)
    assert len(drawn) == 7


def test_no_temporary_prototype_files_left() -> None:
    leftovers = [p.name for p in ROOT.iterdir() if p.name.startswith(("proto", "check", "dbg"))]
    assert leftovers == []
