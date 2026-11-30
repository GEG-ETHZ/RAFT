import sys
from pathlib import Path

import pytest
import yaml
from scripts import well_config_testing as runner


@pytest.mark.parametrize(
    ("t_end", "years"),
    [(9.467e8, "30"), (1.578e9, "50"), (12.5 * 365.25 * 24 * 60 * 60, "12.5")],
)
def test_outflow_filename_uses_configured_end_time(t_end: float, years: str) -> None:
    assert runner._outflow_filename("doublet", -9.81, False, t_end) == (
        f"outflow_doublet_grav_noTEcool_{years}years.log"
    )


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--setup", "all", "--cases", "all"], ["doublet", "five-spot", "winerack"]),
        (["--setup", "doublet", "--cases", "all"], ["doublet"]),
        (["--setup", "five-spot", "--cases", "all"], ["five-spot"]),
        (["--setup", "winerack", "--cases", "all"], ["winerack"]),
    ],
)
def test_setup_selection_runs_all_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str], expected: list[str]
) -> None:
    setups: dict[str, runner.SetupDef] = {}
    for key in runner.SETUPS:
        config_path = tmp_path / f"{key}.yaml"
        config = {
            "mesh": {"file": "example.msh"},
            "material": {"solid": {"b_BB": [1]}},
            "simulation": {
                "output_directory": str(tmp_path / "outputs" / key),
                "t_end": 1.578e9 if key == "doublet" else 9.467e8,
            },
        }
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        setups[key] = {"name": key, "config": config_path}

    calls: list[tuple[str, float, bool]] = []

    def fake_main(*, config_name: str, config_dir: Path, verbosity: str) -> None:
        assert verbosity == "lite"
        cfg = yaml.safe_load((config_dir / config_name).read_text(encoding="utf-8"))
        output = Path(cfg["simulation"]["output_directory"])
        calls.append((output.name, cfg["simulation"]["gravity"], "b_BB" in cfg["material"]["solid"]))
        run_output = output / Path(config_name).stem
        run_output.mkdir(parents=True)
        (run_output / "outflow.log").write_text("outflow data", encoding="utf-8")

    monkeypatch.setattr(runner, "SETUPS", setups)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["well_config_testing.py", *arguments])
    runner.main_cli()

    assert calls == [
        (key, gravity, cooling)
        for key in expected
        for gravity, cooling in [(case["gravity"], case["te_cooling"]) for case in runner.CASE_DEFS]
    ]
    pattern_names = {"doublet": "doublet", "five-spot": "5spot", "winerack": "winerack"}
    for key in expected:
        years = "50" if key == "doublet" else "30"
        for case, suffix in zip(
            runner.CASE_DEFS, ("nograv_TEcool", "nograv_noTEcool", "grav_TEcool"), strict=True
        ):
            case_dir = tmp_path / "outputs" / key / runner._output_subfolder(case["title"])
            log = case_dir / f"outflow_{pattern_names[key]}_{suffix}_{years}years.log"
            assert log.read_text(encoding="utf-8") == "outflow data"
            assert (tmp_path / "outputs" / "outflow_logs" / log.name).read_text(
                encoding="utf-8"
            ) == "outflow data"
            assert not (case_dir / "outflow.log").exists()


def test_collect_outflow_logs_copies_existing_files_and_overwrites_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    outputs = tmp_path / "outputs"
    first = outputs / "a"
    second = outputs / "b" / "nested"
    destination = outputs / "outflow_logs"
    for directory in (first, second, destination):
        directory.mkdir(parents=True)
    (first / "outflow.log").write_text("first", encoding="utf-8")
    (second / "outflow.log").write_text("second", encoding="utf-8")
    (first / "outflow_doublet_nograv_TEcool_50years.log").write_text("named", encoding="utf-8")
    (first / "run.log").write_text("not an outflow log", encoding="utf-8")
    (destination / "outflow.log").write_text("old copy", encoding="utf-8")

    runner._collect_outflow_logs()
    runner._collect_outflow_logs()

    assert (destination / "outflow.log").read_text(encoding="utf-8") == "second"
    assert (destination / "outflow_doublet_nograv_TEcool_50years.log").read_text(encoding="utf-8") == "named"
    assert not (destination / "run.log").exists()
    assert (first / "outflow.log").read_text(encoding="utf-8") == "first"


def test_invalid_setup_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["well_config_testing.py", "--setup", "invalid"])
    with pytest.raises(SystemExit) as exc:
        runner.main_cli()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("selection", "expected"),
    [("1", "doublet"), ("2", "five-spot"), ("3", "winerack"), ("4", "all")],
)
def test_menu_dispatches_selection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], selection: str, expected: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["well_config_testing.py"])
    answers = iter([selection, "all"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    calls: list[tuple[str, str, list[int] | None]] = []

    def fake_run_all_cases(verbosity: str, setup_choice: str, cases: list[int] | None = None) -> None:
        calls.append((verbosity, setup_choice, cases))

    monkeypatch.setattr(runner, "run_all_cases", fake_run_all_cases)
    runner.main_cli()
    assert calls == [("lite", expected, [1, 2, 3])]
    output = capsys.readouterr().out
    assert all(
        name in output
        for name in (
            "symmetric doublet",
            "symmetric five-spot",
            "wine-rack",
            "all",
            "no gravity with TE cooling",
        )
    )


def test_menu_reprompts_on_invalid_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = iter(["", "5", "hello", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert runner._prompt_setup() == "five-spot"
    assert capsys.readouterr().out.count("Invalid selection") == 3


def test_case_menu_reprompts_on_invalid_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = iter(["", "5", "hello", "1,3"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert runner._prompt_cases() == [1, 3]
    assert capsys.readouterr().out.count("Invalid selection") == 3


def test_case_selection_filters_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "doublet.yaml"
    config = {
        "mesh": {"file": "example.msh"},
        "material": {"solid": {"b_BB": [1]}},
        "simulation": {"output_directory": str(tmp_path / "doublet"), "t_end": 1.578e9},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(runner, "SETUPS", {"doublet": {"name": "doublet", "config": config_path}})
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["well_config_testing.py", "--setup", "doublet", "--cases", "1,3"])

    calls: list[float] = []

    def fake_main(*, config_name: str, config_dir: Path, verbosity: str) -> None:
        assert verbosity == "lite"
        cfg = yaml.safe_load((config_dir / config_name).read_text(encoding="utf-8"))
        calls.append(cfg["simulation"]["gravity"])
        run_output = tmp_path / "doublet" / Path(config_name).stem
        run_output.mkdir(parents=True)
        (run_output / "outflow.log").write_text("outflow data", encoding="utf-8")

    monkeypatch.setattr(runner, "main", fake_main)
    runner.main_cli()
    assert calls == [runner.CASE_DEFS[0]["gravity"], runner.CASE_DEFS[2]["gravity"]]
    assert (tmp_path / "doublet" / "1 (no gravity with TE cooling)").is_dir()
    assert (tmp_path / "doublet" / "3 (gravity and TE cooling)").is_dir()
    assert not (tmp_path / "doublet" / "2 (no gravity w-o TE cooling)").exists()


def test_menu_reports_end_of_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["well_config_testing.py"])

    def end_input(_: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", end_input)
    with pytest.raises(SystemExit) as exc:
        runner.main_cli()
    assert exc.value.code == 2
    assert "No selection provided" in capsys.readouterr().err
