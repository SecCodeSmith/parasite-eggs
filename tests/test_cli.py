"""Tests for the argparse entry point in parasite_eggs.__main__."""

import pytest

from parasite_eggs.__main__ import main

SUBCOMMANDS = ("prepare", "analyze", "check-gpu", "train", "evaluate", "predict")


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0


@pytest.mark.parametrize("subcommand", SUBCOMMANDS)
def test_help_lists_subcommand(capsys, subcommand):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert subcommand in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["frobnicate"], []])
def test_unknown_or_missing_subcommand_exits_nonzero(capsys, argv):
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code != 0
