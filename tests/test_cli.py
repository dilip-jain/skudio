"""Tests for the CLI launch contract."""

from __future__ import annotations

from unittest.mock import patch

from click.testing import CliRunner

from skudio.cli import main


def test_no_browser_does_not_open_browser() -> None:
    """Test: --no-browser suppresses browser launch."""
    runner = CliRunner()
    with (
        patch("skudio.cli.subprocess.run") as run,
        patch("skudio.cli.webbrowser.open") as open_browser,
    ):
        run.return_value.returncode = 0
        result = runner.invoke(main, ["--no-browser", "--no-token"])

    assert result.exit_code == 0
    open_browser.assert_not_called()


def test_browser_opens_by_default() -> None:
    """Test: browser launch is enabled by default."""
    runner = CliRunner()
    with (
        patch("skudio.cli.subprocess.run") as run,
        patch("skudio.cli.webbrowser.open") as open_browser,
    ):
        run.return_value.returncode = 0
        result = runner.invoke(main, ["--no-token"])

    assert result.exit_code == 0
    open_browser.assert_called_once()


def test_streamlit_exit_code_is_propagated() -> None:
    """Test: CLI returns the UI process exit status."""
    runner = CliRunner()
    with patch("skudio.cli.subprocess.run") as run, patch("skudio.cli.webbrowser.open"):
        run.return_value.returncode = 7
        result = runner.invoke(main, ["--no-browser", "--no-token"])

    assert result.exit_code == 7
