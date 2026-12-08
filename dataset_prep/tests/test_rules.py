"""Project rules, checked in every phase (git-based checks skip outside a git checkout)."""

import re
import subprocess

import pytest

from sms.dataset import load_index

MAX_LINES_PER_TASK = 150


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture(scope="module")
def phase_tag():
    try:
        return git("describe", "--tags", "--match", "phase-*-start", "--abbrev=0")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("no git checkout or no phase-N-start tag")


def test_each_task_adds_under_150_lines_of_code(phase_tag):
    n = re.search(r"phase-(\d+)-start", phase_tag).group(1)
    for sha in git("rev-list", f"{phase_tag}..HEAD").split():
        message = git("log", "-1", "--format=%s", sha)
        if not message.startswith(f"P{n}.T"):
            continue
        added = sum(int(line.split()[0]) for line in git("show", "--numstat", "--format=", sha, "--", ":(top)*.py").splitlines()
                    if line and line.split()[0].isdigit())
        assert added < MAX_LINES_PER_TASK, f"{message}: {added} lines of Python added"


def test_test_split_is_locked(monkeypatch):
    monkeypatch.delenv("FINAL_TEST", raising=False)
    with pytest.raises(PermissionError):
        load_index("test")


def test_decisions_log_has_new_lines(phase_tag):
    diff = git("diff", "--numstat", phase_tag, "--", ":(top,glob)**/decisions.md")
    added = sum(int(line.split()[0]) for line in diff.splitlines() if line.split()[0].isdigit())
    assert added > 0, f"decisions.md has no new lines since {phase_tag}"
