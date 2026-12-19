"""Replay of real phone runs through exploration (issue #95)."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from tricky_doors.sim.replay import format_table, load_observation, main, read_rows, replay_run, write_html

FIXTURES = Path(__file__).parents[1] / "fixtures" / "real_runs"
B2 = FIXTURES / "colab_b2-20261215-173230"
PERCEPTION = FIXTURES / "colab_perception-20261215-164855"


# Steps where main's exploration now proposes something else than the phone did on 15 Dec, and why.
# These changes are intended; a new difference means an exploration rule changed a phone decision.
#   back:          leave-unproductive (#88): 4+ taps in the screen without progress -> tap back
#   wooden barrel: pickup-words (#94): a 15 px "key" box gets no item prior; the barrel opened the lock on the phone
#   back (step 3): background boxes (#92): the "blue-tiled floor" (69% of the screen, kind unknown) is not an
#                  object; nothing else is untried on the board, so explore leaves it
# And since issue #105 (duplicate boxes, novelty without noise):
#   B2 6:  the screw on the top bar was tapped at step 5 and counts for the bar (same label, nested)
#   B2 8:  boxes on the board are no longer "new" because the wall behind them changed -> leave rule
#   B2 12: the same box under its other label ("jar" / "broom", IoU ~1.0); B2 13: that box was tried -> back
#   PERCEPTION 1: the same box under its other label ("heart diagram" / "book with wolf emblem")
#   PERCEPTION 2: the phone tapped that book again; it was tried at step 1
#   PERCEPTION 5: the phone tapped the second box of an already tried book -> leave rule
# (B2 7 differed before and now equals the phone again.)
# And since issue #114 (breadth first): the phone walked the chain scene _0002 -> _0003 -> _0004 and never went
# back to the room; a close-up entered from another close-up is now left ("back") while the room has objects
# it never tapped: B2 6, 7, 8, 9, 10, 12, 13, 14. (B2 8 and 13 were "back" before for the leave rule.)
B2_CHANGED = {3: "back", 6: "back", 7: "back", 8: "back", 9: "back", 10: "back", 12: "back", 13: "back",
              14: "back"}
# Since #114 (breadth first): PERCEPTION 10, 11: a second-level close-up is left, the room has untried objects.
PERCEPTION_CHANGED = {1: "book with wolf emblem", 2: "small potion", 5: "back", 6: "back", 7: "back",
                      9: "wooden barrel", 10: "back", 11: "back"}


def _changed(rr) -> dict[int, str]:
    return {s.step: s.proposal_label for s in rr.steps if not s.same}


@pytest.fixture
def config(cfg_path):
    return cfg_path()


@pytest.fixture(scope="module")
def b2_replay():
    """One replay of each fixture run (about a second each) for the tests that only read it."""
    return replay_run(B2, Path(__file__).parents[2] / "configs" / "default.yaml")


@pytest.fixture(scope="module")
def perception_replay():
    return replay_run(PERCEPTION, Path(__file__).parents[2] / "configs" / "default.yaml")


def test_b2_run_differs_from_the_phone_only_where_a_rule_changed(b2_replay):
    """The method check: main's exploration picks what the phone did, except the steps in ``B2_CHANGED``."""
    rr = b2_replay
    assert len(rr.steps) == 14 and not rr.skipped
    assert [s.step for s in rr.steps] == list(range(1, 15))
    assert _changed(rr) == B2_CHANGED and rr.same_count == 14 - len(B2_CHANGED)
    assert all(s.proposal_target == s.phone_target and s.proposal_kind == "tap" for s in rr.steps if s.same)
    assert "the room has untried objects" in rr.steps[5].rationale          # step 6: breadth first (#114)
    assert rr.steps[2].phone_label == "blue-tiled floor"                       # step 3: the floor, now dropped
    assert [s.phone_label for s in rr.steps][:3] == ["chest", "wooden barrel", "blue-tiled floor"]


def test_perception_run_matches_and_skips_failed_captures(perception_replay):
    rr = perception_replay
    assert len(rr.steps) == 11 and _changed(rr) == PERCEPTION_CHANGED
    assert rr.same_count == 11 - len(PERCEPTION_CHANGED)
    reasons = [s.reason for s in rr.skipped]
    assert len(reasons) == 3 and all("perception failed" in r and "failed_000" in r for r in reasons)
    assert rr.steps[-1].note.startswith("could not capture")                    # step 11: the phone tap failed


def test_table_lists_every_step_and_the_skipped_ones(perception_replay):
    text = format_table(perception_replay)
    assert f"{11 - len(PERCEPTION_CHANGED)}/11 proposals equal the phone's choice" in text
    assert text.count("skipped step 11") == 3
    assert "| heart diagram" in text and "| yes" in text


def test_html_has_one_section_per_step(b2_replay, tmp_path):
    out = write_html(b2_replay, tmp_path / "out" / "report.html")
    page = out.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert page.count("<section ") == 14
    assert all(f'id="step{i}"' in page for i in range(1, 15))
    assert page.count("<svg ") == 14 and page.count("<rect ") > 14
    assert f"{14 - len(B2_CHANGED)} of 14 proposals equal the phone" in page
    assert "<img" not in page                                                   # fixtures have no screenshots


def test_html_references_frames_by_relative_path_and_copies_nothing(b2_replay, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(B2, run)
    (run / "frames").mkdir()
    png = (b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + (2340).to_bytes(4, "big")
           + (1080).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00")
    for i in range(15):
        (run / "frames" / f"obs_{i:04d}.png").write_bytes(png)
    out = tmp_path / "reports" / "r.html"
    write_html(dataclasses.replace(b2_replay, run_dir=run), out)       # same steps, frames of the copy
    page = out.read_text(encoding="utf-8")
    assert page.count('<img src="../run/frames/obs_') == 14
    assert 'viewBox="0 0 2340 1080"' in page
    assert sorted(p.name for p in out.parent.iterdir()) == ["r.html"]            # nothing was copied


def test_phone_and_proposal_boxes_are_drawn_apart_when_they_differ(config, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(B2, run)
    rows = read_rows(run)
    rows[0]["action_detail"]["target"] = rows[1]["action_detail"]["target"]      # pretend the phone tapped another box
    rows[0]["action"] = f"tap({rows[0]['action_detail']['target']})"
    (run / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    rr = replay_run(run, config)
    assert not rr.steps[0].same and rr.same_count == 14 - len(B2_CHANGED) - 1
    page = write_html(rr, tmp_path / "x.html").read_text(encoding="utf-8")
    assert "different choice" in page and ">exploration<" in page and ">phone<" in page


def test_missing_and_broken_observation_files_are_skipped(config, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(B2, run)
    (run / "observations" / "obs_0003.json").unlink()                           # before step 4: missing
    (run / "observations" / "obs_0006.json").write_text("{not json", encoding="utf-8")   # before step 7: broken
    rr = replay_run(run, config)
    assert [s.step for s in rr.steps if s.step in (4, 7)] == []
    assert {s.step for s in rr.skipped} >= {4, 7}
    assert any("missing" in s.reason for s in rr.skipped) and any("broken" in s.reason for s in rr.skipped)
    assert len(rr.steps) + len([s for s in rr.skipped if s.step is not None]) >= 14
    with pytest.raises(ValueError, match="missing"):
        load_observation(run, "obs_0003")


def test_a_run_with_only_failed_observations_has_nothing_to_replay(config, tmp_path):
    run = tmp_path / "run"
    (run / "observations").mkdir(parents=True)
    (run / "steps.jsonl").write_text(
        json.dumps({"step": 1, "perception_error": "boom", "attempt": 1, "failed_ref": "failed_0000"}) + "\n",
        encoding="utf-8")
    (run / "observations" / "failed_0000.json").write_text("{}", encoding="utf-8")
    rr = replay_run(run, config)
    assert rr.steps == [] and len(rr.skipped) == 1


def test_command_line(config, tmp_path, capsys):
    out = tmp_path / "cli.html"
    assert main([str(B2), "--config", str(config), "--html", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"{14 - len(B2_CHANGED)}/14 proposals equal the phone's choice" in printed and out.is_file()
    assert main([str(tmp_path / "nothing")]) == 2
