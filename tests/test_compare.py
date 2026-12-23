"""`agora compare`: two transcripts side by side, computed without a model, safe to share."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from agora.cli import cli
from agora.compare import build_comparison, headline, render_comparison, write_comparison
from agora.transcript import build_transcript, save_transcript

EVIL = '<script>alert("x")</script><img src=x onerror=alert(1)>'


def _transcript(turns, scores=(0.25, 0.5), **kw):
    """``turns``: one dict per round, speaker name -> text."""
    names = list(dict.fromkeys(name for rnd in turns for name in rnd))
    args = dict(
        topic="Ban cars?",
        agent_configs=[{"name": n} for n in names],
        planned_rounds=len(turns),
        provider_label="fake/one",
        history=[
            {"round": i, "phase": "opening", "agent": name, "text": text}
            for i, rnd in enumerate(turns, 1) for name, text in rnd.items()
        ],
        synthesis="Synthesis.",
        consensus_scores=list(scores),
    )
    args.update(kw)
    return build_transcript(**args)


FOR, AGAINST = "POSITION: I support it.", "POSITION: I oppose it."


def _pair():
    a = _transcript([{"Ada": FOR, "Bo": AGAINST, "Cy": FOR}, {"Ada": FOR, "Bo": FOR, "Cy": "No line."}])
    b = _transcript(
        [{"Ada": FOR, "Bo": AGAINST, "Di": FOR}, {"Ada": AGAINST, "Bo": FOR, "Di": FOR}, {"Ada": AGAINST, "Bo": FOR, "Di": FOR}],
        scores=(0.4, 0.5, 0.3), provider_label="fake/two",
    )
    return a, b


def _row(page: str, first_cell: str) -> list[str]:
    """The cells of the first table row that starts with ``first_cell``, without tags."""
    row = re.search(rf"<tr><td>{re.escape(first_cell)}</td>.*?</tr>", page)
    assert row, f"no row {first_cell!r}"
    return [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<td>(.*?)</td>", row.group())]


def test_speakers_are_matched_by_name_and_closing_stances_compared():
    c = build_comparison(*_pair())
    got = {s["name"]: (s["present"], s["closing"], s["same_closing"]) for s in c["speakers"]}
    assert got == {
        "Ada": ([True, True], ["for", "against"], False),
        "Bo": ([True, True], ["for", "for"], True),
        "Cy": ([True, False], ["for", None], None),
        "Di": ([False, True], [None, "for"], None),
    }
    assert headline(c) == (
        "1 of 2 comparable speaker(s) ended with a different stance. Final consensus: A 50%, B 30%."
    )


def test_page_shows_stance_changes_round_by_round():
    page = render_comparison(*_pair())
    assert _row(page, "Ada") == ["Ada", "R1 for R2 for", "R1 for R2 against R3 against", "different (for / against)"]
    assert _row(page, "Bo")[3] == "same (for)"
    assert _row(page, "Cy")[1:] == ["R1 for R2 -", "", "only in A"]
    assert _row(page, "Di")[3] == "only in B"


def test_consensus_difference_and_a_round_only_one_debate_had():
    page = render_comparison(*_pair())
    assert _row(page, "Round 1") == ["Round 1", "25%", "40%", "+15 points"]
    assert _row(page, "Round 2") == ["Round 2", "50%", "50%", "same"]
    assert _row(page, "Round 3") == ["Round 3", "not held", "30%", ""]


def test_a_missing_score_is_said_not_shown_as_zero():
    a, b = _pair()
    a["rounds"][-1]["consensus"] = None
    page = render_comparison(a, b)
    assert _row(page, "Round 2") == ["Round 2", "no score", "50%", ""]
    assert "Final consensus: A no score, B 30%." in page


def test_setup_names_what_was_different():
    page = render_comparison(*_pair())
    assert _row(page, "Model") == ["Model", "fake/one", "fake/two", "different"]
    assert _row(page, "Format") == ["Format", "none", "none", "same"]
    assert _row(page, "Rounds") == ["Rounds", "2 of 2 planned", "3 of 3 planned", "different"]


def test_open_questions_show_the_latest_crux_of_each_speaker():
    a = _transcript([{"Ada": f"CRUX: Old one?\n{FOR}"}, {"Ada": f"CRUX: Do buses run at night?\n{FOR}", "Bo": FOR}])
    b = _transcript([{"Ada": FOR, "Bo": FOR}])
    page = render_comparison(a, b)
    questions = page[page.index("<h2>Open questions"):page.index("<h2>Scorecards")]
    assert _row(questions, "Ada") == ["Ada", "Do buses run at night? (round 2)", "-"]
    assert "Old one?" not in page
    assert "<td>Bo</td>" not in questions  # named none in either debate
    assert "No speaker named a crux in either debate." in render_comparison(b, _transcript([{"Ada": FOR}]))


def test_no_stated_position_is_not_counted_as_agreement():
    a, b = (_transcript([{"Ada": "Nothing."}], scores=(0.1,), provider_label=p) for p in ("x", "y"))
    c = build_comparison(a, b)
    assert c["speakers"][0]["same_closing"] is None
    assert "cannot be compared" in headline(c)


def test_model_text_is_escaped_and_nothing_is_loaded():
    fmt = {"id": "x", "name": EVIL, "disclaimer": f"Not advice. {EVIL}"}
    card = {"id": "E1", "title": EVIL, "text": EVIL, "truncated": False}
    evil = _transcript(
        [{EVIL: f"{EVIL}\nCRUX: {EVIL}\nPOSITION: for {EVIL}"}], topic=EVIL, provider_label=EVIL,
        synthesis=EVIL, debate_format=fmt, evidence=[card],
    )
    other = dict(evil, topic=f"Other {EVIL}")
    page = render_comparison(evil, other)
    assert not re.search(r"<(script|link|iframe|img|object|embed)\b", page, re.I)
    assert not re.search(r"https?://|@import|url\(", page, re.I)
    assert "default-src 'none'" in page
    assert page.count(f"Not advice. {'&lt;script&gt;'}") == 1  # one disclaimer, shared by both


def _save(tmp_path, *transcripts):
    return [save_transcript(tmp_path / f"{name}.json", t) for name, t in zip("ab", transcripts)]


def test_topics_must_match_unless_asked_otherwise(tmp_path):
    a, b = _pair()
    b["topic"] = "  ban  CARS"  # case, spacing and the question mark do not make another topic
    path, _ = write_comparison(*_save(tmp_path, a, b))
    assert "Different topics" not in Path(path).read_text(encoding="utf-8")
    b["topic"] = "Ban bikes?"
    files = _save(tmp_path, a, b)
    with pytest.raises(ValueError, match="topics differ"):
        write_comparison(*files)
    path, _ = write_comparison(*files, any_topic=True)
    assert "Different topics.</strong> B debated: Ban bikes?" in Path(path).read_text(encoding="utf-8")


def test_cli_compares_two_real_dry_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("agora.cli.load_dotenv", lambda *a, **k: None)
    runner = CliRunner()
    files = []
    for name, extra in (("one", ["--rounds", "2"]), ("two", ["--rounds", "3"])):
        run = runner.invoke(cli, ["run", "--topic", "Ban cars?", "--preset", "neutral", "--dry-run", "--no-stream",
                                  "--output", str(tmp_path / name), *extra])
        assert run.exit_code == 0, run.output
        files.append(str(next((tmp_path / name).glob("*.json"))))
    result = runner.invoke(cli, ["compare", *files])
    assert result.exit_code == 0, result.output
    assert "Final consensus:" in result.output
    page = tmp_path / "one" / f"{Path(files[0]).stem}_vs_{Path(files[1]).stem}.html"
    assert "2 of 2 planned" in page.read_text(encoding="utf-8")


@pytest.mark.parametrize("break_it, message", [
    (lambda f: [f[0], f[0]], "given twice"),
    (lambda f: [f[0], _overwrite(f[1], {"schema": "other"})], "not an agora transcript"),
    (lambda f: [f[0], _overwrite(f[1], {"schema": "agora.transcript", "schema_version": 1})], "missing a field"),
])
def test_cli_refuses_bad_input_with_a_message(tmp_path, break_it, message):
    files = break_it(_save(tmp_path, *_pair()))
    result = CliRunner().invoke(cli, ["compare", *files])
    assert result.exit_code == 1
    assert message in " ".join(result.output.split())
    assert not list(tmp_path.glob("*.html"))


def _overwrite(path: str, data: dict) -> str:
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    return path
