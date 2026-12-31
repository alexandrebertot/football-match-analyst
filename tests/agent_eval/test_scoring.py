from typing import Any

import pytest

from football_agent.agent_eval.scoring import (
    Fact,
    ToolCall,
    answered_in,
    called_expected_tool,
    fact_found,
    normalize_text,
    score_case,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Saint-Étienne", "saint-etienne"),
        ("57,9 %", "57.9%"),
        ("57,9\u00a0%", "57.9%"),
        ("M’gladbach", "m'gladbach"),
        ("won 2 – 1", "won 2-1"),
        ("won 2:1", "won 2-1"),
        ("  Man   City ", "man city"),
    ],
)
def test_normalize_text_makes_spellings_comparable(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    "answer", ["They have a 57.9% chance.", "Home win: 57,9 %", "about 58% to win"]
)
def test_fact_found_accepts_any_listed_spelling(answer: str) -> None:
    home_win = Fact("home win probability", ("57.9%", "58%", "0.579"))

    assert fact_found(home_win, answer)


@pytest.mark.parametrize("answer", ["Founded in 2015.", "A 1.5 goal average.", "15.5 shots"])
def test_fact_found_never_matches_a_number_inside_another_one(answer: str) -> None:
    assert not fact_found(Fact("points", ("15",)), answer)


@pytest.mark.parametrize("score", ["0-0", "1-0"])
def test_fact_found_never_takes_part_of_a_date_for_a_score(score: str) -> None:
    assert not fact_found(Fact("score", (score,)), "Played on 2026-10-01 and 2026-10-04.")


@pytest.mark.parametrize("score", ["0-0", "5-0"])
def test_fact_found_never_takes_part_of_a_kick_off_time_for_a_score(score: str) -> None:
    assert not fact_found(Fact("score", (score,)), "Kick-off at 20:00, then 15:00.")


def test_fact_found_ignores_case_and_accents() -> None:
    assert fact_found(Fact("leader", ("Saint-Étienne",)), "SAINT-ETIENNE leads the table.")


@pytest.mark.parametrize("answer", ["**Lens** lead.", "_Lens_ lead.", "- Lens: 13 points"])
def test_fact_found_sees_a_word_through_markdown(answer: str) -> None:
    assert fact_found(Fact("leader", ("Lens",)), answer)


REAL_INTER = Fact(
    "score of Real Madrid vs Inter",
    ("2-1", "1-2"),
    home=("Real Madrid", "Real Madrid CF"),
    away=("Inter", "FC Internazionale Milano"),
)


@pytest.mark.parametrize(
    "answer",
    [
        "- Real Madrid vs Inter: 2-1",
        "**Real Madrid** 2 – 1 **Inter**",
        "| Sep 9 | Real Madrid CF | Inter | 2-1 | 1-0 |",
        # In a sentence, the winner's goals come first whatever the order of the teams.
        "Inter lost 2-1 to Real Madrid.",
        "Inter's last match was against Real Madrid. The final score was 2-1 (Real Madrid won).",
        "Real Madrid beat Inter 2-1 (Real Madrid led 1-0 at half-time).",
        # The first team written gives the order, even when one is repeated.
        "| Real Madrid vs Inter | Real Madrid | 2-1 | 1-0 |",
        # A team under another name: the order of the goals cannot be checked.
        "Real Madrid 1-2 Internazionale",
        "| Los Blancos vs Inter | Real Madrid | 2-1 |",
        # In a table, the end of a row and the start of the next one are not a match.
        "| Real Madrid | Inter | 2-1 |\n| Real Madrid | Lens | 1-0 |",
        # The half-time score is not mistaken for a reversed final score.
        "Real Madrid 2-1 Inter (half-time: Real Madrid 0-1 Inter)",
    ],
)
def test_fact_found_accepts_a_match_with_its_home_team_first(answer: str) -> None:
    assert fact_found(REAL_INTER, answer)


@pytest.mark.parametrize(
    "answer",
    [
        "- Real Madrid vs Inter: 1-2",
        "Real Madrid 1-2 Inter",
        "Inter 2-1 Real Madrid",
        # The right winner, but as if Inter had played at home.
        "Inter 1-2 Real Madrid",
        "| Sep 9 | Inter | Real Madrid CF | 2-1 | 0-1 |",
        "Real Madrid contre Inter : 1-2",
        "| Real Madrid vs Inter | Real Madrid | Inter | 1-2 |",
    ],
)
def test_fact_found_refuses_a_match_in_the_wrong_order(answer: str) -> None:
    assert not fact_found(REAL_INTER, answer)


def test_fact_found_wants_the_home_team_first_for_a_draw_too() -> None:
    draw = Fact("score of Lens vs Nice", ("1-1", "1-1"), home=("Lens",), away=("Nice",))

    assert fact_found(draw, "Lens 1-1 Nice")
    assert not fact_found(draw, "Nice 1-1 Lens")


def last_match(score: str, reversed_score: str) -> Fact:
    """The score of Lazio's last match, away at Venezia."""
    return Fact(
        "score of Venezia vs Lazio",
        (score, reversed_score),
        home=("Venezia",),
        away=("Lazio",),
        subject=("Lazio",),
    )


def test_fact_found_refuses_the_right_score_with_the_wrong_winner() -> None:
    lazio_won = last_match("0-2", "2-0")

    assert fact_found(lazio_won, "They played against **Venezia** away and **won** 0-2.")
    assert not fact_found(lazio_won, "They played against **Venezia** at home and lost 0-2.")


def test_fact_found_accepts_an_answer_that_announces_no_winner() -> None:
    assert fact_found(last_match("0-2", "2-0"), "Venezia 0-2 Lazio")


def test_fact_found_checks_no_winner_after_a_draw() -> None:
    assert fact_found(last_match("1-1", "1-1"), "Lazio drew 1-1 after they lost the ball.")


BOLOGNA = (
    "Bologna's last Serie A match was a 1-1 draw against Torino, played on Saturday, "
    "September 19th, 2026."
)
CHAMPIONS_LEAGUE_IN_ITALIAN = (
    "Ecco i risultati della Champions League di giovedì 10 settembre 2026:\n\n"
    "| Home Team | Away Team | Risultato |\n|---|---|---|\n| Fenerbahçe | Roma | 1-1 |"
)
LILLE_IN_FRENCH = "Lille est le favori du match contre Le Havre, avec 58,5 % de chances."


# Answers, or excerpts of answers, from the first evaluation runs, and a French one.
@pytest.mark.parametrize(
    ("answer", "language", "expected"),
    [
        (BOLOGNA, "en", True),
        (CHAMPIONS_LEAGUE_IN_ITALIAN, "en", False),
        (CHAMPIONS_LEAGUE_IN_ITALIAN, "fr", False),
        (LILLE_IN_FRENCH, "fr", True),
        (LILLE_IN_FRENCH, "en", False),
        ("2-1", "en", False),
    ],
)
def test_answered_in_recognises_the_language_of_the_answer(
    answer: str, language: str, expected: bool
) -> None:
    assert answered_in(answer, language) is expected


def test_called_expected_tool_accepts_any_listed_tool_on_the_right_competition() -> None:
    calls = [ToolCall("get_matches", {"competition": "PL"}, "{}")]

    assert called_expected_tool(calls, ("get_team_form", "get_matches"), "PL")
    assert not called_expected_tool(calls, ("get_team_form", "get_matches"), "FL1")
    assert not called_expected_tool(calls, ("get_standings",), "PL")


def test_score_case_succeeds_only_with_the_right_tool_and_every_fact() -> None:
    calls = [
        ToolCall("get_standings", {"league": "FL1"}, "Error: unexpected keyword 'league'"),
        ToolCall("get_standings", {"competition": "FL1"}, "{}"),
    ]
    facts = [Fact("leader", ("Monaco",)), Fact("points", ("13",))]

    def score(answer: str) -> dict[str, Any]:
        return score_case(answer, calls, ("get_standings",), "FL1", facts, "en")

    complete = score("Monaco are top of the table with 13 points.")
    partial = score("Monaco are top of the table.")
    italian = score("Il Monaco è primo in classifica con 13 points.")

    assert complete == {
        "right_tool": True,
        "facts_found": 2,
        "facts_expected": 2,
        "right_language": True,
        "failed_calls": 1,
        "success": True,
    }
    assert (partial["facts_found"], partial["success"]) == (1, False)
    assert (italian["facts_found"], italian["right_language"], italian["success"]) == (
        2,
        False,
        False,
    )
