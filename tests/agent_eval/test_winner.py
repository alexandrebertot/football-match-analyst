import pytest

from football_agent.agent_eval.winner import claimed_winners


# Lyon is the team the question is about. The sentences come from recorded answers, with the
# team names changed, and are normalised: lower case and no accents.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("lyon won that game.", {"team"}),
        ("they faced lens and won 4-0.", {"team"}),
        ("they played lens at home and won.", {"team"}),
        ("lyon a remporte ce match", {"team"}),
        ("the final score was 2-1 in favor of lyon", {"team"}),
        ("a 5-1 victory over lens", {"team"}),
        ("lens lost 2-0", {"team"}),
        ("they played against lens at home and lost 0-2.", {"opponent"}),
        ("lyon a perdu ce match a domicile", {"opponent"}),
        ("the final score was 3-2, with lens winning at home", {"opponent"}),
        ("lens munich won the match", {"opponent"}),
        ("a 2-1 loss to lens", {"opponent"}),
        ("this was a loss for lyon", {"opponent"}),
        ("lens defeated visiting lyon 2-0", {"opponent"}),
    ],
)
def test_claimed_winners_finds_who_the_result_is_about(text: str, expected: set[str]) -> None:
    assert claimed_winners(text, "lyon", "lens") == expected


@pytest.mark.parametrize(
    "text",
    [
        "lyon played lens on saturday.",
        # The team that led at half-time is not the winner.
        "the half-time score was 1-0 in favor of lens",
        "la mi-temps etait en faveur de lens",
        # An unknown name for one of the teams.
        "les gones won 2-1",
        "the score was lens 2-1 lyon, with the visitors winning",
    ],
)
def test_claimed_winners_is_empty_without_a_clear_winner(text: str) -> None:
    assert claimed_winners(text, "lyon", "lens") == set()


def test_claimed_winners_keeps_both_when_older_matches_are_told_too() -> None:
    text = "they lost 1-2.\nearlier, lyon beat nice 4-0"

    assert claimed_winners(text, "lyon", "lens") == {"team", "opponent"}


def test_claimed_winners_reads_a_club_name_with_a_full_stop() -> None:
    assert claimed_winners("a 2-1 loss to 1. fc koln", "hsv", r"1\. fc koln") == {"opponent"}
