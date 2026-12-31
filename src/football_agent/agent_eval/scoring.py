import re
from dataclasses import dataclass
from typing import Any

from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

from football_agent.agent_eval.winner import claimed_winners
from football_agent.tools import normalize_name

# LLMs often write typographic dashes and apostrophes where the tools return plain ones.
PLAIN_CHARACTERS = str.maketrans({"–": "-", "—": "-", "−": "-", "’": "'", "‘": "'"})
# langdetect samples the text at random: a fixed seed gives the same verdict for the same answer.
DetectorFactory.seed = 0
# What may stand between two teams and their score in a list or a table: "PSG vs Lyon: 2-1",
# "| PSG | Lyon | 2-1 |". Words are excluded: in "Lyon lost 2-1 to PSG", the order of the goals is
# not the order of the teams.
SEPARATOR = r"(?:[\s|:*-]|\bvs?\b\.?|\bcontre\b)*"


@dataclass(frozen=True)
class Fact:
    """Something the answer must state, with every spelling accepted for it.

    A score also has the names of its `home` and `away` teams: its spellings are then the score
    seen from the home team, followed by the score seen from the away team. `subject` is the one
    of both teams that the question is about, if any.
    """

    description: str
    spellings: tuple[str, ...]
    home: tuple[str, ...] = ()
    away: tuple[str, ...] = ()
    subject: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: str


def normalize_text(text: str) -> str:
    """Make spellings comparable: '57,9 %' and '57.9%', '2 – 1' and '2:1' and '2-1',
    'M’gladbach' and "M'gladbach", 'Étienne' and 'etienne'."""
    text = normalize_name(text).translate(PLAIN_CHARACTERS)
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    text = re.sub(r"(\d)\s*:\s*(\d)", r"\1-\2", text)
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s+%", "%", text)
    return re.sub(r"\s+", " ", text)


def whole_word(spellings: tuple[str, ...]) -> str:
    """A pattern for any of the spellings as a whole word: '15' must not match inside '2015',
    '1.5' or '15.5'."""
    # [^\W_] is a letter or a digit: unlike \w it excludes "_", so Markdown italics like
    # "_Lens_" still count as the whole word "lens".
    # Longest first, so that "Real Madrid CF" is not read as "Real Madrid" followed by "CF".
    longest_first = sorted(map(normalize_text, spellings), key=len, reverse=True)
    any_spelling = "|".join(map(re.escape, longest_first))
    return rf"(?<![^\W_])(?<!\.)(?:{any_spelling})(?![^\W_]|\.\d)"


def fact_found(fact: Fact, answer: str) -> bool:
    """Whether the answer states the fact in one of its accepted spellings, without writing a
    match in the wrong order or announcing the wrong winner."""
    stated = re.search(whole_word(fact.spellings), normalize_text(answer)) is not None
    return stated and not fixture_reversed(fact, answer) and not wrong_winner(fact, answer)


def fixture_reversed(fact: Fact, answer: str) -> bool:
    """Whether the answer only writes the score next to its teams in the wrong order: PSG 2-1 Lyon,
    played in Paris, is neither 'PSG 1-2 Lyon' nor 'Lyon 1-2 PSG', as the home team comes first.
    False when it never writes both teams next to the score."""
    if not fact.home:
        return False
    home, away, score = whole_word(fact.home), whole_word(fact.away), whole_word(fact.spellings)
    # Teams and scores that follow each other with nothing but separators between them. A team
    # after "vs" is not the first one: the team before it goes by a name we do not know.
    fixture = re.compile(rf"(?<!vs )(?:(?:{home}|{away}|{score}){SEPARATOR})+")
    right_orders = set()
    # Line by line: in a table, the end of a row and the start of the next one are not a match.
    for line in answer.splitlines():
        for written in fixture.finditer(normalize_text(line)):
            home_place, away_place, goals = (
                re.search(pattern, written[0]) for pattern in (home, away, score)
            )
            if home_place and away_place and goals:
                home_first = home_place.start() < away_place.start()
                right_orders.add(home_first and goals[0] == fact.spellings[0])
    return right_orders == {False}


def wrong_winner(fact: Fact, answer: str) -> bool:
    """Whether the answer only announces the team that lost as the winner, such as 'PSG lost 2-1'
    when they won 2-1. False for a draw, or when it announces no winner we can recognise."""
    if not fact.subject:
        return False
    home_goals, away_goals = map(int, fact.spellings[0].split("-"))
    if home_goals == away_goals:
        return False
    winner = fact.home if home_goals > away_goals else fact.away
    opponent = fact.away if fact.subject == fact.home else fact.home
    text = "\n".join(normalize_text(line) for line in answer.replace("*", "").splitlines())
    winners = claimed_winners(text, whole_word(fact.subject), whole_word(opponent))
    return bool(winners) and ("team" if winner == fact.subject else "opponent") not in winners


def answered_in(answer: str, language: str) -> bool:
    """Whether the answer is written in `language` ('en', 'fr'…), the language of its question."""
    try:
        return detect(answer) == language
    except LangDetectException:
        # An answer without any letter (empty, or only figures) is in no language.
        return False


def called_expected_tool(calls: list[ToolCall], tools: tuple[str, ...], competition: str) -> bool:
    """Whether one of the tools that can answer the question was called on the right competition."""
    return any(
        call.name in tools and call.arguments.get("competition") == competition for call in calls
    )


def score_case(
    answer: str,
    calls: list[ToolCall],
    tools: tuple[str, ...],
    competition: str,
    facts: list[Fact],
    language: str,
) -> dict[str, Any]:
    """Score one answer: right tool, facts stated, language, and tool calls that failed along
    the way.

    A failed call that the agent then fixed does not make the answer fail.
    """
    found = sum(fact_found(fact, answer) for fact in facts)
    right_tool = called_expected_tool(calls, tools, competition)
    right_language = answered_in(answer, language)
    return {
        "right_tool": right_tool,
        "facts_found": found,
        "facts_expected": len(facts),
        "right_language": right_language,
        "failed_calls": sum(call.result.startswith("Error:") for call in calls),
        "success": right_tool and found == len(facts) and right_language,
    }
