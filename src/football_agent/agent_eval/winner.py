import re

# How an answer announces a result, in English and in French, once its text is normalised.
WON = r"\b(?:won|wins|winning|beat|beating|defeated|gagne|gagnant|remporte|remportant|battu)\b"
LOST = r"\b(?:lost|loses|losing|(?:was|were) (?:beaten|defeated)|perdu|perdant)\b"
VICTORY = r"\b(?:victory|win|victoire|favou?r|faveur)"
DEFEAT = r"\b(?:loss|defeat|defaite)"
OF = r" (?:for|of|pour|de|du|d') ?(?:l[ea] |l')?"
AGAINST = r" (?:to|over|against|contre|face a) (?:l[ea] |l')?"
THEY = r"\b(?:they|ils?|elle)\b"
HALF_TIME = r"\bhalf|\bmi-temps"


def claimed_winners(text: str, team: str, opponent: str) -> set[str]:
    """Who the normalised `text` announces as the winner: 'team', 'opponent', both when it
    contradicts itself or also tells other matches, or none.

    `team`, the team the question is about, and `opponent` are patterns of their names.
    """
    winners = set()
    # The full stop of "1. FC Koln" does not end a sentence.
    for sentence in re.split(r"(?<! 1)[.!?;]\s|\n|\(", text):
        # The team that led at half-time is not the winner.
        if re.search(HALF_TIME, sentence):
            continue
        # "They played Lyon and won": the subject may be far from its verb, and the opponent
        # named in between is not the winner. So the opponent only counts right before the verb.
        # "With" brings a new subject: "Lyon 1-2 Lens, with the visitors winning".
        subject = rf"(?:{team}|{THEY})(?:(?!{WON}|{LOST}|\bwith\b).)*"
        rival = rf"{opponent}(?: (?!and |et )\w+)? "
        rival_won = re.search(
            f"{rival}{WON}|{VICTORY}{OF}{opponent}|{DEFEAT}{AGAINST}{opponent}|{DEFEAT}{OF}{team}",
            sentence,
        )
        rival_lost = re.search(
            f"{rival}{LOST}|{VICTORY}{OF}{team}|{DEFEAT}{OF}{opponent}|{VICTORY}{AGAINST}{opponent}",
            sentence,
        )
        if rival_won or (not rival_lost and re.search(f"{subject}{LOST}", sentence)):
            winners.add("opponent")
        if rival_lost or (not rival_won and re.search(f"{subject}{WON}", sentence)):
            winners.add("team")
    return winners
