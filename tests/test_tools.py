import inspect
import sqlite3
from datetime import date
from typing import Any

import httpx
import pytest

from football_agent.data_api import BASE_URL, FootballDataClient
from football_agent.tools import (
    TOOL_FUNCTIONS,
    TOOL_SCHEMAS,
    ToolContext,
    call_tool,
    find_team,
    format_score,
    format_tool_result,
    get_matches,
    get_standings,
    get_team_form,
    match_result,
    normalize_name,
    predict_match,
    season_label,
    summarize_match,
    summarize_standings,
    summarize_team_form,
    table_text,
)

TODAY = date(2026, 10, 3)

STANDINGS = {
    "competition": {"code": "FL1", "name": "Ligue 1"},
    "season": {"startDate": "2026-08-22", "endDate": "2027-05-29", "currentMatchday": 6},
    "standings": [
        {
            "type": "TOTAL",
            "table": [
                {
                    "position": 1,
                    "team": {"id": 548, "name": "AS Monaco FC", "shortName": "Monaco"},
                    "playedGames": 5,
                    "form": None,
                    "won": 4,
                    "draw": 1,
                    "lost": 0,
                    "points": 13,
                    "goalsFor": 8,
                    "goalsAgainst": 3,
                    "goalDifference": 5,
                }
            ],
        }
    ],
}

TEAMS = [
    {"id": 524, "name": "Paris Saint-Germain FC", "shortName": "PSG"},
    {"id": 1045, "name": "Paris FC", "shortName": "Paris FC"},
    {"id": 523, "name": "Olympique Lyonnais", "shortName": "Olympique Lyon"},
    {"id": 516, "name": "Olympique de Marseille", "shortName": "Marseille"},
    {"id": 527, "name": "AS Saint-Étienne", "shortName": "Saint-Étienne"},
    {"id": 98, "name": "AC Milan", "shortName": "Milan"},
    {"id": 108, "name": "FC Internazionale Milano", "shortName": "Inter"},
]


def make_match(
    home: str, away: str, full_time: dict[str, int | None], status: str
) -> dict[str, Any]:
    """Return a match shaped like the football-data.org API, with only the fields we read."""
    return {
        "utcDate": "2026-09-19T15:15:00Z",
        "status": status,
        "matchday": 5,
        "competition": {"code": "FL1", "name": "Ligue 1"},
        "homeTeam": {"id": 1045, "name": f"{home} full name", "shortName": home},
        "awayTeam": {"id": 576, "name": f"{away} full name", "shortName": away},
        "score": {
            "winner": None,
            "duration": "REGULAR",
            "fullTime": full_time,
            "halfTime": {"home": None, "away": None},
        },
    }


def test_format_score_joins_home_and_away_goals() -> None:
    assert format_score({"home": 2, "away": 1}) == "2-1"


def test_format_score_returns_none_for_unplayed_match() -> None:
    assert format_score({"home": None, "away": None}) is None


@pytest.mark.parametrize(
    ("start_date", "expected"),
    [("2026-08-22", "2026-27"), ("2026-09-08", "2026-27"), ("2099-08-01", "2099-00")],
)
def test_season_label_joins_start_year_and_next_year(start_date: str, expected: str) -> None:
    assert season_label(start_date) == expected


def test_summarize_standings_keeps_only_useful_fields_points_first() -> None:
    summary = summarize_standings(STANDINGS)
    expected_row = {
        "position": 1,
        "team": "Monaco",
        "points": 13,
        "played": 5,
        "won": 4,
        "drawn": 1,
        "lost": 0,
        "goals_for": 8,
        "goals_against": 3,
        "goal_difference": 5,
    }

    assert summary == {"competition": "Ligue 1", "season": "2026-27", "table": [expected_row]}
    assert list(summary["table"][0]) == list(expected_row)


def test_summarize_match_keeps_only_useful_fields_duration_last() -> None:
    match = make_match("Paris FC", "Strasbourg", {"home": 2, "away": 1}, "FINISHED")
    match["score"]["halfTime"] = {"home": 1, "away": 0}
    expected = {
        "date": "2026-09-19",
        "weekday": "Saturday",
        "matchday": 5,
        "home": "Paris FC",
        "away": "Strasbourg",
        "score": "2-1",
        "half_time": "1-0",
        "status": "FINISHED",
        "duration": "REGULAR",
    }

    summary = summarize_match(match)

    assert summary == expected
    assert list(summary) == list(expected)


@pytest.mark.parametrize(
    ("utc_date", "weekday"),
    [
        ("2026-09-21T19:00:00Z", "Monday"),
        ("2026-09-19T15:15:00Z", "Saturday"),
        ("2026-09-20T19:45:00Z", "Sunday"),
    ],
)
def test_summarize_match_gives_weekday_of_kickoff_date(utc_date: str, weekday: str) -> None:
    match = make_match("PSG", "Monaco", {"home": 1, "away": 0}, "FINISHED")
    match["utcDate"] = utc_date

    assert summarize_match(match)["weekday"] == weekday


def test_summarize_match_of_unplayed_match_has_no_score() -> None:
    match = make_match("PSG", "Monaco", {"home": None, "away": None}, "TIMED")

    summary = summarize_match(match)

    assert summary["score"] is None
    assert summary["half_time"] is None
    assert summary["status"] == "TIMED"


def test_normalize_name_ignores_case_accents_and_surrounding_spaces() -> None:
    assert normalize_name("  Saint-Étienne ") == "saint-etienne"


@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        ("PSG", 524),
        ("paris saint-germain fc", 524),
        ("Paris FC", 1045),
        ("saint-etienne", 527),
        ("Lyon", 523),
        ("Milan", 98),
    ],
)
def test_find_team_returns_the_only_matching_team(query: str, expected_id: int) -> None:
    assert find_team(TEAMS, query)["id"] == expected_id


def test_find_team_rejects_ambiguous_name_and_lists_candidates() -> None:
    with pytest.raises(ValueError, match="several teams: PSG, Paris FC"):
        find_team(TEAMS, "Paris")


def test_find_team_rejects_unknown_name_and_lists_available_teams() -> None:
    with pytest.raises(ValueError, match="No team matches 'OM'. Available teams: PSG, Paris FC"):
        find_team(TEAMS, "OM")


@pytest.mark.parametrize(
    ("winner", "team_id", "expected"),
    [
        ("HOME_TEAM", 1045, "W"),
        ("HOME_TEAM", 576, "L"),
        ("AWAY_TEAM", 576, "W"),
        ("DRAW", 1045, "D"),
    ],
)
def test_match_result_is_seen_from_the_given_team(winner: str, team_id: int, expected: str) -> None:
    match = make_match("Paris FC", "Strasbourg", {"home": 0, "away": 0}, "FINISHED")
    match["score"]["winner"] = winner

    assert match_result(match, team_id) == expected


def test_summarize_team_form_builds_form_in_match_order() -> None:
    win = make_match("Paris FC", "Strasbourg", {"home": 2, "away": 1}, "FINISHED")
    win["score"]["winner"] = "HOME_TEAM"
    loss = make_match("Paris FC", "Monaco", {"home": 0, "away": 3}, "FINISHED")
    loss["score"]["winner"] = "AWAY_TEAM"
    paris_fc = {"id": 1045, "name": "Paris FC", "shortName": "Paris FC"}

    form = summarize_team_form({"matches": [win, loss]}, paris_fc)

    assert form["team"] == "Paris FC"
    assert form["form"] == "WL"
    assert [match["result"] for match in form["matches"]] == ["W", "L"]
    assert form["matches"][0]["score"] == "2-1"


def test_summarize_team_form_counts_record_and_points() -> None:
    # 3 wins, 2 draws and 1 loss: distinct counts, so swapping two counters cannot go unnoticed.
    matches = []
    for winner in ["HOME_TEAM", "DRAW", "HOME_TEAM", "AWAY_TEAM", "DRAW", "HOME_TEAM"]:
        match = make_match("Paris FC", "Monaco", {"home": 0, "away": 0}, "FINISHED")
        match["score"]["winner"] = winner
        matches.append(match)
    paris_fc = {"id": 1045, "name": "Paris FC", "shortName": "Paris FC"}

    form = summarize_team_form({"matches": matches}, paris_fc)

    assert form["form"] == "WDWLDW"
    assert (form["played"], form["won"], form["drawn"], form["lost"]) == (6, 3, 2, 1)
    assert form["points"] == 11


def tool_context(
    cache: sqlite3.Connection,
    responses: dict[str, Any],
    requests: list[httpx.Request],
    predictor: Any = None,
) -> ToolContext:
    """Return a context whose fake API answers each URL path with `responses[path]`."""

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=responses[request.url.path])

    http = httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handle))
    return ToolContext(football=FootballDataClient(http, cache), predictor=predictor, today=TODAY)


def test_get_standings_tool_returns_summarized_table_of_requested_season(
    cache: sqlite3.Connection,
) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {"/v4/competitions/FL1/standings": STANDINGS}, requests)

    table = get_standings(context, "FL1", season=2025)

    assert table == summarize_standings(STANDINGS)
    assert requests[0].url.params["season"] == "2025"


def test_get_matches_tool_converts_iso_dates(cache: sqlite3.Connection) -> None:
    requests: list[httpx.Request] = []
    finished = make_match("Paris FC", "Strasbourg", {"home": 2, "away": 1}, "FINISHED")
    context = tool_context(
        cache, {"/v4/competitions/FL1/matches": {"matches": [finished]}}, requests
    )

    matches = get_matches(context, "FL1", "2026-09-19", "2026-09-20")

    assert matches == [summarize_match(finished)]
    assert requests[0].url.params["dateFrom"] == "2026-09-19"
    assert requests[0].url.params["dateTo"] == "2026-09-20"


def test_get_matches_tool_asks_for_a_matchday_without_dates(cache: sqlite3.Connection) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {"/v4/competitions/FL1/matches": {"matches": []}}, requests)

    assert get_matches(context, "FL1", matchday=5) == []
    assert dict(requests[0].url.params) == {"matchday": "5"}


def test_get_matches_tool_gives_the_whole_season_of_a_team(cache: sqlite3.Connection) -> None:
    requests: list[httpx.Request] = []
    paris_fc = make_match("Paris FC", "Strasbourg", {"home": 2, "away": 1}, "FINISHED")
    lyon_psg = make_match("Olympique Lyon", "PSG", {"home": None, "away": None}, "TIMED")
    lyon_psg["homeTeam"]["id"], lyon_psg["awayTeam"]["id"] = 523, 524
    responses = {
        "/v4/competitions/FL1/matches": {"matches": [paris_fc, lyon_psg]},
        "/v4/competitions/FL1/teams": {"teams": TEAMS},
    }
    context = tool_context(cache, responses, requests)

    assert get_matches(context, "FL1", team_name="PSG") == [summarize_match(lyon_psg)]
    assert dict(requests[0].url.params) == {}


def test_get_matches_tool_refuses_a_whole_season_of_a_competition(
    cache: sqlite3.Connection,
) -> None:
    match = make_match("Paris FC", "Strasbourg", {"home": None, "away": None}, "TIMED")
    context = tool_context(cache, {"/v4/competitions/FL1/matches": {"matches": [match] * 306}}, [])

    with pytest.raises(ValueError, match="give a team_name, a matchday, or a shorter period"):
        get_matches(context, "FL1")


def test_get_matches_tool_needs_both_ends_of_a_period(cache: sqlite3.Connection) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {}, requests)

    with pytest.raises(ValueError, match="Give both date_from and date_to"):
        get_matches(context, "FL1", date_from="2026-10-09")

    assert requests == []


def test_get_matches_tool_rejects_malformed_date_before_calling_api(
    cache: sqlite3.Connection,
) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {}, requests)

    with pytest.raises(ValueError):
        get_matches(context, "FL1", "19 septembre", "2026-09-20")

    assert requests == []


def test_get_matches_tool_keeps_only_the_matches_of_the_given_team(
    cache: sqlite3.Connection,
) -> None:
    requests: list[httpx.Request] = []
    paris_fc = make_match("Paris FC", "Strasbourg", {"home": 2, "away": 1}, "FINISHED")
    lyon_psg = make_match("Olympique Lyon", "PSG", {"home": None, "away": None}, "TIMED")
    lyon_psg["homeTeam"]["id"], lyon_psg["awayTeam"]["id"] = 523, 524
    responses = {
        "/v4/competitions/FL1/matches": {"matches": [paris_fc, lyon_psg]},
        "/v4/competitions/FL1/teams": {"teams": TEAMS},
    }
    context = tool_context(cache, responses, requests)

    matches = get_matches(context, "FL1", "2026-09-19", "2026-09-20", team_name="PSG")

    assert matches == [summarize_match(lyon_psg)]


@pytest.mark.parametrize(("count", "allowed"), [(40, True), (41, False)])
def test_get_matches_tool_returns_at_most_40_matches(
    cache: sqlite3.Connection, count: int, allowed: bool
) -> None:
    match = make_match("Paris FC", "Strasbourg", {"home": None, "away": None}, "TIMED")
    responses = {"/v4/competitions/FL1/matches": {"matches": [match] * count}}
    context = tool_context(cache, responses, [])

    if allowed:
        assert len(get_matches(context, "FL1", "2026-10-09", "2027-05-29")) == count
    else:
        with pytest.raises(ValueError, match="matches 41 matches, but a result holds at most 40"):
            get_matches(context, "FL1", "2026-10-09", "2027-05-29")


def test_get_matches_tool_counts_the_matches_after_the_team_filter(
    cache: sqlite3.Connection,
) -> None:
    paris_fc = make_match("Paris FC", "Strasbourg", {"home": None, "away": None}, "TIMED")
    lyon_psg = make_match("Olympique Lyon", "PSG", {"home": None, "away": None}, "TIMED")
    lyon_psg["homeTeam"]["id"], lyon_psg["awayTeam"]["id"] = 523, 524
    responses = {
        "/v4/competitions/FL1/matches": {"matches": [paris_fc] * 41 + [lyon_psg]},
        "/v4/competitions/FL1/teams": {"teams": TEAMS},
    }
    context = tool_context(cache, responses, [])

    matches = get_matches(context, "FL1", "2026-10-09", "2027-05-29", team_name="PSG")

    assert matches == [summarize_match(lyon_psg)]


def test_get_team_form_tool_refuses_more_than_40_matches(cache: sqlite3.Connection) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {}, requests)

    with pytest.raises(ValueError, match="last_n is at most 40"):
        get_team_form(context, "Paris FC", "FL1", last_n=41)

    assert requests == []


def test_get_team_form_tool_finds_team_and_filters_on_competition(
    cache: sqlite3.Connection,
) -> None:
    requests: list[httpx.Request] = []
    win = make_match("Paris FC", "Strasbourg", {"home": 2, "away": 1}, "FINISHED")
    win["score"]["winner"] = "HOME_TEAM"
    responses = {
        "/v4/competitions/FL1/teams": {"teams": TEAMS},
        "/v4/teams/1045/matches": {"matches": [win]},
    }
    context = tool_context(cache, responses, requests)

    form = get_team_form(context, "paris fc", "FL1", last_n=3)

    assert form["team"] == "Paris FC"
    assert form["form"] == "W"
    assert requests[1].url.params["competitions"] == "FL1"
    assert requests[1].url.params["limit"] == "3"


def test_call_tool_runs_the_tool_with_llm_arguments(cache: sqlite3.Connection) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {"/v4/competitions/FL1/standings": STANDINGS}, requests)

    result = call_tool(context, "get_standings", {"competition": "FL1"})

    assert result == summarize_standings(STANDINGS)


def test_call_tool_rejects_unknown_tool_and_lists_available_ones(
    cache: sqlite3.Connection,
) -> None:
    context = tool_context(cache, {}, [])

    with pytest.raises(ValueError, match="Unknown tool 'get_odds'. Available tools: get_standings"):
        call_tool(context, "get_odds", {})


def test_table_text_writes_column_names_once_and_leaves_missing_values_empty() -> None:
    rows = [
        {"home": "PSG", "away": "Lens", "score": "2-1"},
        {"home": "Lyon", "away": "Nice", "score": None},
    ]

    assert table_text(rows) == "home | away | score\nPSG | Lens | 2-1\nLyon | Nice | "


def test_table_text_of_no_rows_says_so() -> None:
    assert table_text([]) == "No results."


def test_format_tool_result_writes_a_list_of_matches_as_a_table() -> None:
    matches = [{"home": "PSG", "score": "2-1"}]

    assert format_tool_result(matches) == "home | score\nPSG | 2-1"


def test_format_tool_result_writes_one_line_per_field_and_lists_below_their_name() -> None:
    form = {"team": "PSG", "form": "W", "matches": [{"date": "2026-10-03", "result": "W"}]}

    assert format_tool_result(form) == (
        "team: PSG\nform: W\nmatches:\ndate | result\n2026-10-03 | W"
    )


def test_format_tool_result_keeps_a_nested_mapping_as_json() -> None:
    prediction = {"home_win": 0.5, "recent_form": {"PSG": {"goals scored": 2.0, "shots": None}}}

    assert format_tool_result(prediction) == (
        'home_win: 0.5\nrecent_form: {"PSG": {"goals scored": 2.0, "shots": null}}'
    )


@pytest.mark.parametrize("schema", TOOL_SCHEMAS, ids=lambda schema: schema["function"]["name"])
def test_tool_schema_matches_its_python_function(schema: dict[str, Any]) -> None:
    function_schema = schema["function"]
    parameters = inspect.signature(TOOL_FUNCTIONS[function_schema["name"]]).parameters
    llm_parameters = {name: p for name, p in parameters.items() if name != "context"}
    required = {name for name, p in llm_parameters.items() if p.default is inspect.Parameter.empty}

    assert set(function_schema["parameters"]["properties"]) == set(llm_parameters)
    assert set(function_schema["parameters"]["required"]) == required


def test_every_tool_function_has_a_schema() -> None:
    assert [schema["function"]["name"] for schema in TOOL_SCHEMAS] == list(TOOL_FUNCTIONS)


def test_predict_match_finds_both_teams_and_returns_the_whole_prediction(
    cache: sqlite3.Connection, fake_predictor: Any
) -> None:
    responses = {"/v4/competitions/FL1/teams": {"teams": TEAMS}}
    context = tool_context(cache, responses, [], fake_predictor)

    prediction = predict_match(context, "psg", "Marseille", "FL1", "2026-10-18")

    assert (prediction["home_team"], prediction["away_team"]) == ("PSG", "Marseille")
    assert prediction["home_win"] == 0.5
    assert prediction["elo_ratings"] == {"PSG": 1712, "Marseille": 1583}
    assert prediction["recent_form_matches"] == 5
    assert prediction["recent_form"]["Marseille"]["points_per_match"] == 1.4
    home, away, kickoff = fake_predictor.requests[0]
    assert (home["id"], away["id"], kickoff) == (524, 516, date(2026, 10, 18))


def test_predict_match_defaults_to_the_context_date(
    cache: sqlite3.Connection, fake_predictor: Any
) -> None:
    context = tool_context(
        cache, {"/v4/competitions/FL1/teams": {"teams": TEAMS}}, [], fake_predictor
    )

    predict_match(context, "PSG", "Marseille", "FL1")

    assert fake_predictor.requests[0][2] == TODAY


def test_predict_match_refuses_a_competition_the_model_was_not_trained_on(
    cache: sqlite3.Connection, fake_predictor: Any
) -> None:
    requests: list[httpx.Request] = []
    context = tool_context(cache, {}, requests, fake_predictor)

    with pytest.raises(ValueError, match="only cover the leagues the model was trained on: PL"):
        predict_match(context, "Bayern", "PSG", "CL", "2026-10-21")

    assert requests == []
    assert fake_predictor.requests == []


def test_predict_match_refuses_a_team_playing_itself(
    cache: sqlite3.Connection, fake_predictor: Any
) -> None:
    context = tool_context(
        cache, {"/v4/competitions/FL1/teams": {"teams": TEAMS}}, [], fake_predictor
    )

    with pytest.raises(ValueError, match="same team"):
        predict_match(context, "PSG", "Paris Saint-Germain FC", "FL1")
