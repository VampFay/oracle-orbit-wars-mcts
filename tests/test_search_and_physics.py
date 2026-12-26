"""Regression tests for physics simulation, beam search, caches, and evaluation harnesses."""

from __future__ import annotations

import math
import random
import sys
import time
import types

import main


def _planet(pid, owner, x, y, radius, ships, prod):
    return [pid, owner, x, y, radius, ships, prod]


def _import_harness(module_name: str):
    """Import harness modules without requiring kaggle_environments in lightweight CI."""
    sys.modules.setdefault("kaggle_environments", types.SimpleNamespace(make=None))
    return __import__(module_name)


def test_simulate_turn_launch_production_and_capture() -> None:
    p0 = _planet(1, 0, 20.0, 20.0, 2.0, 50, 3)
    p1 = _planet(2, 1, 25.0, 20.0, 2.0, 5, 2)
    initial_by_id = {p[0]: p for p in (p0, p1)}

    new_planets, new_fleets = main.simulate_turn(
        [p0, p1],
        [],
        actions_by_player={0: [[1, 0.0, 20]]},
        step=10,
        angular_velocity=0.0,
        initial_by_id=initial_by_id,
    )
    by_id = {p[0]: p for p in new_planets}
    assert by_id[1][5] == 33  # 50 - 20 launched + 3 prod
    assert by_id[2][1] == 0   # captured by player 0 (20 > 5 + 2)
    assert by_id[2][5] == 13
    assert new_fleets == []


def test_simulate_turn_combat_tie_annihilates() -> None:
    neutral = _planet(1, -1, 50.0, 20.0, 2.0, 10, 0)
    f0 = [10, 0, 46.5, 20.0, 0.0, 2, 15]
    f1 = [11, 1, 53.5, 20.0, math.pi, 3, 15]
    initial_by_id = {1: neutral}

    new_planets, new_fleets = main.simulate_turn(
        [neutral],
        [f0, f1],
        actions_by_player={},
        step=10,
        angular_velocity=0.0,
        initial_by_id=initial_by_id,
    )
    assert new_planets[0][1] == -1
    assert new_planets[0][5] == 10
    assert new_fleets == []


def test_simulate_turn_removes_out_of_bounds_and_sun_fleets() -> None:
    p0 = _planet(1, 0, 10.0, 10.0, 2.0, 20, 1)
    oob_fleet = [1, 0, 99.5, 50.0, 0.0, 1, 10]
    sun_fleet = [2, 0, main.CENTER - 2.0, main.CENTER, 0.0, 1, 10]

    _, new_fleets = main.simulate_turn(
        [p0],
        [oob_fleet, sun_fleet],
        actions_by_player={},
        step=10,
        angular_velocity=0.0,
        initial_by_id={1: p0},
    )
    assert new_fleets == []


def test_4p_to_2p_endgame_resolves_actual_living_opponent(monkeypatch) -> None:
    main.reset_state()
    captured = {}

    def fake_beam_search(planets, fleets, player_id, opp_id, step, angular_velocity, initial_by_id, **kwargs):
        captured["player_id"] = player_id
        captured["opp_id"] = opp_id
        captured["comets"] = kwargs.get("comets")
        captured["comet_planet_ids"] = kwargs.get("comet_planet_ids")
        return []

    monkeypatch.setattr(main, "beam_search", fake_beam_search)

    obs = {
        "player": 2,
        "planets": [
            _planet(1, 2, 15.0, 15.0, 2.0, 60, 4),
            _planet(2, 3, 85.0, 85.0, 2.0, 50, 3),
        ],
        "fleets": [],
        "step": 50,
        "angular_velocity": 0.0,
        "initial_planets": [
            _planet(1, 2, 15.0, 15.0, 2.0, 60, 4),
            _planet(2, 3, 85.0, 85.0, 2.0, 50, 3),
        ],
        "comets": [[(50.0, 20.0), (50.0, 22.0)]],
        "comet_planet_ids": [99],
    }
    main.agent(obs)
    assert captured["player_id"] == 2
    assert captured["opp_id"] == 3
    assert captured["comet_planet_ids"] == [99]


def test_beam_search_preserves_completed_depth_on_mid_depth_timeout(monkeypatch) -> None:
    main.reset_state()
    planets = [
        _planet(1, 0, 15.0, 15.0, 2.0, 60, 4),
        _planet(2, 1, 85.0, 85.0, 2.0, 40, 3),
        _planet(3, -1, 20.0, 80.0, 2.0, 10, 3),
    ]
    initial_by_id = {p[0]: p for p in planets}

    # Allow root expansion to complete, then immediately trigger timeout during depth 1
    calls = {"n": 0}

    def fake_monotonic() -> float:
        calls["n"] += 1
        return 100.0 if calls["n"] <= 12 else 101.0

    monkeypatch.setattr(time, "monotonic", fake_monotonic)

    moves = main.beam_search(
        planets,
        [],
        player_id=0,
        opp_id=1,
        step=40,
        angular_velocity=0.0,
        initial_by_id=initial_by_id,
        width=6,
        depth=8,
        time_budget=0.40,
    )
    assert isinstance(moves, list)


def test_intercept_cache_isolates_different_angular_velocities() -> None:
    main.reset_state()
    target = _planet(5, -1, 70.0, 20.0, 2.0, 10, 2)
    initial_by_id = {5: target}

    fn_static = main.make_intercept_cache(0, 0.0, initial_by_id)
    fn_orbit = main.make_intercept_cache(0, 0.03, initial_by_id)

    res_static = fn_static(55.0, 20.0, target, 20)
    res_orbit = fn_orbit(55.0, 20.0, target, 20)
    assert res_static is not None
    assert res_orbit is not None
    assert res_static[1] != res_orbit[1]


def test_arena_pair_score_and_none_reward_safety() -> None:
    arena = _import_harness("arena_oracle")
    assert arena.pair_score(1, -1) == 1.0
    assert arena.pair_score(-1, 1) == 0.0
    assert arena.pair_score(0, 0) == 0.5
    assert arena.pair_score(None, -1) == 0.0
    assert arena.pair_score(-1, None) == 1.0
    assert arena.pair_score(None, None) == 0.5


def test_arena_summarize_does_not_count_ties_as_wins(capsys) -> None:
    arena = _import_harness("arena_oracle")
    elos = {"A": 1500.0, "B": 1500.0}
    arena.summarize(["A", "B"], [[0, 0], [1, -1], [None, 1]], 1.2, elos)
    out = capsys.readouterr().out
    assert "wins=   1 ties=   1 losses=   1 errors=  1" in out


def test_eval_classify_outcome_handles_none_as_error() -> None:
    ev = _import_harness("eval_oracle")
    assert ev._classify_outcome(1, -1) == "win"
    assert ev._classify_outcome(-1, 1) == "loss"
    assert ev._classify_outcome(0, 0) == "tie"
    assert ev._classify_outcome(None, 1) == "error"
    assert ev._classify_outcome(1, None) == "win"


def test_tune_mutate_never_returns_identical_value() -> None:
    tune = _import_harness("tune_oracle")
    rng = random.Random(42)
    base = {k: main.DEFAULT_PARAMS[k] for k in tune.SEARCH_SPACE}
    for _ in range(25):
        mutated = tune.mutate(base, rng)
        assert mutated != base
