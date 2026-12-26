"""Deterministic unit tests for ORACLE pure-Python heuristics and search guards."""

import math
import time

import main


def _planet(pid, owner, x, y, radius, ships, prod):
    return [pid, owner, x, y, radius, ships, prod]


def _fleet(fid, owner, x, y, angle, from_pid, ships):
    return [fid, owner, x, y, angle, from_pid, ships]


def test_evaluate_state_terminal_and_advantage():
    p_win = [_planet(1, 0, 15.0, 15.0, 2.0, 40, 3)]
    assert main.evaluate_state(p_win, [], player_id=0, step=50) == 1e9

    p_loss = [_planet(2, 1, 85.0, 85.0, 2.0, 40, 3)]
    assert main.evaluate_state(p_loss, [], player_id=0, step=50) == -1e9

    even_planets = [
        _planet(1, 0, 15.0, 15.0, 2.0, 40, 3),
        _planet(2, 1, 85.0, 85.0, 2.0, 40, 3),
    ]
    leading_planets = [
        _planet(1, 0, 15.0, 15.0, 2.0, 60, 6),
        _planet(3, 0, 20.0, 20.0, 2.0, 30, 3),
        _planet(2, 1, 85.0, 85.0, 2.0, 40, 3),
    ]
    even_score = main.evaluate_state(even_planets, [], player_id=0, step=50)
    lead_score = main.evaluate_state(leading_planets, [], player_id=0, step=50)
    assert lead_score > even_score

    # In-transit friendly fleet boosts state score over neutral/empty fleets
    in_transit = [_fleet(10, 0, 25.0, 25.0, 0.0, 1, 25)]
    assert main.evaluate_state(even_planets, in_transit, player_id=0, step=50) > even_score


def test_incoming_threats_and_eta_defense():
    main.reset_state()
    target = _planet(1, 0, 20.0, 20.0, 2.0, 25, 3)
    donor = _planet(2, 0, 20.0, 30.0, 2.0, 80, 2)
    enemy = _planet(3, 1, 80.0, 80.0, 2.0, 40, 3)

    # Converging enemy fleet at distance 10 toward (20, 20)
    converging_close = _fleet(101, 1, 20.0, 10.0, math.pi / 2, 3, 30)
    # Friendly fleet and diverging enemy fleet must be ignored
    friendly = _fleet(102, 0, 20.0, 12.0, math.pi / 2, 2, 50)
    diverging = _fleet(103, 1, 20.0, 10.0, -math.pi / 2, 3, 50)
    # Converging but out-of-horizon fleet
    too_far = _fleet(104, 1, 90.0, 90.0, math.atan2(-70.0, -70.0), 3, 40)

    threats = main.incoming_threats(
        [converging_close, friendly, diverging, too_far],
        target,
        player_id=0,
        horizon=6,
    )
    assert len(threats) == 1
    assert threats[0][1] == 30

    total_threat, min_eta = main.predicted_threat(
        [target, donor, enemy],
        [converging_close, friendly, diverging, too_far],
        target,
        player_id=0,
        horizon=6,
    )
    assert total_threat == 30
    assert 0.0 < min_eta <= 6.0

    # Local ships (25) + production before hit (>= 3 * floor(min_eta)) covers 30 -> no reinforcement needed
    obs_covered = {
        "player": 0,
        "step": 100,
        "angular_velocity": 0.0,
        "initial_planets": [target, donor, enemy],
        "planets": [target, donor, enemy],
        "fleets": [converging_close],
    }
    moves_covered = main.heuristic_agent(
        obs_covered,
        config={"defense_horizon": 6, "defense_margin": 5, "defense_wait_slack": 5},
        mode="defend",
        simulate=True,
    )
    assert moves_covered == []

    # Increase threat to 60 so local ships + production leave a clear deficit -> donor must reinforce
    heavy_threat = _fleet(105, 1, 20.0, 10.0, math.pi / 2, 3, 60)
    obs_deficit = {
        "player": 0,
        "step": 100,
        "angular_velocity": 0.0,
        "initial_planets": [target, donor, enemy],
        "planets": [target, donor, enemy],
        "fleets": [heavy_threat],
    }
    moves_deficit = main.heuristic_agent(
        obs_deficit,
        config={"defense_horizon": 6, "defense_margin": 5, "defense_wait_slack": 5},
        mode="defend",
        simulate=True,
    )
    assert len(moves_deficit) == 1
    assert moves_deficit[0][0] == donor[0]
    assert moves_deficit[0][2] > 0


def test_reset_state_clears_all_caches():
    main.reset_state()
    p_my = _planet(1, 0, 15.0, 20.0, 2.0, 50, 3)
    p_enemy = _planet(2, 1, 80.0, 20.0, 2.0, 30, 3)
    initial_by_id = {p_my[0]: p_my, p_enemy[0]: p_enemy}

    cached_intercept = main.make_intercept_cache(
        gs_step=10,
        angular_velocity=0.01,
        initial_by_id=initial_by_id,
    )
    result = cached_intercept(p_my[2], p_my[3], p_enemy, 20)
    assert result is not None
    assert len(main._position_cache) > 0
    assert len(main._sun_cache) > 0
    assert len(main._turn_intercept_cache) > 0

    obs = {
        "player": 0,
        "step": 50,
        "angular_velocity": 0.01,
        "initial_planets": [p_my, p_enemy],
        "planets": [p_my, p_enemy],
        "fleets": [_fleet(201, 1, 70.0, 20.0, math.pi, 2, 15)],
    }
    main.heuristic_agent(obs, simulate=False)
    assert len(main._prev_enemy_fleets) > 0
    assert len(main._enemy_avg_launch) > 0

    main.reset_state()
    assert main._position_cache == {}
    assert main._sun_cache == {}
    assert main._turn_intercept_cache == {}
    assert main._prev_enemy_fleets == {}
    assert main._enemy_avg_launch == {}


def test_bounded_search_time_budget_guard(monkeypatch):
    main.reset_state()
    planets = [
        _planet(1, 0, 15.0, 15.0, 2.0, 60, 4),
        _planet(2, 1, 85.0, 85.0, 2.0, 40, 3),
        _planet(3, -1, 20.0, 80.0, 2.0, 10, 3),
    ]
    initial_by_id = {p[0]: p for p in planets}

    # Simulated clock that jumps past any budget after the initial start_time read
    ticks = iter([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks, 200.0))

    beam_moves = main.beam_search(
        planets,
        [],
        player_id=0,
        opp_id=1,
        step=40,
        angular_velocity=0.0,
        initial_by_id=initial_by_id,
        width=6,
        depth=8,
        time_budget=0.001,
    )
    assert isinstance(beam_moves, list)

    ticks_mcts = iter([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks_mcts, 200.0))

    mcts_moves = main.mcts_search(
        planets,
        [],
        player_id=0,
        opp_id=1,
        step=40,
        angular_velocity=0.0,
        initial_by_id=initial_by_id,
        time_budget=0.001,
    )
    assert isinstance(mcts_moves, list)


def test_agent_ffa_sandbagging_and_2p_search_dispatch():
    main.reset_state()
    # 4P game where player 0 holds > 35% of ships -> passive sandbagging (no expansion/attacks)
    ffa_planets = [
        _planet(1, 0, 15.0, 15.0, 2.0, 100, 3),
        _planet(2, 1, 85.0, 15.0, 2.0, 30, 3),
        _planet(3, 2, 15.0, 85.0, 2.0, 30, 3),
        _planet(4, 3, 85.0, 85.0, 2.0, 30, 3),
        _planet(5, -1, 20.0, 20.0, 2.0, 5, 3),
    ]
    ffa_obs = {
        "player": 0,
        "step": 60,
        "angular_velocity": 0.0,
        "initial_planets": ffa_planets,
        "planets": ffa_planets,
        "fleets": [],
    }
    assert main.is_ffa(ffa_planets, []) is True
    assert main.should_sandbag_ffa(ffa_planets, [], player_id=0, threshold=0.35) is True
    assert main.agent(ffa_obs) == []

    # 2P game with tiny search budget finishes cleanly and returns valid sanitized moves
    two_p_planets = [
        _planet(1, 0, 15.0, 15.0, 2.0, 60, 4),
        _planet(2, 1, 85.0, 85.0, 2.0, 40, 3),
        _planet(3, -1, 20.0, 25.0, 2.0, 8, 3),
    ]
    two_p_obs = {
        "player": 0,
        "step": 40,
        "angular_velocity": 0.0,
        "initial_planets": two_p_planets,
        "planets": two_p_planets,
        "fleets": [],
    }
    moves = main.agent(two_p_obs, config={"use_mcts": True, "mcts_time_budget": 0.05})
    assert isinstance(moves, list)
    for move in moves:
        assert len(move) == 3
        assert move[0] == 1
        assert move[2] > 0
