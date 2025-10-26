# ai_player.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple, Optional, List, Set
from copy import deepcopy
from game_model import GameModel
from game_objects import Meeple
from constants import TILE_DEFINITIONS, ADJACENT_POS, OPPOSITE_EDGE, FIELD_POINT_ADJACENT_EDGE
import math
import time
import random

@dataclass(frozen=True)
class Move:
    pos: Tuple[int, int]      # (grid_x, grid_y)
    rotation: int             # 0, 90, 180, or 270


class _Snapshot:
    def __init__(self, gm: GameModel):
        self.board = deepcopy(gm.board)
        self.scores = deepcopy(gm.scores)
        self.current_player = gm.current_player
        self.game_state = gm.game_state

        self.tile_deck = list(gm.tile_deck)  
        self.current_deck_index = gm.current_deck_index
        self.current_tile = deepcopy(gm.current_tile)

        self.meeples_available = deepcopy(gm.meeples_available)
        self.placed_meeples = deepcopy(gm.placed_meeples)
        self.meeple_placement_options = deepcopy(gm.meeple_placement_options)
        self.last_placed_tile_pos = deepcopy(gm.last_placed_tile_pos)

        self.processed_city_segments = deepcopy(gm.processed_city_segments)

    def restore(self, gm: GameModel) -> None:
        gm.board = self.board
        gm.scores = self.scores
        gm.current_player = self.current_player
        gm.game_state = self.game_state

        gm.tile_deck = self.tile_deck
        gm.current_deck_index = self.current_deck_index
        gm.current_tile = self.current_tile

        gm.meeples_available = self.meeples_available
        gm.placed_meeples = self.placed_meeples
        gm.meeple_placement_options = self.meeple_placement_options
        gm.last_placed_tile_pos = self.last_placed_tile_pos

        gm.processed_city_segments = self.processed_city_segments


def _adjacent_empty_positions(model: GameModel) -> Set[Tuple[int, int]]:
    empties: Set[Tuple[int, int]] = set()
    for (x, y) in model.board.keys():
        for dx, dy in ADJACENT_POS.values():
            pos = (x + dx, y + dy)
            if pos not in model.board:
                empties.add(pos)
    return empties


def generate_legal_moves(model: GameModel) -> List[Move]:
    results: List[Move] = []
    if not (model.game_state == "PLACE_TILE" and model.current_tile):
        return results

    original_rotation = model.current_tile.rotation
    try:
        for rot in (0, 90, 180, 270):
            model.current_tile.rotation = rot
            for pos in _adjacent_empty_positions(model):
                if model.can_place_tile(pos[0], pos[1], model.current_tile):
                    results.append(Move(pos=pos, rotation=rot))
    finally:
        model.current_tile.rotation = original_rotation

    return results

def enumerate_meeple_options(model: GameModel) -> List[int]:
    opts = []
    for opt in getattr(model, "meeple_placement_options", []) or []:
        idx = opt.get("feature_index")
        if isinstance(idx, int):
            opts.append(idx)
    return opts


def simulate_immediate_delta(model: GameModel, move: Move, meeple_index: Optional[int]) -> int:
    if not (model.current_tile and model.game_state == "PLACE_TILE"):
        return -10**9

    snap = _Snapshot(model)
    me = model.current_player
    start_score = model.scores[me]

    # --- simulate tile placement ---
    model.current_tile.rotation = move.rotation
    placed = model.try_place_tile(move.pos[0], move.pos[1])
    if not placed:
        snap.restore(model)
        return -10**9  # illegal move

    # --- simulate meeple (or skip) ---
    if meeple_index is None:
        # Skip placing a meeple
        model.complete_turn()
    else:
        # Only attempt if we have a meeple to place
        if model.meeples_available[me] > 0:
            _ = model.try_place_meeple(meeple_index)
            # try_place_meeple calls complete_turn() internally
        else:
            # No meeples left; skip
            model.complete_turn() 

    delta = model.scores[me] - start_score
    snap.restore(model)
    return int(delta)


def best_meeple_for_move(model: GameModel, move: Move) -> Tuple[Optional[int], int]:
    """
    For a given legal tile placement `move`, choose the meeple action that
    maximizes immediate score delta for the current player.
    Tries all legal feature indices and the 'skip' option.
    Returns (best_feature_index_or_None, best_delta).
    """
    if not (model.current_tile and model.game_state == "PLACE_TILE"):
        return None, -10**9

    outer = _Snapshot(model)
    me = model.current_player
    start_score = model.scores[me]

    # Place the tile once, then branch on meeple options
    model.current_tile.rotation = move.rotation
    placed = model.try_place_tile(move.pos[0], move.pos[1])
    if not placed:
        outer.restore(model)
        return None, -10**9

    # Gather meeple options produced by placement
    options = enumerate_meeple_options(model)
    # Consider 'skip' as None
    candidates: List[Optional[int]] = [None] + options

    best_idx: Optional[int] = None
    best_delta = -math.inf

    for idx in candidates:
        mid = _Snapshot(model)
        if idx is None:
            # Skip placing
            model.complete_turn()
        else:
            if model.meeples_available[me] > 0:
                _ = model.try_place_meeple(idx)
            else:
                model.complete_turn()

        delta = model.scores[me] - start_score
        if delta > best_delta:
            best_delta = delta
            best_idx = idx

        # Restore to state right after tile placement to test next option
        mid.restore(model)

    # Restore original full game state
    outer.restore(model)
    return best_idx, int(best_delta if math.isfinite(best_delta) else -10**9)

@dataclass
class HeuristicConfig:
    # Single fixed difficulty (“Competitive”)
    w_city_close: float = 3.0
    w_city_shields: float = 1.2
    w_city_majority: float = 2.0
    w_road_extend: float = 1.0
    w_monastery_fill: float = 1.5
    w_farm_completed_cities: float = 2.2
    w_block: float = 2.5
    w_mobility: float = 0.8
    w_meeple_return: float = 2.8
    w_meeple_risk: float = -2.2
    w_reply_penalty: float = 1.0  # applied later (opponent preview)

    # Search limits (used by later steps)
    beam_width: int = 6
    preview_top_k: int = 6
    time_budget_ms: int = 200


def _count_adjacent_filled(board: Dict[Tuple[int, int], Any], pos: Tuple[int, int]) -> int:
    """Counts filled tiles around pos in 8-neighborhood (including orthogonal and diagonals)."""
    x, y = pos
    cnt = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            if (x + dx, y + dy) in board:
                cnt += 1
    return cnt


def _feature_edges_rotated(tile_rotation_quarters: int, feature: Dict[str, Any]) -> List[int]:
    """Return list of rotated edge indices for road/castle feature."""
    return [((e + tile_rotation_quarters) % 4) for e in feature.get("edges", [])]


def _feature_points_rotated(tile_rotation_quarters: int, feature: Dict[str, Any]) -> List[int]:
    """Return list of rotated field point indices for a field feature (0..7)."""
    pts = feature.get("points", [])
    if not pts:
        return []
    # Each 90° clockwise adds +2 mod 8
    return [((p + 2 * tile_rotation_quarters) % 8) for p in pts]


def _open_ends_for_edge_feature(
    model: GameModel,
    pos: Tuple[int, int],
    rotated_edges: List[int]
) -> int:
    """
    Heuristic: number of open ends for a road/castle feature segment on the placed tile.
    An 'open end' is a feature-carrying edge that does not yet connect to a neighbor tile.
    """
    opens = 0
    for edge_index in rotated_edges:
        neighbor_delta = ADJACENT_POS[edge_index]
        neighbor_pos = (pos[0] + neighbor_delta[0], pos[1] + neighbor_delta[1])
        if neighbor_pos not in model.board:
            opens += 1
    return opens


def extract_features(
    model: GameModel,
    move: "Move",
    meeple_index: Optional[int]
) -> Dict[str, float | int]:
    """
    Produce a feature vector describing (move, meeple decision).
    Uses a snapshot to simulate placement (and optional meeple) safely,
    then computes signals from the *resulting* state. Restores afterward.

    Returns a dict with (at least) the following keys:
      - city_close_gain
      - city_shields
      - city_majority_pressure
      - road_extend_gain
      - monastery_fill
      - farm_completed_cities_touching
      - block_value
      - mobility_gain
      - meeple_return
      - meeple_risk
    """
    # Initialize with zeros so missing signals won't break scoring
    features: Dict[str, float | int] = {
        "city_close_gain": 0.0,
        "city_shields": 0.0,
        "city_majority_pressure": 0.0,
        "road_extend_gain": 0.0,
        "monastery_fill": 0.0,
        "farm_completed_cities_touching": 0.0,
        "block_value": 0.0,
        "mobility_gain": 0.0,
        "meeple_return": 0.0,
        "meeple_risk": 0.0,
    }

    # --- Snapshot and simulate the tile placement once ---
    from .ai_player import _Snapshot  # if in same file, remove this import
    snap_before_all = _Snapshot(model)

    # Mobility baseline: count “frontier” empties around the board before placement
    def count_frontier_empties() -> int:
        seen: Set[Tuple[int, int]] = set()
        for (x, y) in model.board.keys():
            for dx, dy in ADJACENT_POS.values():
                p = (x + dx, y + dy)
                if p not in model.board:
                    seen.add(p)
        return len(seen)

    frontier_before = count_frontier_empties()

    me = model.current_player
    # Simulate tile placement
    model.current_tile.rotation = move.rotation
    placed = model.try_place_tile(move.pos[0], move.pos[1])
    if not placed:
        # Illegal move → leave features as zeroed
        snap_before_all.restore(model)
        return features

    placed_tile = model.board[move.pos]
    rotation_quarters = placed_tile.rotation // 90
    tile_def = TILE_DEFINITIONS[placed_tile.tile_id]
    tile_features = tile_def.get("features", [])

    # Mobility after
    frontier_after = count_frontier_empties()
    features["mobility_gain"] = frontier_after - frontier_before

    # --- Monastery proximity (if any monastery on this tile) ---
    for i, f in enumerate(tile_features):
        if f.get("type") == "monastery":
            # Filled neighbors (orthogonal + diagonal), max = 8
            filled = _count_adjacent_filled(model.board, move.pos)
            features["monastery_fill"] = max(features["monastery_fill"], float(filled))

    # --- Edge features (city/road) heuristics ---
    # We use model._traverse_feature (internal) to detect completion and majority.
    # Note: This is read-only within our snapshot.
    for i, f in enumerate(tile_features):
        ftype = f.get("type")
        if ftype not in ("castle", "road"):
            continue

        # Rotated edges for this feature on the placed tile
        rotated_edges = _feature_edges_rotated(rotation_quarters, f)

        visited: Set[Tuple[int, int, int]] = set()
        is_complete, _, meeples = model._traverse_feature(move.pos, i, ftype, visited)  # type: ignore[attr-defined]

        # city_close_gain / road_extend_gain:
        # If complete now, give a stronger positive. If not, approximate closeness by
        # how many of this segment’s edges already meet neighbors (fewer open ends).
        open_ends = _open_ends_for_edge_feature(model, move.pos, rotated_edges)
        connected = len(rotated_edges) - open_ends

        if ftype == "castle":
            if is_complete:
                features["city_close_gain"] += 1.0  # unit signal; weight will scale
            else:
                # reward being connected to existing city segments
                features["city_close_gain"] += 0.25 * connected

            # Shields on *this tile* only (we don’t know full city’s shields without internal tiles)
            if tile_def.get("flag", False):
                features["city_shields"] += 1.0

            # Majority pressure (only meaningful if we plan to place a meeple here)
            if meeple_index is not None and meeple_index == i:
                # count per-player meeples currently on this city
                counts = {1: 0, 2: 0}
                for m in meeples:
                    counts[m.player_id] += 1
                # If we place one, add to ours (note: try_place_meeple would also add)
                counts[me] += 1
                if counts[me] >= counts[1 if me == 2 else 2] and counts[me] > 0:
                    features["city_majority_pressure"] += 1.0

            # Meeple risk: number of open edges (more open = riskier to close)
            if meeple_index is not None and meeple_index == i:
                features["meeple_risk"] += float(open_ends)

        elif ftype == "road":
            if is_complete:
                features["road_extend_gain"] += 1.0
            else:
                # reward connections and extension
                features["road_extend_gain"] += 0.2 * connected

            # Meeple risk for roads (open ends usually <= 2 for roads)
            if meeple_index is not None and meeple_index == i:
                features["meeple_risk"] += float(open_ends)

    # --- Field / farm heuristic if meeple placed as farmer on this tile ---
    if meeple_index is not None and 0 <= meeple_index < len(tile_features):
        f = tile_features[meeple_index]
        if f.get("type") == "field":
            # Create a dummy farmer at this segment; reuse model._traverse_field
            dummy_farmer = Meeple(player_id=me, position=move.pos, feature_index=meeple_index, role="farmer")
            visited_farmer_cache: Set[Meeple] = set()
            farmers_list, num_completed_cities = model._traverse_field(dummy_farmer, visited_farmer_cache)  # type: ignore[attr-defined]
            # We didn't actually add the meeple (dummy), so majority is not altered.
            # Reward fields that already touch completed cities.
            features["farm_completed_cities_touching"] = float(num_completed_cities)

            # Field risk proxy: fields with zero completed cities are riskier/speculative
            if num_completed_cities == 0:
                features["meeple_risk"] += 1.0

    # --- Meeple return detection (cheap proxy) ---
    # If we place on a castle/road that completes now, that meeple will immediately return.
    if meeple_index is not None and 0 <= meeple_index < len(tile_features):
        f = tile_features[meeple_index]
        if f.get("type") in ("castle", "road"):
            visited2: Set[Tuple[int, int, int]] = set()
            is_complete2, _, _ = model._traverse_feature(move.pos, meeple_index, f.get("type"), visited2)  # type: ignore[attr-defined]
            if is_complete2:
                features["meeple_return"] = 1.0

    # --- Block value (very conservative proxy) ---
    # We’ll estimate “block” as: if our placement *doesn’t* complete an adjacent opponent-occupied city/road
    # but *does* attach to it, we give a small positive (making their path longer).
    block_score = 0.0
    for i, f in enumerate(tile_features):
        ftype = f.get("type")
        if ftype not in ("castle", "road"):
            continue
        rotated_edges = _feature_edges_rotated(rotation_quarters, f)
        for edge_index in rotated_edges:
            neighbor_delta = ADJACENT_POS[edge_index]
            neighbor_pos = (move.pos[0] + neighbor_delta[0], move.pos[1] + neighbor_delta[1])
            if neighbor_pos not in model.board:
                continue
            neighbor_tile = model.board[neighbor_pos]
            n_rot = neighbor_tile.rotation // 90
            entry_edge = OPPOSITE_EDGE[edge_index]
            # look for opponent meeple on a connected same-type feature
            for nf_idx, nf in enumerate(TILE_DEFINITIONS[neighbor_tile.tile_id]["features"]):
                if nf.get("type") != ftype:
                    continue
                n_edges = _feature_edges_rotated(n_rot, nf)
                if entry_edge in n_edges:
                    # count meeples on that neighbor segment
                    opp_here = any(
                        (m.position == neighbor_pos and m.feature_index == nf_idx and m.player_id != me)
                        for m in model.placed_meeples
                    )
                    if opp_here:
                        # if we didn’t complete it now, consider this a mild denial
                        visited3: Set[Tuple[int, int, int]] = set()
                        complete3, _, _ = model._traverse_feature(move.pos, i, ftype, visited3)  # type: ignore[attr-defined]
                        if not complete3:
                            block_score += 0.5
                    break
    features["block_value"] = block_score

    # Restore to original game state
    snap_before_all.restore(model)
    return features


def score_features(
    features: Dict[str, float | int],
    immediate_delta: int,
    config: HeuristicConfig
) -> float:
    """
    Turn the feature vector + immediate delta into a scalar base score.
    (Reply penalty is applied later during opponent preview.)
    """
    # Convert all values to float for safety
    f = {k: float(v) for k, v in features.items()}

    score = 0.0
    # Immediate points are the strongest grounding signal
    score += float(immediate_delta)

    # Weighted heuristic contributions
    score += config.w_city_close * f["city_close_gain"]
    score += config.w_city_shields * f["city_shields"]
    score += config.w_city_majority * f["city_majority_pressure"]
    score += config.w_road_extend * f["road_extend_gain"]
    score += config.w_monastery_fill * f["monastery_fill"]
    score += config.w_farm_completed_cities * f["farm_completed_cities_touching"]
    score += config.w_block * f["block_value"]
    score += config.w_mobility * f["mobility_gain"]
    score += config.w_meeple_return * f["meeple_return"]
    score += config.w_meeple_risk * f["meeple_risk"]

    return score

# =========================
# Step 4: Shallow opponent reply preview (no Monte-Carlo)
# - opponent_reply_preview
#   • Sandbox: apply our (move, meeple) → end turn
#   • Opponent becomes current_player with next tile drawn deterministically
#   • Enumerate opponent legal replies, pick top-K by heuristic (no further lookahead)
#   • Return a non-negative penalty (max over considered replies)
# =========================

# Reuse utilities from previous steps (import if split across files)
# - generate_legal_moves(model) -> List[Move]
# - best_meeple_for_move(model, move) -> (idx_or_None, delta)
# - extract_features(model, move, meeple_idx) -> dict
# - score_features(features, immediate_delta, config) -> float

def opponent_reply_preview(
    model: GameModel,
    our_move: Move,
    our_meeple_index: Optional[int],
    config
) -> float:
    """
    Apply our chosen (move, meeple) in a sandbox, then let the opponent
    select among their legal replies (current tile only), scored by the
    same heuristic (no further lookahead). Returns a non-negative penalty
    to subtract from our base score.

    Penalty semantics:
      - We take the *maximum* opponent base score among the top-K replies
        (K = config.preview_top_k). This approximates "worst-case" reply.
      - If opponent has no legal reply, penalty = 0.0.

    This function never mutates the real game state.
    """
    # Deferred imports to avoid circulars if you split files
    from .ai_player import generate_legal_moves, best_meeple_for_move
    from .ai_player import extract_features, score_features

    # Time guard (soft): stop preview if budget exceeded
    deadline = None
    if getattr(config, "time_budget_ms", None):
        deadline = time.perf_counter() + (config.time_budget_ms / 1000.0)

    # Snapshot current state
    outer = _Snapshot(model)

    # --- Simulate OUR move to hand turn to opponent ---
    if not (model.current_tile and model.game_state == "PLACE_TILE"):
        outer.restore(model)
        return 0.0

    # Place tile
    model.current_tile.rotation = our_move.rotation
    placed = model.try_place_tile(our_move.pos[0], our_move.pos[1])
    if not placed:
        # Illegal move implies no penalty (caller should have filtered)
        outer.restore(model)
        return 0.0

    # Place meeple (or skip) and end our turn
    if our_meeple_index is None:
        model.complete_turn()
    else:
        # If no meeples left, skip gracefully
        me = outer.current_player  # our id before turn flips
        if model.meeples_available.get(me, 0) > 0:
            _ = model.try_place_meeple(our_meeple_index)
            # try_place_meeple() completes the turn
        else:
            model.complete_turn()

    # At this point, it's OPPONENT's turn; current_tile is already prepared
    # and current_player flipped by complete_turn().

    # If opponent has no tile (deck empty) or not in PLACE_TILE, no penalty
    if not (model.current_tile and model.game_state == "PLACE_TILE"):
        outer.restore(model)
        return 0.0

    # --- Enumerate opponent legal replies for their current tile ---
    opp_moves = generate_legal_moves(model)
    if not opp_moves:
        outer.restore(model)
        return 0.0

    # Score each opponent reply with *their* best meeple choice,
    # using the same heuristic (no reply preview for them).
    scored: List[float] = []

    # We may need to limit work if there are too many legal opp moves
    # Prior fast filter: evaluate a cheap ordering by immediate delta only,
    # then take top preview_top_k among those, and score fully.
    # But to keep things straightforward, we’ll compute full base scores
    # and then take the max of top-K.
    for mv in opp_moves:
        if deadline and time.perf_counter() > deadline:
            break  # budget exceeded; use best-so-far

        # For each move: pick best meeple (immediate gain), then heuristic-base score
        # Snapshot to avoid contaminating the "our move applied" sandbox
        mid = _Snapshot(model)

        # Get best opponent meeple for this move
        best_idx, best_delta = best_meeple_for_move(model, mv)

        # Extract features from opponent pov (current_player is opponent now)
        feats = extract_features(model, mv, best_idx)
        base = score_features(feats, best_delta, config)

        scored.append(base)

        # Restore to post-our-move state to try next reply
        mid.restore(model)

        # Early exit if time budget is tight and we already saw a clearly high value
        # (Optional heuristic; leave simple for clarity)

    # Consider only top-K replies (preview_top_k)
    k = max(1, int(getattr(config, "preview_top_k", 6)))
    if scored:
        scored.sort(reverse=True)  # opponent wants max
        worst = scored[0 if len(scored) == 1 else 0]  # top value
        worst_of_top_k = scored[0:min(k, len(scored))][0]  # same as worst due to sort
        penalty = max(0.0, float(worst_of_top_k))
    else:
        penalty = 0.0

    # Restore original full state
    outer.restore(model)
    return penalty

# Reuse from previous steps in this same file:
# - Move, _Snapshot
# - HeuristicConfig
# - generate_legal_moves
# - best_meeple_for_move
# - extract_features
# - score_features
# - opponent_reply_preview


# =========================
# Step 5: Candidate ranking & turn planning
# - Candidate dataclass
# - ai_select_best_candidate(model, config)
# - MeepleDecision dataclass
# - plan_ai_turn(model, config)
# =========================

@dataclass
class Candidate:
    move: Move
    meeple_index: Optional[int]             # None means skip
    immediate_delta: int
    features: Dict[str, float | int]
    base_score: float                       # score before reply penalty
    reply_penalty: float                    # >= 0.0
    total_score: float                      # base_score - w_reply_penalty*reply_penalty
    explain: Dict[str, Any]                 # human-readable breakdown


@dataclass(frozen=True)
class MeepleDecision:
    place: bool
    feature_index: Optional[int]            # valid index if place=True, else None


def ai_select_best_candidate(model: GameModel, config: HeuristicConfig) -> Tuple[Optional[Candidate], List[Candidate]]:
    """
    Build and rank AI candidates for the *current tile*.
    Pipeline:
      1) Enumerate legal (pos, rotation) moves.
      2) For each move, find best meeple action (immediate gain).
      3) Extract heuristic features; compute base_score.
      4) Keep top beam_width by base_score.
      5) For beam: run opponent_reply_preview -> reply_penalty.
      6) total_score = base_score - w_reply_penalty * reply_penalty.
      7) Return best and the full ranked (by total_score desc).

    Returns (best_candidate | None if no legal move, ranked_candidates).
    """
    # Safety: must be AI’s tile placement phase with a tile present
    if not (model.game_state == "PLACE_TILE" and model.current_tile):
        return None, []

    # 1) Enumerate legal moves
    from .ai_player import generate_legal_moves, best_meeple_for_move, extract_features, score_features, opponent_reply_preview
    legal_moves = generate_legal_moves(model)
    if not legal_moves:
        return None, []

    # Optional soft time budget across the whole selection (mostly for reply preview)
    deadline = None
    if getattr(config, "time_budget_ms", None):
        deadline = time.perf_counter() + (config.time_budget_ms / 1000.0)

    rough: List[Candidate] = []

    # 2) For each move: best meeple & immediate delta, 3) feature extraction & base score
    for mv in legal_moves:
        # Pick best meeple decision for immediate gain
        best_idx, best_delta = best_meeple_for_move(model, mv)

        # Extract heuristic features for this (mv, best_idx)
        feats = extract_features(model, mv, best_idx)

        # Base score (before reply penalty)
        base = score_features(feats, best_delta, config)

        # Create a candidate with reply_penalty placeholder (0 for now)
        cand = Candidate(
            move=mv,
            meeple_index=best_idx,
            immediate_delta=int(best_delta),
            features=feats,
            base_score=float(base),
            reply_penalty=0.0,
            total_score=float(base),  # temp; will subtract penalty later
            explain={
                "phase": "pre-beam",
                "immediate_delta": int(best_delta),
                "features": feats,
                "base_score": float(base),
            },
        )
        rough.append(cand)

    if not rough:
        return None, []

    # 4) Beam selection by base_score (keep top-N to preview opponent)
    beam_width = max(1, int(getattr(config, "beam_width", 6)))
    rough.sort(key=lambda c: c.base_score, reverse=True)
    beam = rough[:beam_width]

    # 5) For beam: compute opponent reply penalty; 6) finalize total_score
    final: List[Candidate] = []
    for cand in beam:
        if deadline and time.perf_counter() > deadline:
            # Budget exceeded; keep penalty at 0 for remaining, but still produce output
            penalty = 0.0
        else:
            penalty = opponent_reply_preview(model, cand.move, cand.meeple_index, config)

        total = cand.base_score - (getattr(config, "w_reply_penalty", 1.0) * penalty)
        final.append(Candidate(
            move=cand.move,
            meeple_index=cand.meeple_index,
            immediate_delta=cand.immediate_delta,
            features=cand.features,
            base_score=cand.base_score,
            reply_penalty=float(penalty),
            total_score=float(total),
            explain={
                **cand.explain,
                "phase": "post-beam",
                "reply_penalty": float(penalty),
                "total_score": float(total),
            }
        ))

    # Add the non-beam rest back (without penalty) so ranked list is complete for debugging
    non_beam = rough[beam_width:]
    ranked_all: List[Candidate] = final + non_beam
    ranked_all.sort(key=lambda c: c.total_score, reverse=True)

    best = ranked_all[0] if ranked_all else None

    # Tiny ε-tiebreak randomness to avoid deterministic repeats when top scores tie exactly
    if best:
        top_score = best.total_score
        # find all tied with the top score
        tied = [c for c in ranked_all if abs(c.total_score - top_score) < 1e-9]
        if len(tied) > 1:
            best = random.choice(tied)

    return best, ranked_all


def plan_ai_turn(model: GameModel, config: HeuristicConfig) -> Tuple[Optional[Move], Optional[MeepleDecision], Dict[str, Any]]:
    """
    One-shot entry point for the controller:
      - Select best candidate for the current tile.
      - Return (Move | None, MeepleDecision | None, debug dict).
      - None,None indicates no legal placements (controller should handle discard/skip).
    """
    best, ranked = ai_select_best_candidate(model, config)

    if best is None:
        debug = {
            "decision": "no-legal-move",
            "candidates_considered": 0,
        }
        return None, None, debug

    # Build MeepleDecision
    if best.meeple_index is None:
        md = MeepleDecision(place=False, feature_index=None)
    else:
        md = MeepleDecision(place=True, feature_index=best.meeple_index)

    # Prepare a compact debug payload (top few)
    top_k = min(5, len(ranked))
    top_dbg = []
    for i in range(top_k):
        c = ranked[i]
        top_dbg.append({
            "rank": i + 1,
            "pos": c.move.pos,
            "rot": c.move.rotation,
            "meeple_index": c.meeple_index,
            "immediate_delta": c.immediate_delta,
            "base_score": round(c.base_score, 3),
            "reply_penalty": round(c.reply_penalty, 3),
            "total_score": round(c.total_score, 3),
            "key_features": {
                # cherry-pick most relevant for readability
                "city_close_gain": c.features.get("city_close_gain", 0),
                "city_shields": c.features.get("city_shields", 0),
                "city_majority_pressure": c.features.get("city_majority_pressure", 0),
                "road_extend_gain": c.features.get("road_extend_gain", 0),
                "monastery_fill": c.features.get("monastery_fill", 0),
                "farm_completed_cities_touching": c.features.get("farm_completed_cities_touching", 0),
                "block_value": c.features.get("block_value", 0),
                "mobility_gain": c.features.get("mobility_gain", 0),
                "meeple_return": c.features.get("meeple_return", 0),
                "meeple_risk": c.features.get("meeple_risk", 0),
            }
        })

    debug = {
        "decision": "play",
        "chosen": {
            "pos": best.move.pos,
            "rot": best.move.rotation,
            "meeple": asdict(md),
            "immediate_delta": best.immediate_delta,
            "base_score": round(best.base_score, 3),
            "reply_penalty": round(best.reply_penalty, 3),
            "total_score": round(best.total_score, 3),
        },
        "top_candidates": top_dbg,
    }

    return best.move, md, debug
