"""
demo_visualize.py: watch a saved policy play NES Tetris with a side panel that shows
the decision process. Separate from demo_policy.py; nothing here changes training.

Two modes:

  options    The policy plays one continuous game. Before each piece drops, the panel
             shows the top candidate placements it scored (mini boards + scores). The
             placement it plays is outlined green; the other strategy's top pick is
             outlined orange.

  evolution  The game is played the way training plays it: for every piece the
             controller makes mutated children, each places the piece on its own board
             copy, and Pareto selection keeps the best. The panel shows every child
             (fitness, front, kept or dropped); the main screen plays the leader's move.
             After each 10-piece block the leader's weights are written back, as in
             training.

Examples (put next to tetris_classical_evo.py, nes_tetris.py and the .npz file):

    python demo_visualize.py options
    python demo_visualize.py options --policy 1 --top 8 --video options.mp4
    python demo_visualize.py evolution --pieces 30 --no-window --video evolution.mp4

Needs Pillow (drawing the panel); --video also needs imageio + imageio-ffmpeg:
    pip install pillow imageio imageio-ffmpeg
"""

import argparse
import copy
import sys
import time

import numpy as np

import tetris_classical_evo_experimental as evo
from nes_tetris import NESTetris, ORIENTATIONS

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("This demo needs Pillow:  pip install pillow")

NES_FPS = 60.0
FRAME_EVERY = 2                  # show every 2nd emulator frame -> 30 fps output
OUT_FPS = NES_FPS / FRAME_EVERY

# layout (all multiples of 16 so the mp4 encoder keeps the exact size)
SCREEN_W, SCREEN_H = 512, 480    # NES screen at 2x
PANEL_W = 560
WIDTH, HEIGHT = SCREEN_W + PANEL_W, SCREEN_H

BG = (18, 18, 26)
BOARD_BG = (0, 0, 0)
CELL = (105, 105, 118)
PIECE = (80, 170, 255)
TEXT = (230, 230, 235)
DIM_TEXT = (140, 140, 150)
GREEN = (60, 220, 90)
ORANGE = (255, 160, 40)
GOLD = (255, 215, 0)
RED = (235, 70, 70)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:            # Pillow < 10.1
        return ImageFont.load_default()


F_TITLE, F_TEXT, F_SMALL = font(16), font(12), font(11)


# ----------------------------------------------------------------------------
# Loading policies
# ----------------------------------------------------------------------------
def load_policy(path, index):
    try:
        saved = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        sys.exit(f"No policy file at {path}. Run tetris_classical_evo.py first.")
    if int(saved["version"]) != 2 or "strategies" not in saved.files:
        sys.exit(f"{path} has no evolved strategies; run the current tetris_classical_evo.py first.")
    n = len(saved["goals"])
    if not 0 <= index < n:
        sys.exit(f"--policy must be between 0 and {n - 1}")
    return (saved["goals"][index].copy(), saved["controllers"][index].copy(),
            saved["strategies"][index].copy(), saved["objectives"][index], n)


def choose_goal(goal_weights, state):
    """Same rule as Individual_Strategizer.pick_strategy."""
    return "flatness" if np.dot(goal_weights, evo.policy_inputs(state)) >= 0 else "lowness"


def switch(controller_weights, goal, state):
    """Same rule as Individual_Game.pick_move: returns (strategy, switch signal)."""
    features = evo.policy_inputs(state)
    features.extend(float(state["current"] == piece) for piece in evo.PIECES)
    signal = float(np.dot(controller_weights[evo.GOALS.index(goal)], features))
    return (0 if signal >= 0 else 1), signal


def landing_cells(game, rotation, column, board=None):
    res = game._resolve(rotation, column, game.board() if board is None else board)
    if res is None:
        return []
    oid, x, y = res
    return [(y + dy, x + dx) for dy, dx in ORIENTATIONS[oid][1]]


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def draw_board(draw, x0, y0, cell, board, piece_cells=(), border=None, dim=False):
    w, h = 10 * cell, 20 * cell
    draw.rectangle([x0 - 1, y0 - 1, x0 + w, y0 + h], fill=BOARD_BG, outline=(60, 60, 70))
    filled = tuple(int(c * 0.5) for c in CELL) if dim else CELL
    piece = tuple(int(c * 0.5) for c in PIECE) if dim else PIECE
    for r in range(20):
        for c in range(10):
            if board[r, c]:
                draw.rectangle([x0 + c * cell, y0 + r * cell,
                                x0 + (c + 1) * cell - 2, y0 + (r + 1) * cell - 2], fill=filled)
    for r, c in piece_cells:
        if 0 <= r < 20 and 0 <= c < 10:
            draw.rectangle([x0 + c * cell, y0 + r * cell,
                            x0 + (c + 1) * cell - 2, y0 + (r + 1) * cell - 2], fill=piece)
    if border:
        draw.rectangle([x0 - 4, y0 - 4, x0 + w + 3, y0 + h + 3], outline=border, width=3)


def blank_panel(title, lines=()):
    img = Image.new("RGB", (PANEL_W, HEIGHT), BG)
    d = ImageDraw.Draw(img)
    d.text((14, 10), title, fill=TEXT, font=F_TITLE)
    for i, line in enumerate(lines):
        d.text((14, 34 + 16 * i), line, fill=DIM_TEXT, font=F_TEXT)
    return img, d


def options_panel(info, candidates, chosen, other_pick, top):
    title = (f"Piece {info['piece']}  ({info['current']})   goal: {info['goal']}   "
             f"strategy {info['strategy']}")
    rank_of = {(c["rot"], c["col"]): i + 1 for i, c in enumerate(candidates)}
    other_txt = (f"strategy {1 - info['strategy']} would play rank {rank_of.get(other_pick, '-')}"
                 if other_pick else f"strategy {1 - info['strategy']}: no option")
    img, d = blank_panel(title, [
        f"switch signal {info['signal']:+.2f}  ->  strategy {info['strategy']}"
        f"   |   {len(candidates)} legal placements scored",
        f"green = played (rank {rank_of.get(chosen, '-')})   orange = {other_txt}",
    ])
    cols, cell, tile_w, tile_h, top_y = 4, 8, PANEL_W // 4, 210, 74
    for i, cand in enumerate(candidates[:top]):
        r, c = divmod(i, cols)
        x0 = c * tile_w + (tile_w - 80) // 2
        y0 = top_y + r * tile_h
        key = (cand["rot"], cand["col"])
        border = GREEN if key == chosen else ORANGE if key == other_pick else None
        draw_board(d, x0, y0, cell, info["board"], cand["cells"], border)
        label = f"#{i + 1}  score {cand['score']:+.2f}"
        d.text((x0 - 10, y0 + 166), label, fill=TEXT, font=F_SMALL)
        if cand["lines"]:
            d.text((x0 - 10, y0 + 180), f"clears {cand['lines']} line(s)", fill=GREEN, font=F_SMALL)
    return img


def evolution_panel(info, children, kept_ids, leader, note=None):
    title = (f"Block {info['block']}  piece {info['piece_in_block']}/{evo.BLOCK_PIECES}   "
             f"goal: {info['goal']}   ({info['stage']})")
    lines = [f"{len(children)} children, each places this piece on its own board.  "
             f"gold = leader, dim = dropped",
             "variance / mean height (lower is better)   s = strategy, f = Pareto front"]
    img, d = blank_panel(title, lines)
    if note:
        d.text((14, 66), note, fill=ORANGE, font=F_TEXT)
    cols, cell, tile_w, tile_h = 5, 8, PANEL_W // 5, 192
    top_y = 92
    for i, child in enumerate(children):
        r, c = divmod(i, cols)
        x0 = c * tile_w + (tile_w - 80) // 2
        y0 = top_y + r * tile_h
        kept = id(child) in kept_ids
        border = GOLD if child is leader else None
        draw_board(d, x0, y0, cell, child.view_board, child.view_cells, border, dim=not kept)
        failed = not all(np.isfinite(child.fitness))
        if failed:
            text, color = "failed", RED
        else:
            text, color = f"{child.fitness[0]:.1f} / {child.fitness[1]:.1f}", TEXT if kept else DIM_TEXT
        if getattr(child, "view_lines", 0) and not failed:
            text += f"  +{child.view_lines}L"
        d.text((x0 - 8, y0 + 164), text, fill=color, font=F_SMALL)
        status = "LEADER" if child is leader else ("kept" if kept else "dropped")
        front = getattr(child, "pareto_rank", None)
        front_txt = f" f{front + 1}" if front is not None and not failed else ""
        d.text((x0 - 8, y0 + 177), f"s{child.strategy}{front_txt} {status}",
               fill=GOLD if child is leader else (TEXT if kept else DIM_TEXT), font=F_SMALL)
    return img


def replay_panel(info, board, cells, lines, k, first, last, split_text):
    """Shown while the main screen replays an earlier drop of the leader's branch:
    the big board is exactly what the main screen is about to drop."""
    title = (f"Block {info['block']}  piece {info['piece_in_block']}/{evo.BLOCK_PIECES}   "
             f"goal: {info['goal']}   ({info['stage']})")
    img, d = blank_panel(title, [
        "The leader descends from a branch the main screen didn't follow.",
        f"REWIND: the branch split off after {split_text}.",
    ])
    d.text((14, 70), f"Replaying the leader's ancestor: piece {k} of this block "
                     f"(replay {k - first + 1} of {last - first + 1})", fill=ORANGE, font=F_TEXT)
    cell = 16
    x0, y0 = (PANEL_W - 10 * cell) // 2, 100
    draw_board(d, x0, y0, cell, board, cells, border=ORANGE)
    d.text((x0, y0 + 20 * cell + 8), "blue = the piece being dropped now", fill=DIM_TEXT, font=F_SMALL)
    if lines:
        d.text((x0, y0 + 20 * cell + 22), f"clears {lines} line(s)", fill=GREEN, font=F_SMALL)
    return img


# ----------------------------------------------------------------------------
# Output: window and/or mp4, fed with composed frames
# ----------------------------------------------------------------------------
class Output:
    def __init__(self, window, video, speed):
        self.viewer = self.writer = None
        self.speed = speed
        self.panel = blank_panel("starting...")[0]
        if window:
            from nes_py._image_viewer import ImageViewer
            self.viewer = ImageViewer(caption="Tetris decision demo", height=HEIGHT, width=WIDTH)
        if video:
            try:
                import imageio.v2 as imageio
            except ImportError:
                sys.exit("Saving a video needs imageio:  pip install imageio imageio-ffmpeg")
            self.writer = imageio.get_writer(video, fps=OUT_FPS, macro_block_size=16)
            self.video = video
        self.next_time = time.perf_counter()

    def compose(self, screen):
        canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
        canvas.paste(Image.fromarray(np.ascontiguousarray(screen)).resize(
            (SCREEN_W, SCREEN_H), Image.NEAREST), (0, 0))
        canvas.paste(self.panel, (SCREEN_W, 0))
        return np.asarray(canvas)

    def show(self, screen, repeat=1):
        frame = self.compose(screen)
        for _ in range(repeat):
            if self.writer is not None:
                self.writer.append_data(frame)
            if self.viewer is not None:
                self.viewer.show(frame)
                if self.viewer.is_escape_pressed:
                    raise KeyboardInterrupt
                self.next_time += 1 / (OUT_FPS * self.speed)
                delay = self.next_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    self.next_time = time.perf_counter()

    def hold(self, screen, seconds):
        self.show(screen, repeat=max(1, int(round(seconds * OUT_FPS))))

    def close(self):
        if self.writer is not None:
            self.writer.close()
            print(f"Saved video to {self.video}")
        if self.viewer is not None:
            self.viewer.close()


def attach(game, out):
    """Send every FRAME_EVERY-th emulator frame of this game to the output. Copies of
    the game (choose_moves' scratch game, children) are never hooked."""
    original = game.frame
    count = [0]

    def frame(*buttons):
        original(*buttons)
        count[0] += 1
        if count[0] % FRAME_EVERY == 0:
            out.show(game.env.screen)

    game.frame = frame


# ----------------------------------------------------------------------------
# Mode A: options the policy considers
# ----------------------------------------------------------------------------
def score_candidates(game, weights):
    """Every legal placement with the score choose_moves() gives it, best first."""
    board = game.board()
    before = evo.analyze_board(board)
    out = []
    for rot, col in game.legal_placements():
        sim = game.simulate_placement(rot, col)
        if sim is None:
            continue
        after_board, lines, topped = sim
        if topped:
            continue
        f = evo.placement_features(game, board, before, rot, col, after_board, lines)
        if f is None:
            continue
        out.append({"rot": rot, "col": col, "score": float(np.dot(weights, f)), "lines": lines,
                    "cells": landing_cells(game, rot, col, board)})
    out.sort(key=lambda c: -c["score"])
    return out


def run_options(policy, args, out):
    goal_weights, controller_weights, strategies = policy
    game = NESTetris(seed=args.seed)
    attach(game, out)
    goal = None
    while not game.game_over and game.pieces_placed < args.pieces:
        state = game.get_state()
        if game.pieces_placed % evo.BLOCK_PIECES == 0:
            goal = choose_goal(goal_weights, state)
        strategy, signal = switch(controller_weights, goal, state)

        candidates = score_candidates(game, strategies[strategy])
        others = score_candidates(game, strategies[1 - strategy])
        move = evo.choose_moves(game, strategies[strategy], choices=args.choices)
        if move is None:
            print("No placement could be verified; stopping.")
            break
        info = {"piece": game.pieces_placed + 1, "current": state["current"], "goal": goal,
                "strategy": strategy, "signal": signal, "board": state["board"]}
        out.panel = options_panel(info, candidates, tuple(move),
                                  (others[0]["rot"], others[0]["col"]) if others else None, args.top)
        out.hold(game.env.screen, args.hold)
        result = game.place(*move)
        print(f"piece {game.pieces_placed:4d} | {state['current']} | goal {goal:8s} | strategy {strategy} "
              f"| played rank {[(c['rot'], c['col']) for c in candidates].index(tuple(move)) + 1}"
              f"/{len(candidates)} | lines {game.lines}" +
              (f" | cleared {result['lines_cleared']}!" if result["lines_cleared"] else ""), flush=True)
    return game


# ----------------------------------------------------------------------------
# Mode B: training-style child selection (same code paths as evolutionary_controller)
# ----------------------------------------------------------------------------
NUM_PARENTS, NUM_CHILDREN, TOURNAMENT_SIZE, NUM_WINNERS = 10, 10, 4, 2   # as in the controller


def evaluate(individuals):
    """Record each individual's view before it plays, then let it place its piece.
    `history` lists the moves of this individual's branch since the block started;
    children inherit it from their parent (deepcopy), so it traces the whole branch."""
    for ind in individuals:
        ind.view_board = ind.game.board()
        ind.view_cells = landing_cells(ind.game, *ind.move) if ind.move else []
        ind.history = list(getattr(ind, "history", [])) + ([tuple(ind.move)] if ind.move else [])
        lines_before = ind.game.lines
        ind.eval_fitness()
        ind.view_lines = ind.game.lines - lines_before


def common_prefix(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def run_evolution(policy, args, out):
    goal_weights, controller_weights, strategies = policy
    game = NESTetris(seed=args.seed)          # the board the strategizer hands over
    # The main screen plays on an exact copy (same board, same upcoming pieces), so it
    # stays in step with the children even when no seed is used.
    display = game.clone()
    attach(display, out)
    rng = evo.rng
    block = 0

    while not game.game_over and game.pieces_placed < args.pieces:
        block += 1
        if not (np.array_equal(display.board(), game.board()) and
                display.current_piece == game.current_piece and display.next_piece == game.next_piece):
            print("  (main screen was out of step with the game; resynchronizing)", flush=True)
            display.restore(game.snapshot())
        goal = choose_goal(goal_weights, game.get_state())
        axis = evo.GOALS.index(goal)

        # initial parents (controller initialization: perturbed copies of the policy)
        shown = []                            # moves the main screen has played this block
        shown_states = [display.snapshot()]   # main-screen state after 0, 1, 2... of them
        population = []
        for i in range(NUM_PARENTS):
            w, s = controller_weights.copy(), strategies.copy()
            if i:
                w[axis] += rng.normal(0, 0.20, size=w.shape[1])
                s += rng.normal(0, 0.20, size=s.shape)
            population.append(evo.Individual_Game(game, goal, w, s))
        children = population

        for step in range(evo.BLOCK_PIECES):
            if step:   # children of the current parents (controller generation)
                children = []
                while len(children) < NUM_CHILDREN:
                    p1, p2 = rng.choice(population, size=2)
                    c1, c2 = copy.deepcopy(p1), copy.deepcopy(p2)
                    for child in (c1, c2):
                        child.genome[axis] += rng.normal(0, 0.20, size=child.genome.shape[1])
                        child.strategies += rng.normal(0, 0.20, size=child.strategies.shape)
                        child.pick_move()
                    children.extend((c1, c2)[:NUM_CHILDREN - len(children)])
            evaluate(children)
            ordered = evo.pareto_order(children, goal)
            if not ordered:
                print("Every child failed; stopping.")
                return game
            population = (ordered if step == 0 else
                          evo.pareto_tournament(ordered, NUM_PARENTS, TOURNAMENT_SIZE, NUM_WINNERS))
            leader = population[0]

            # show the children, then play the leader's branch on the main screen
            info = {"block": block, "piece_in_block": step + 1, "goal": goal,
                    "stage": "initial parents" if step == 0 else f"generation {step}"}
            kept = {id(p) for p in population}
            path = leader.history
            split = common_prefix(shown, path)

            def panel(note=None):
                out.panel = evolution_panel(info, children, kept, leader, note)

            def drop(move):
                display.place(*move)
                shown.append(move)
                shown_states.append(display.snapshot())

            if split < len(shown):
                # The leader descends from a branch the screen didn't follow: go back to
                # the last board both share and replay that branch's drops, showing each
                # replayed drop on the right as it happens.
                where = "the start of this block" if split == 0 else f"piece {split} of this block"
                del shown[split:], shown_states[split + 1:]
                display.restore(shown_states[split])
                print(f"  rewind to {where}, replaying {len(path) - 1 - split} drop(s) of the leader's branch",
                      flush=True)
                first, last = split + 1, len(path) - 1
                for k, move in enumerate(path[split:-1], start=first):
                    lines = display.simulate_placement(*move)[1]
                    out.panel = replay_panel(info, display.board(), landing_cells(display, *move),
                                             lines, k, first, last, where)
                    out.hold(display.env.screen, args.hold * 0.6)
                    drop(move)
                panel("Replay done. Now the leader's new piece (gold):")
            else:
                panel()
            out.hold(display.env.screen, args.hold)
            drop(path[-1])
            if not np.array_equal(display.board(), leader.game.board()):
                print("  (note: replayed move differs from the child's board)")
            fit = leader.fitness
            print(f"block {block:2d} piece {step + 1:2d} | goal {goal:8s} | leader strategy {leader.strategy} "
                  f"| variance {fit[0]:.2f} mean height {fit[1]:.2f} | kept {len(set(map(id, population)))}"
                  f"/{len(children)} | lines {leader.game.lines}", flush=True)

        # end of block: Lamarckian write-back, as in the controller
        controller_weights, strategies = leader.genome.copy(), leader.strategies.copy()
        game = leader.game
    return game


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("options", "evolution"))
    p.add_argument("--policies", default=str(evo.POLICY_PATH), help="policy file (.npz)")
    p.add_argument("--policy", type=int, default=0, help="which saved policy to use")
    p.add_argument("--seed", type=int, help=f"piece sequence (default {None})")
    p.add_argument("--pieces", type=int, default=200,
                   help="stop after this many pieces (evolution mode finishes the current 10-piece block)")
    p.add_argument("--choices", type=int, default=1, help="options mode: 1 = top placement, 3 = as in training")
    p.add_argument("--top", type=int, default=8, help="options mode: candidates shown (max 8)")
    p.add_argument("--hold", type=float, default=None,
                   help="seconds to pause on each panel before the piece drops "
                        "(default 0.75 options, 1.25 evolution)")
    p.add_argument("--speed", type=float, default=1.0, help="window playback speed")
    p.add_argument("--no-window", action="store_true", help="don't open a window")
    p.add_argument("--video", help="save an mp4, e.g. demo.mp4")
    args = p.parse_args()
    args.top = max(1, min(args.top, 8))
    if args.hold is None:
        args.hold = 0.75 if args.mode == "options" else 1.25
    if args.no_window and not args.video:
        sys.exit("With --no-window, add --video out.mp4 (otherwise there is nothing to watch).")

    print(f"Loading policy {args.policy} from {args.policies}...", flush=True)
    goals, controllers, strategies, objectives, n = load_policy(args.policies, args.policy)
    print(f"Policy {args.policy} of {n}: saved variance={objectives[0]:.2f}, mean height={objectives[1]:.2f}")
    print("Starting the NES emulator...", flush=True)
    try:
        out = Output(window=not args.no_window, video=args.video, speed=args.speed)
    except Exception as e:
        sys.exit(f"Couldn't open a window ({e}). Use --no-window --video out.mp4 instead.")
    print(f"Running {args.mode} mode for up to {args.pieces} pieces"
          + (" (press Esc in the window to stop)" if not args.no_window else "") + "...\n", flush=True)

    policy = (goals, controllers, strategies)
    try:
        game = (run_options if args.mode == "options" else run_evolution)(policy, args, out)
        print(f"\nFinished: {game.pieces_placed} pieces, {game.lines} lines, score {game.score}, "
              f"game over: {game.game_over}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        out.close()


if __name__ == "__main__":
    main()
