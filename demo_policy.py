"""
demo_policy.py: watch one evolved policy from tetris_pareto_policies.npz play a single,
continuous game of NES Tetris.

Put this file next to tetris_classical_evo.py and nes_tetris.py, then run e.g.

    python demo_policy.py                      # live window, policy 0, training seed
    python demo_policy.py --list               # show the saved policies and exit
    python demo_policy.py --policy 2 --seed 123 --speed 2
    python demo_policy.py --video demo.mp4     # save a video instead of (or as well as) a window
    python demo_policy.py --no-window --text   # print the board in the terminal

Nothing is evolved here: the policy's saved weights make every decision, the same way
the evolutionary program uses them:
  * every BLOCK_PIECES pieces, the goal weights pick the block goal (flatness / lowness)
  * every piece, the switch weights for that goal pick strategy 0 or 1
  * the chosen strategy's weights score every legal placement; the best one is played
    with real button presses
"""

import argparse
import sys
import time

import numpy as np

import tetris_classical_evo_experimental as evo
from nes_tetris import NESTetris

NES_FPS = 60.0


def load_policies(path):
    try:
        saved = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        sys.exit(f"No policy file at {path}. Run tetris_classical_evo.py first.")
    if int(saved["version"]) != 2 or "strategies" not in saved.files:
        sys.exit(f"{path} has no evolved strategies (version {int(saved['version'])}). "
                 "Run the current tetris_classical_evo.py to create one.")
    return saved["goals"], saved["controllers"], saved["strategies"], saved["objectives"]


def describe(goals, controllers, strategies, objectives):
    for i, (strats, obj) in enumerate(zip(strategies, objectives)):
        print(f"Policy {i}: saved variance={obj[0]:.2f}, mean height={obj[1]:.2f}")
        for k, weights in enumerate(strats):
            pairs = ", ".join(f"{f} {w:+.2f}" for f, w in zip(evo.PLACEMENT_FEATURES, weights))
            print(f"  strategy {k}: {pairs}")


# ----------------------------------------------------------------------------
# Ways to watch: each "sink" receives NES screen frames (240x256x3 RGB arrays)
# ----------------------------------------------------------------------------
class WindowSink:
    def __init__(self, scale):
        from nes_py._image_viewer import ImageViewer
        self.viewer = ImageViewer(caption="Tetris policy demo",
                                  height=240 * scale, width=256 * scale)

    def __call__(self, frame):
        self.viewer.show(frame)
        if self.viewer.is_escape_pressed:
            raise KeyboardInterrupt

    def close(self):
        self.viewer.close()


class VideoSink:
    def __init__(self, path, fps):
        try:
            import imageio.v2 as imageio
        except ImportError:
            sys.exit("Saving a video needs imageio:  pip install imageio imageio-ffmpeg")
        self.writer = imageio.get_writer(path, fps=fps)
        self.path = path

    def __call__(self, frame):
        self.writer.append_data(np.array(frame))

    def close(self):
        self.writer.close()
        print(f"Saved video to {self.path}")


def attach_frames(game, sinks, every, realtime_fps):
    """Send every `every`-th emulator frame of this game to the sinks. Only this game
    object is hooked: the scratch copies choose_moves() makes are never shown."""
    original_frame = game.frame
    count = [0]
    next_time = [time.perf_counter()]

    def frame(*buttons):
        original_frame(*buttons)
        count[0] += 1
        if count[0] % every:
            return
        screen = game.env.screen
        for sink in sinks:
            sink(screen)
        if realtime_fps:
            next_time[0] += every / realtime_fps
            delay = next_time[0] - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_time[0] = time.perf_counter()

    game.frame = frame


# ----------------------------------------------------------------------------
# Playing one continuous game with a saved policy
# ----------------------------------------------------------------------------
def play(policy, game, max_pieces, choices, show_text):
    goal_weights, controller_weights, strategies = policy
    goal = None
    uses = {0: 0, 1: 0}
    goals_used = {g: 0 for g in evo.GOALS}

    while not game.game_over and game.pieces_placed < max_pieces:
        state = game.get_state()

        # block goal, chosen at the start of every block (as in Individual_Strategizer)
        if game.pieces_placed % evo.BLOCK_PIECES == 0:
            signal = np.dot(goal_weights, evo.policy_inputs(state))
            goal = "flatness" if signal >= 0 else "lowness"
            goals_used[goal] += 1
            block = game.pieces_placed // evo.BLOCK_PIECES + 1
            print(f"--- Block {block} (pieces {game.pieces_placed + 1}-{game.pieces_placed + evo.BLOCK_PIECES}): "
                  f"goal {goal} | {game.pieces_placed}/{max_pieces} pieces so far, {game.lines} lines ---",
                  flush=True)

        # the switch picks a strategy for this piece (as in Individual_Game.pick_move)
        features = evo.policy_inputs(state)
        features.extend(float(state["current"] == piece) for piece in evo.PIECES)
        strategy = 0 if np.dot(controller_weights[evo.GOALS.index(goal)], features) >= 0 else 1
        uses[strategy] += 1

        move = evo.choose_moves(game, strategies[strategy], choices=choices)
        if move is None:
            print("No placement could be verified; stopping.")
            break
        result = game.place(*move)

        status = (f"piece {game.pieces_placed:4d} | {state['current']} | goal {goal:8s} | "
                  f"strategy {strategy} | lines {game.lines:3d} | score {game.score:6d}")
        if result["lines_cleared"]:
            status += f" | cleared {result['lines_cleared']}!"
        if show_text:
            print(game.render_text())
        print(status, flush=True)

    return game, uses, goals_used


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policies", default=str(evo.POLICY_PATH), help="policy file (.npz)")
    p.add_argument("--policy", type=int, default=0, help="which saved policy to play (see --list)")
    p.add_argument("--list", action="store_true", help="list the saved policies and exit")
    p.add_argument("--seed", type=int, default=evo.SEED,
                   help=f"piece sequence (default {evo.SEED}, the training seed; try others to test it fairly)")
    p.add_argument("--pieces", type=int, default=1000, help="stop after this many pieces")
    p.add_argument("--choices", type=int, default=1,
                   help="1 = always play the policy's top placement; 3 = random among its top 3, as in training")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed for the window (1 = real NES speed)")
    p.add_argument("--scale", type=int, default=3, help="window size multiplier")
    p.add_argument("--no-window", action="store_true", help="don't open a window")
    p.add_argument("--video", help="also save a video, e.g. demo.mp4 or demo.gif")
    p.add_argument("--text", action="store_true", help="print the board after every piece")
    args = p.parse_args()

    print(f"Loading policies from {args.policies}...", flush=True)
    goals, controllers, strategies, objectives = load_policies(args.policies)
    if args.list:
        describe(goals, controllers, strategies, objectives)
        return
    if not 0 <= args.policy < len(goals):
        sys.exit(f"--policy must be between 0 and {len(goals) - 1}")
    print(f"Playing policy {args.policy} of {len(goals)} on seed {args.seed} "
          f"(saved variance={objectives[args.policy][0]:.2f}, mean height={objectives[args.policy][1]:.2f})")

    print("Starting the NES emulator...", flush=True)
    game = NESTetris(seed=args.seed)
    sinks = []
    if not args.no_window:
        print("Opening the game window (press Esc to stop)...", flush=True)
        try:
            sinks.append(WindowSink(args.scale))
        except Exception as e:  # no display / pyglet problem
            print(f"Couldn't open a window ({e}). Use --no-window with --video or --text.")
            return
    if args.video:
        sinks.append(VideoSink(args.video, fps=NES_FPS / 2))   # every 2nd frame -> real-time video

    if sinks:
        attach_frames(game, sinks, every=2,
                      realtime_fps=None if args.no_window else NES_FPS * args.speed)

    policy = (goals[args.policy], controllers[args.policy], strategies[args.policy])
    print(f"Playing up to {args.pieces} pieces...\n", flush=True)
    try:
        game, uses, goals_used = play(policy, game, args.pieces, args.choices, args.text)
    except KeyboardInterrupt:
        print("\nStopped.")
        return
    finally:
        for sink in sinks:
            sink.close()

    print(f"\nFinished: {game.pieces_placed} pieces, {game.lines} lines, score {game.score}, "
          f"game over: {game.game_over}")
    print(f"Strategy use: 0 -> {uses[0]} pieces, 1 -> {uses[1]} pieces | "
          f"blocks by goal: {goals_used}")


if __name__ == "__main__":
    main()
