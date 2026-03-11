from utils.bbox_utils import get_center_of_bbox, get_foot_position, measure_distance
import numpy as np


def assign_ball_to_player(tracks, max_dist=100):
    """Return a numpy array with team id (1 or 2) controlling the ball for each frame.

    This naive implementation finds the player whose foot position is closest to the ball
    position on each frame. If the minimum distance is below ``max_dist`` the player is
    considered to have possession. The player's ``team`` field is used to determine which
    team is in control; if missing the function defaults to team 1. The function also
    tags the corresponding player entry in ``tracks`` with ``'has_ball'`` for use by the
    drawing routines.
    """

    num_frames = len(tracks.get("players", []))
    team_control = []

    for frame_num in range(num_frames):
        ball_dict = tracks.get("ball", [])[frame_num]
        player_dict = tracks.get("players", [])[frame_num]

        team = 0
        if ball_dict:
            # usually one ball with ID 1
            _, ball_info = next(iter(ball_dict.items()))
            ball_pos = get_center_of_bbox(ball_info["bbox"])

            min_d = float("inf")
            closest_pid = None
            closest_team = None

            for pid, player in player_dict.items():
                player_pos = get_foot_position(player["bbox"])
                d = measure_distance(ball_pos, player_pos)
                if d < min_d:
                    min_d = d
                    closest_pid = pid
                    closest_team = player.get("team", 1)

            if min_d < max_dist and closest_pid is not None:
                team = closest_team if closest_team in (1, 2) else 1
                # mark possession for drawing
                player_dict[closest_pid]["has_ball"] = True

        # fallback: no ball or too far, assign default team 1
        if team == 0:
            team = 1

        team_control.append(team)

    return np.array(team_control)
