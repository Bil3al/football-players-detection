# from utils import read_video, save_video
# from trackers import Tracker
# def main():
#     videos_frames = read_video('input_videos/08fd33_4.mp4')

#     # intialize tracker
#     tracker = Tracker('models/best.pt')
#     tracker = tracker.get_object_tracks(videos_frames , read_from_stub=True , stub_path='stubs/track_stibs.pk1')

#     # save video
#     save_video(videos_frames , 'output_videos/output_video.avi')



#     tracker = tracker.get_object_tracks(videos_frames)


# if __name__ == '__main__': 
#     main()

from utils import read_video, save_video
from trackers import Tracker

def main():
    videos_frames = read_video('input_videos/08fd33_4.mp4')

    # intialize tracker and compute tracks
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(videos_frames, read_from_stub=True, stub_path='stubs/track_stibs.pk1')

    # interpolate missing ball positions and add coordinates to every track
    tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])
    tracker.add_position_to_tracks(tracks)

    # compute which team has ball control each frame
    from player_ball_assigner.player_ball_assigner import assign_ball_to_player
    team_ball_control = assign_ball_to_player(tracks)

    # draw output annotations (players, ball, possession, etc.)
    output_video_frames = tracker.draw_annotations(videos_frames , tracks, team_ball_control)

    # save video
    save_video(output_video_frames, 'output_videos/output_video.avi')


if __name__ == '__main__':
    main()