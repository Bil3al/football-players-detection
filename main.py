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

    # intialize tracker
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(videos_frames, read_from_stub=True, stub_path='stubs/track_stibs.pk1')

    # save video
    save_video(videos_frames, 'output_videos/output_video.avi')


if __name__ == '__main__':
    main()