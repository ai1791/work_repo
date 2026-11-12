from object_concentration.detect import measure_frames
from object_concentration.metric import Concentration, format_report
from object_concentration.video import read_video

__all__ = ["Concentration", "format_report", "measure_video"]


def measure_video(path: str, target: str = "middle") -> Concentration:
    frames = read_video(path)
    return measure_frames(frames, target=target)
