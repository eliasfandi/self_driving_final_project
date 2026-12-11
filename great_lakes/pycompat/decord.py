"""Stub: ReCogDrive imports decord but loads images with PIL."""


class VideoReader:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("decord is not installed; image loading uses PIL")


def cpu(device_id=0):
    return device_id
