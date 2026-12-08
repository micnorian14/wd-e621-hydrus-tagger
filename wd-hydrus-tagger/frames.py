"""Reading the sampled frames of a video or animation.

The tool tags 5 frames spread over the file (or the middle frame of a very
short one). The file is opened once and those frames are read in order.

The decoder runs on a single thread. Multi-threaded decoding can very
occasionally give a few slightly different pixels from one run to the next;
single-threaded decoding always gives the same frames.
"""
from io import BytesIO

import imageio.v3 as iio
import numpy as np


def sample_indexes(num_frames):
    """Which frames to tag: 5 spread over the file, or the middle one if it has fewer than 7."""
    if num_frames >= 7:
        return np.round(np.linspace(0, num_frames, 7)[1:-1])
    return [np.round(num_frames / 2)]


def read_frame(data, ext, index):
    """Read one frame on its own. Returns (frame, None) or (None, last_error)."""
    last_error = None
    # Prefer pyav when available; fall back to the default backend
    for plugin in ("pyav", None):
        try:
            kwargs = {"index": int(index)}
            if plugin:
                kwargs["plugin"] = plugin
                kwargs["thread_count"] = 1
            return iio.imread(BytesIO(data), extension=ext, **kwargs), None
        except Exception as e:  # noqa: BLE001 - try the next backend
            last_error = e
    return None, last_error


def read_frames(data, ext, indexes):
    """Yield (index, frame, error) for each index, in order. frame is None if it couldn't be read.

    The file is opened once and the frames are read one after another. If that
    fails part way, the rest are read one at a time instead.
    """
    indexes = list(indexes)
    done = 0
    try:
        with iio.imopen(BytesIO(data), "r", extension=ext, plugin="pyav") as video:
            for index in indexes:
                frame = video.read(index=int(index), thread_count=1)
                done += 1
                yield index, frame, None
    except GeneratorExit:
        raise
    except Exception:  # noqa: BLE001, S110 - read the rest one at a time
        pass
    for index in indexes[done:]:
        frame, error = read_frame(data, ext, index)
        yield index, frame, error