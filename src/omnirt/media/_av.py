"""Load the optional PyAV runtime at the point of use."""

from contextlib import contextmanager

from omnirt.core.types import DependencyUnavailableError


class MediaError(RuntimeError):
    """PyAV could not read or write a media file."""


@contextmanager
def pyav():
    try:
        import av
    except ImportError as exc:
        raise DependencyUnavailableError("Install OmniRT with the 'timeline' extra to use PyAV media processing.") from exc
    try:
        yield av
    except av.FFmpegError as exc:
        raise MediaError(str(exc)) from exc
