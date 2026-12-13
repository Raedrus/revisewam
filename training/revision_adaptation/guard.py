"""Camera reader and Python file guard shared by acquisition and isolated replay."""
import cv2
from contextlib import ExitStack,contextmanager
from unittest.mock import patch


def camera(path):
    return cv2.cvtColor(cv2.imread(str(path),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


@contextmanager
def no_files():
    with ExitStack() as stack:
        for fn in ("builtins.open","io.open","os.open","cv2.imread","numpy.load","torch.load"):
            stack.enter_context(patch(fn,side_effect=AssertionError("Unexpected read in sensor path")))
        yield
