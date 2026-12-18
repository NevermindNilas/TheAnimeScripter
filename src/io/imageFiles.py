"""Image files through cv2, at any path.

``cv2.imread`` and ``cv2.imwrite`` hand the path to the C runtime, which on
Windows reads it in the system code page: a path with characters outside it
does not open, or the image lands in a file with a garbled name while
``imwrite`` returns True (issue #457). These two leave the file to Python and
only the codec to cv2; the pixels and the bytes written are the same.
"""

import os


def readImage(path: str):
    """``cv2.imread(path, cv2.IMREAD_UNCHANGED)``; None if it is not an image.

    A file that cannot be opened raises ``OSError``.
    """
    import cv2  # lazy: only single-image runs need it
    import numpy as np

    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def writeImage(path: str, image, params=()) -> bool:
    """``cv2.imwrite(path, image, params)``; False if cv2 cannot encode it.

    A file that cannot be written raises ``OSError``.
    """
    import cv2

    ok, data = cv2.imencode(os.path.splitext(path)[1], image, list(params))
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(data)
    return True
