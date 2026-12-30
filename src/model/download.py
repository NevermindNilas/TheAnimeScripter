"""Network and disk work of fetching model weights; the static name tables are in registry.py."""

import hashlib
import logging
import os

from src.infra.logAndPrint import logAndPrint

from .registry import (
    EXTERNAL_WEIGHTS,
    TASURL,
    modelsMap,
    weightsDir,
)

# Seconds a connect or a single read may block. urlopen has no timeout by
# default, so a connection that stalled mid-download (Wi-Fi drop, NAT expiry)
# hung the run forever instead of reaching the retry below. Per blocking call,
# not a total, so a slow but moving download is never cut off.
DOWNLOAD_TIMEOUT = 60

# Requested names that reuse another model's weights.
_SHARED_WEIGHTS = {
    "video_small_v3": "small_v3",
    "video_base_v3": "base_v3",
    "video_limbo": "limbo",
    "video_limbo_v2": "limbo_v2",
    "video_limbo_v3": "limbo_v3",
}


def downloadAndLog(
    model: str,
    filename: str,
    download_url: str,
    folderPath: str,
    retries: int = 3,
    sha256: str | None = None,
):
    from src.constants import ADOBE

    if ADOBE:
        from src.server.aeComms import progressState

    import zipfile
    from http.client import IncompleteRead
    from urllib.error import HTTPError
    from urllib.request import urlopen

    # Imported lazily so registry-only consumers (modelsList/modelsMap, the
    # drift-guard tests) don't drag in barflow at module import.
    from src.infra.progressBarLogic import ProgressBarDownloadLogic

    tempFolder = os.path.join(folderPath, "TEMP")
    os.makedirs(tempFolder, exist_ok=True)
    # Process-unique staging name: two concurrent TAS runs fetching the same
    # missing model must not share a temp file, or they interleave writes and
    # the loser dies renaming a file the winner still holds open.
    tempFilePath = os.path.join(tempFolder, f"{filename}.{os.getpid()}.part")
    downloadedBytes = 0
    totalSizeInBytes = 0

    for attempt in range(retries):
        try:
            if os.path.exists(os.path.join(folderPath, filename)):
                toLog = f"{model.upper()} model already exists at: {os.path.join(folderPath, filename)}"
                logging.info(toLog)
                return os.path.join(folderPath, filename)

            toLog = f"Downloading {model.upper()} model... (Attempt {attempt + 1}/{retries})"
            logging.info(toLog)
            if ADOBE:
                # Only once the file is known to be missing: sent before the
                # check above, every run with the weights already on disk told
                # the panel it was downloading them.
                progressState.update(
                    {
                        "status": f"Downloading model {os.path.basename(filename)}.",
                    }
                )

            try:
                if os.path.exists(tempFilePath):
                    os.remove(tempFilePath)
            except Exception:
                pass

            response = urlopen(download_url, timeout=DOWNLOAD_TIMEOUT)

            if response.getcode() != 200:
                raise HTTPError(download_url, response.getcode(), None, None, None)

            try:
                totalSizeInBytes = int(response.headers.get("content-length", 0))
                totalSizeInMb = totalSizeInBytes / (1024 * 1024)  # Convert bytes to MB
            except Exception as e:
                totalSizeInBytes = 0  # If there's an error, default to 0 MB
                totalSizeInMb = 0
                logging.error(e)

            loggedPercentages = set()
            downloadedBytes = (
                0  # reset per attempt so the size check below is correct on retries
            )

            try:
                with ProgressBarDownloadLogic(
                    totalSizeInBytes or 1,
                    title=f"Downloading {model.upper()} model... (Attempt {attempt + 1}/{retries})",
                ) as bar:
                    with open(tempFilePath, "wb") as file:
                        while True:
                            data = response.read(1024 * 1024)
                            if not data:
                                break
                            file.write(data)
                            downloadedBytes += len(data)
                            bar(len(data))

                            if totalSizeInBytes > 0:
                                currentMb = downloadedBytes / (1024 * 1024)
                                currentPercentage = int(
                                    (downloadedBytes / totalSizeInBytes) * 100
                                )

                                for milestone in [20, 40, 60, 80, 100]:
                                    if (
                                        currentPercentage >= milestone
                                        and milestone not in loggedPercentages
                                    ):
                                        logging.info(
                                            f"Downloaded {milestone}% of {model.upper()} - {currentMb:.2f}/{totalSizeInMb:.2f} MB"
                                        )
                                        loggedPercentages.add(milestone)
            except UnicodeEncodeError as e:
                logging.warning(
                    f"Progress UI encoding issue on this console ({e}). Continuing without rich UI."
                )

            if totalSizeInBytes > 0 and downloadedBytes != totalSizeInBytes:
                # Server advertised a content-length we did not fully receive, so
                # the temp file is truncated. Trigger the retry/cleanup path
                # instead of committing a corrupt file to the weights cache.
                # NOTE: use ConnectionError, not IncompleteRead(int, int) -- the
                # latter's __repr__/__str__ does len(self.partial), which raises
                # TypeError when partial is an int, and that TypeError (not in the
                # except tuple below) would escape and abort the retry loop.
                raise ConnectionError(
                    f"Incomplete download: received {downloadedBytes} of "
                    f"{totalSizeInBytes} bytes"
                )

            if sha256 is not None:
                with open(tempFilePath, "rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                if digest != sha256:
                    raise ConnectionError(
                        f"{filename}: sha256 is {digest}, expected {sha256}"
                    )

            if filename.endswith(".zip"):
                with zipfile.ZipFile(tempFilePath, "r") as zipRef:
                    zipRef.extractall(folderPath)

                    extractedFiles = zipRef.namelist()
                    onnxFiles = [f for f in extractedFiles if f.endswith(".onnx")]
                    if onnxFiles:
                        filename = onnxFiles[0]

                    elif any(f.endswith(".pth") for f in extractedFiles):
                        filename = [f for f in extractedFiles if f.endswith(".pth")][0]

                    elif os.path.exists(os.path.join(folderPath, filename[:-4])):
                        filename = filename[:-4]

                os.remove(tempFilePath)
            else:
                destPath = os.path.join(folderPath, filename)
                if os.path.exists(destPath):
                    # A concurrent TAS process committed the same model while
                    # we were downloading. Keep its copy; ours is identical.
                    os.remove(tempFilePath)
                else:
                    # os.replace is atomic and overwrites, so a peer committing
                    # between the check above and here cannot fail the commit.
                    os.replace(tempFilePath, destPath)

            try:
                os.rmdir(tempFolder)
            except OSError:
                pass

            toLog = f"Downloaded {model.capitalize()} model to: {os.path.join(folderPath, filename)}"
            logging.info(toLog)
            logAndPrint(toLog, colorFunc="green")

            return os.path.join(folderPath, filename)

        except (
            # OSError covers URLError/HTTPError/ConnectionError/TimeoutError
            # plus filesystem failures (Windows sharing violations, ENOSPC),
            # which used to escape the loop with no retry and no cleanup.
            OSError,
            zipfile.BadZipFile,
            IncompleteRead,
        ) as e:
            logging.error(f"Error during download: {e}")
            # Never remove the destination here: with the atomic commit above a
            # file at destPath is always complete, and possibly a concurrent
            # process's copy.
            try:
                if os.path.exists(tempFilePath):
                    os.remove(tempFilePath)
            except Exception:
                pass
            # A 404 means the asset was never published -- a CLI choice whose
            # weight is missing from the release, not a flaky network. Retrying
            # it twice more only delays an identical failure, and the raw
            # "HTTP Error 404" names neither the model nor the file.
            if isinstance(e, HTTPError) and e.code == 404:
                logAndPrint(
                    f"'{model}' cannot be downloaded: {filename} is not "
                    f"published on the model host ({download_url} returned "
                    "404). This CLI choice has no working weights; please "
                    "pick another method and report it.",
                    colorFunc="red",
                )
                raise
            if attempt == retries - 1:
                raise

    return None


def resolveWeightPath(
    subdir: str,
    filename: str,
    downloadModel: str = None,
    modelType: str = "pth",
    half: bool = True,
    ensemble: bool = False,
    upscaleFactor: int = 2,
) -> str:
    """
    Return the local weight file if present, otherwise download it.

    Args:
        subdir: Folder under `weightsDir` where the file is expected to live.
        filename: Expected filename inside `subdir`.
        downloadModel: Model identifier passed to `downloadModels` when missing.
            Defaults to `subdir` when not provided.
    """
    cachedPath = os.path.join(weightsDir, subdir, filename)
    if os.path.exists(cachedPath):
        return cachedPath
    return downloadModels(
        model=downloadModel if downloadModel is not None else subdir,
        upscaleFactor=upscaleFactor,
        modelType=modelType,
        half=half,
        ensemble=ensemble,
    )


def resolveWeightDir(subdir: str, requiredMembers: tuple[str, ...]) -> str:
    """The folder of a model that ships as a zip of several files, downloaded if incomplete.

    An interrupted download or extraction leaves the folder in place, so the
    folder existing proves nothing: the files the loader opens are checked, and
    a folder missing any of them is fetched again.
    """
    modelDir = os.path.join(weightsDir, subdir)

    def missing():
        return [
            name
            for name in requiredMembers
            if not os.path.exists(os.path.join(modelDir, name))
        ]

    if not missing():
        return modelDir
    downloadModels(model=subdir)
    if missing():
        raise FileNotFoundError(
            f"{subdir} weights are incomplete after downloading (missing "
            f"{', '.join(missing())} in {modelDir}). Delete that folder and retry."
        )
    return modelDir


def _weightsFolderName(registryName: str) -> str:
    """The folder under the weights root that holds this model's files."""
    if not registryName.endswith(("-tensorrt", "-directml")):
        return registryName
    if "rife" in registryName:
        # RIFE TensorRT shares the base folder; RIFE DirectML keeps its own.
        return registryName.replace("-tensorrt", "")
    return registryName.removesuffix("-tensorrt").removesuffix("-directml") + "-onnx"


def downloadModels(
    model: str = None,
    upscaleFactor: int = 2,
    modelType: str = "pth",
    half: bool = True,
    ensemble: bool = False,
) -> str:
    """
    Downloads the model.
    """
    os.makedirs(weightsDir, exist_ok=True)

    downloadModel = model.removesuffix("-mps")
    if downloadModel in (
        "video_limbo-tensorrt",
        "video_limbo_v2-tensorrt",
        "video_limbo_v3-tensorrt",
    ):
        downloadModel = downloadModel.removesuffix("-tensorrt")
        modelType = "pth"  # The multi-view ONNX is generated locally on first use.

    registryName = _SHARED_WEIGHTS.get(downloadModel, downloadModel)
    filename = modelsMap(
        registryName,
        upscaleFactor=upscaleFactor,
        modelType=modelType,
        half=half,
        ensemble=ensemble,
    )

    folderPath = os.path.join(weightsDir, _weightsFolderName(registryName))
    os.makedirs(folderPath, exist_ok=True)

    url, sha256 = EXTERNAL_WEIGHTS.get(filename, (f"{TASURL}{filename}", None))
    return downloadAndLog(downloadModel, filename, url, folderPath, sha256=sha256)
