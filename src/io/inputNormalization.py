import logging
import os
from urllib.parse import urlparse

import src.constants as cs
from src.io.aeBridge import isAeBridgeInput, unsupportedReason
from src.io.encoderString import isCustomEncoder
from src.io.inputOutputHandler import (
    EXTENSIONS,
    OUTPUT_FILE_EXTENSIONS,
    SEQUENCE_EXTENSIONS,
    _looksLikeMediaFile,
    isSingleImageInput,
    isUrlInput,
)


class InputNormalizationError(ValueError):
    """The input cannot be used as given; the message is shown to the user."""


def processUrlInput(args, outputPath, processingEnabled):
    from src.infra.getFFMPEG import ensureFFMPEG
    from src.infra.logAndPrint import logAndPrint
    from src.io.inputOutputHandler import generateOutputName, titleFileName

    # isUrlInput also takes a scheme-less `www.` link, whose host urlparse
    # reads as a path: every one was refused as "not a YouTube URL".
    url = args.input.strip()
    if "://" not in url:
        url = f"https://{url}"
    host = (urlparse(url).hostname or "").lower()

    # m.youtube.com is what phones share, music.youtube.com a YouTube Music link.
    if host not in ("youtube.com", "youtu.be") and not host.endswith(".youtube.com"):
        raise InputNormalizationError(
            "URL is invalid or not a YouTube URL, please check the URL and try again"
        )

    logging.info("URL is valid and will be used for processing")

    # yt-dlp is the one thing left that runs FFmpeg (stream merge, Adobe mp4
    # conversion), so it is installed on the first URL input, before src.ytdlp
    # reads cs.FFMPEGPATH at import.
    ensureFFMPEG()
    from src.ytdlp import VideoDownloader

    downloader = VideoDownloader(args.input, args.encode_method)
    title = downloader.title

    # processInputOutputPaths' rule, tested on the same abspath'd string (it
    # drops a trailing separator, so `clip.mp4/` stays a file): an --output
    # that names no file TAS writes is a folder, made if it does not exist
    # yet. Testing only isdir sent a new folder to the file branch, and a
    # download-only run renamed the video onto it as an extension-less file.
    outputAbs = os.path.abspath(args.output) if args.output else ""
    namesFolder = not outputAbs.lower().endswith(OUTPUT_FILE_EXTENSIONS)

    # `--output ""` is no output, as processInputOutputPaths reads it.
    if not args.output:
        outputFolder = os.path.join(outputPath, "output")
        os.makedirs(outputFolder, exist_ok=True)
        args.output = os.path.join(
            outputFolder, generateOutputName(args, args.input, title)
        )
    elif namesFolder or os.path.isdir(outputAbs):
        if namesFolder and not processingEnabled and _looksLikeMediaFile(outputAbs):
            # processInputOutputPaths prints this for a processing run; a
            # download-only run exits before it gets there.
            logAndPrint(
                f"--output {outputAbs} names a container TAS does not write, "
                "so it is being treated as an output FOLDER, not a file. "
                f"Supported output containers: {', '.join(EXTENSIONS)}.",
                colorFunc="yellow",
            )
        outputFolder = outputAbs
        os.makedirs(outputFolder, exist_ok=True)
        if not processingEnabled:
            # The rename below needs a file in that folder, not the folder.
            args.output = os.path.join(
                outputFolder, generateOutputName(args, args.input, title)
            )
    else:
        # A bare `--output clip.mp4` has no folder part, and os.makedirs("")
        # raises before anything is downloaded.
        args.output = outputAbs
        outputFolder = os.path.dirname(args.output)
        os.makedirs(outputFolder, exist_ok=True)

    # The download is the processing run's input, so it is named after the
    # video alone (always .mp4, yt-dlp's merge format): with the run's
    # suffixes it was the same path as the output it is processed into.
    stem = titleFileName(title) or "TAS-YTDLP"
    tempOutput = os.path.join(outputFolder, f"{stem}.mp4")
    if processingEnabled and os.path.abspath(tempOutput) == os.path.abspath(
        args.output
    ):
        # Stages that add no suffix (stabilize, motion blur, ...).
        tempOutput = os.path.join(outputFolder, f"{stem}-YTDLP.mp4")

    downloader.download(tempOutput)
    logAndPrint(
        f"Video downloaded successfully to {tempOutput}",
        "green",
    )

    if not processingEnabled:
        if tempOutput != args.output:
            # os.replace: os.rename refuses an existing --output on Windows,
            # and an explicit output is overwritten everywhere else.
            os.replace(tempOutput, args.output)
            logging.info(f"Renamed output to: {args.output}")
        return False

    args.input = str(tempOutput)
    logging.info(f"New input path: {args.input}")
    return True


def normalizeImageInput(args, processingEnabled):
    if "%" in args.input:
        logging.info(f"Image sequence pattern detected: {args.input}")
        args.input = os.path.abspath(args.input)
        cs.AUDIO = False
        return

    if isSingleImageInput(args.input):
        args.input = os.path.abspath(args.input)
        cs.AUDIO = False
        args.single_image_input = True
        args.png_passthrough = True
        logging.info("Single PNG input detected, enabling PNG passthrough mode")

        if isCustomEncoder(args.encode_method):
            # One still is written as an image whatever the encoder string
            # says; a video encoder has nothing to do with it.
            from src.infra.logAndPrint import logAndPrint

            logAndPrint(
                "--custom_encoder is ignored for a single image: it is "
                "written as a PNG.",
                "yellow",
            )
            args.encode_method = "png"
        elif processingEnabled and args.encode_method not in SEQUENCE_EXTENSIONS:
            logging.info(
                "Single PNG with processing detected; forcing --encode_method png for valid image output"
            )
            args.encode_method = "png"
        return

    raise InputNormalizationError(
        "Single image input is not supported for this format. For image sequences, use a pattern like 'frames_%05d.png' or provide a folder containing PNG files."
    )


def normalizeInputArgs(args, outputPath, processingEnabled):
    if not args.input:
        raise InputNormalizationError("No input specified")

    # A URL may end in an image extension, so it is tested first.
    if isUrlInput(args.input):
        return processUrlInput(args, outputPath, processingEnabled)

    if isAeBridgeInput(args.input):
        reason = unsupportedReason(args)
        if reason:
            raise InputNormalizationError(reason)
        return True

    # Each ';'-separated entry is tested as it would be on its own: the joined
    # string's suffix is only the LAST entry's, so "clip.mp4;still.png" wrote
    # the video as one PNG frame and "clip.mp4;anim.gif" encoded it as a GIF.
    # A mixed list is a plain batch; getVideoFiles splits it per entry.
    parts = args.input.lower().split(";")
    if all(part.endswith((".png", ".jpg", ".jpeg")) for part in parts):
        normalizeImageInput(args, processingEnabled)
        return True

    if all(part.endswith(".gif") for part in parts):
        # An --output naming another container keeps the method asked for:
        # gif forced into `--output clip.mp4` processed every frame and then
        # failed at the muxer.
        output = str(getattr(args, "output", None) or "").lower()
        namesOtherContainer = output.endswith(
            OUTPUT_FILE_EXTENSIONS
        ) and not output.endswith(".gif")
        # A --custom_encoder string names its own encoder, and its container
        # follows from that (_customExtension), so it is never swapped for gif.
        if (
            args.encode_method != "gif"
            and not namesOtherContainer
            and not isCustomEncoder(args.encode_method)
        ):
            logging.error(
                "GIF input detected but encoding method is not set to GIF, defaulting to GIF encoding"
            )
            args.encode_method = "gif"
        return True

    try:
        args.input = os.path.abspath(args.input)
    except Exception as error:
        raise InputNormalizationError("Error processing input") from error
    return True
