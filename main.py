"""CADRE / 35 PowerShell entry point."""

import argparse
import logging
import sys

import config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CADRE / 35 native webcam preview")
    parser.add_argument("--camera-index", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT)
    parser.add_argument("--fps", type=int, default=config.TARGET_FPS)
    parser.add_argument("--backend", choices=config.CAMERA_BACKENDS, default=config.CAMERA_BACKEND)
    flip = parser.add_mutually_exclusive_group()
    flip.add_argument("--flip", dest="mirror", action="store_true", help="Flip camera frames horizontally once.")
    flip.add_argument("--no-flip", dest="mirror", action="store_false", help="Keep the camera driver's horizontal orientation.")
    parser.set_defaults(mirror=config.MIRROR_CAMERA)
    parser.add_argument("--check", action="store_true", help="Check configuration and logging without opening a webcam.")
    parser.add_argument("--profile", action="store_true", help="Report bounded preview timings at shutdown.")
    args = parser.parse_args(argv)
    try:
        settings = config.CameraSettings(args.camera_index, args.width, args.height, args.fps, args.backend, args.mirror)
    except ValueError as error:
        parser.error(str(error))

    try:
        config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=config.LOG_PATH,
            encoding="utf-8",
            level=config.LOG_LEVEL,
            format="%(asctime)s %(levelname)s %(message)s",
        )
    except OSError as error:
        print(f"CADRE / 35 could not open the log: {error}", file=sys.stderr)
        return 1

    if args.check:
        message = "CADRE / 35 | Configuration and logging ready."
        logging.info(message)
        print(message)
        return 0

    from src.application import run
    from src.camera import CameraError
    from src.hand_tracker import HandTrackingError

    try:
        if args.profile:
            run(settings, profile=True)
        else:
            run(settings)
        return 0
    except KeyboardInterrupt:
        logging.info("Preview stopped by keyboard interrupt.")
        return 0
    except (CameraError, HandTrackingError) as error:
        logging.error("%s", error)
        print(error, file=sys.stderr)
        return 1
    except Exception:
        logging.exception("The native preview stopped unexpectedly.")
        print(f"The native preview stopped unexpectedly. See {config.LOG_PATH} for details.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        logging.shutdown()
