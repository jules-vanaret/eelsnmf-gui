import argparse
import os

from qtpy.QtWidgets import QApplication

from ._widget import EELSProcessingWidget


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="eelsnmfgui",
        description="GUI for EELS NMF processing.",
    )
    parser.add_argument(
        "--pre",
        action="store_true",
        help=(
            "show the preprocessing controls and preprocess the loaded "
            "spectrum images (ZLP alignment, despiking). Without this flag, "
            "the loaded SIs are assumed already preprocessed."
        ),
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help=(
            "allow joint processing of several folders (shows the "
            "'Process folders' selector). Without this flag, folders are "
            "processed individually."
        ),
    )
    parser.add_argument(
        "--dm",
        action="store_true",
        help=(
            "enable the DigitalMicrograph bridge: a 'Pull SI from DM' row "
            "in the Data Input section, a DigitalMicrograph panel "
            "(connection, push results) and auto-connect on start. Used by "
            "the GMS launcher (start_bridge.s) to open the GUI from DM."
        ),
    )
    parser.add_argument(
        "--dm-deploy",
        nargs="?",
        const=os.path.join(os.path.expanduser("~"), "dmbridge"),
        default=None,
        metavar="TARGET",
        help=(
            "deploy the DM-side bridge into TARGET (default: ~/dmbridge), "
            "configured to auto-launch this GUI with --dm when the bridge "
            "starts in GMS, then exit without opening the GUI."
        ),
    )
    parser.add_argument(
        "--dm-dir",
        default="",
        metavar="DIR",
        help=(
            "use the bridge deployed in DIR: the GUI takes port/token "
            "from its bridge_config.json. Written into the GMS launcher "
            "by --dm-deploy; you normally never pass it by hand."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)
    if args.dm_deploy is not None:
        from ._dm import deploy

        paths = deploy(args.dm_deploy)
        print(f"Deployed {len(paths)} files to {args.dm_deploy}")
        print(
            "Next: make this folder available to the DM machine, then run "
            "start_bridge.s in GMS - the GUI opens by itself."
        )
        return
    if args.dm_dir:
        from ._dm import remember_deployment

        remember_deployment(args.dm_dir)
    app = QApplication.instance() or QApplication([])
    widget = EELSProcessingWidget(
        debug=False, pre_mode=args.pre, joint_mode=args.joint, dm_mode=args.dm
    )
    title = "EELS NMF GUI"
    if args.pre:
        title += " (preprocessing)"
    if args.joint:
        title += " (joint)"
    if args.dm:
        title += " (DigitalMicrograph)"
    widget.setWindowTitle(title)
    widget.show()
    app.exec_()


if __name__ == "__main__":
    main()
