# eelsnmf-gui

GUI for [EELS NMF](https://github.com/PauTorru/EELSNMF) processing, including a standalone Qt GUI and
a scriptable processing API for scripts and batch workflows.

## Installation

Install the EELSNMF backend from source:
```
pip install "EELSNMF[EML] @ git+https://github.com/PauTorru/EELSNMF.git"
```

Then install package from source:

```
git clone https://github.com/jules-vanaret/eelsnmf-gui
cd eelsnmf-gui
pip install -e .
```

If you want GPU support, make sure to install [cupy](https://docs.cupy.dev/en/stable/install.html) (we recommend using the conda installer or equivalent to minimize dependency issues):
```
conda install -c conda-forge cupy
```

## How to run the GUI:

Using the console entry point:
```
eelsnmfgui
```
By default the GUI assumes the loaded spectrum images are already
preprocessed (despiked, ZLP-aligned), hides the preprocessing controls, and
processes folders individually. To show the preprocessing controls (and
preprocess the data on load) and/or allow joint processing of several
folders, use:
```
eelsnmfgui --pre --joint
```
or calling the script directly (make sure to run from the package root):
```
python run_gui.py
```

## Features

- Qt GUI for end-to-end EELS NMF workflows (preprocess, masking, decomposition,
	plotting, exports).
- `Session` API (`src/eelsnmf_gui/session.py`) exposing the same pipeline
	stages for scripted usage outside the GUI.
- Stage-wise caching: preprocessing, masks, and fitted decompositions are
	reused and invalidated automatically when their inputs change.

## Testing

Run the test suite with:
```
python -m pytest
```
Unit, session, and widget tests run without EELSNMF installed; the
end-to-end tests marked `integration` run when EELSNMF is available and can
be skipped with `pytest -m "not integration"`.

## Use from DigitalMicrograph (optional)

The GUI can be driven from GMS via the [pydmbridge](../pydmbridge) package.
One-time setup on the GUI machine:

```bash
python -m eelsnmf_gui.cli --dm-deploy [TARGET]   # default target: ~/dmbridge
```

Make the deployed folder available to the DM machine, then the user flow is:

1. open the SI in GMS and run the deployed `start_bridge.s` (paste it into
   the script window, tick *Execute in background*, Ctrl+Enter);
2. the GUI opens by itself (`--dm`), already connected - its launcher reads
   port/token from the deployment's `bridge_config.json` (`--dm-dir`);
3. **Pull SI from DM** (Data Input section): GMS saves the front SI itself
   as `STEM SI.dm4`, which flows through the normal folder pipeline;
   single-SI files (no dual-EELS low-loss) are used as loaded, and with
   `--pre` the ZLP-alignment step is skipped for them;
4. process as usual, then **Push results to DM** (component spectra as
   calibrated line plots, loading maps with the SI's spatial calibration,
   the denoised SI `G @ W @ H` on the SI grid, tag tree inherited in-DM via
   `CopyTagsFrom`).

Closing the GUI politely stops the bridge, so the GMS script window is free
again immediately (GMS runs only one Python script at a time). Opening the
GUI without `--dm` keeps the pure-Python workflow unchanged (no DM row or
panel).

## License

Distributed under the terms of the BSD-3 license.
