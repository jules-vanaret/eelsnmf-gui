"""DigitalMicrograph integration for the GUI (pydmbridge front-end).

This module owns everything DM-specific in eelsnmf-gui:

- :class:`DmBridgeAdapter` - a QObject wrapper around pydmbridge's headless
  ``DmBridgeController``: controller callbacks are re-emitted as Qt signals,
  which Qt automatically delivers to the GUI thread.
- :class:`DmSettings` - GUI-local connection settings, persisted by the
  widget through QSettings.
- :func:`settings_from_deployment` - read port/token/session-dir from a
  deployed bridge folder (``bridge_config.json``).
- :func:`results_to_bundle` - convert a ``ProcessingResult`` into a
  pydmbridge bundle for delivery (component spectra as 1D images, loading
  maps as 2D images, the denoised SI ``G @ W @ H`` as a 3D image,
  energy/spatial calibrations, provenance tags).
- :func:`deploy` - one-shot deployment of the remote bridge, configured to
  auto-launch this GUI (``spawn_cmd``) when the bridge starts in GMS.

Design notes (field-learned, keep them):
- The full tag tree is NEVER serialized: some GMS builds corrupt memory on
  group-returning tag APIs. Result metadata is inherited in-DM via
  ``copy_tags_from`` (CopyTagsFrom on the delivered images); only explicit
  scalar tag paths are safe to read.
- SI ingestion does not use fetch_image at all: the remote saves the front
  SI as "STEM SI.dm4" (save_image, written BY DigitalMicrograph), and the
  GUI feeds that folder to its existing, unchanged file-based pipeline.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from qtpy.QtCore import QObject, Signal
except ImportError:  # pragma: no cover - qtpy is a hard dependency of the GUI
    QObject = object
    Signal = None

SETTINGS_VERSION = 1
IMPORT_SUBDIR = "imports"
SI_FILENAME = "STEM SI.dm4"


@dataclass
class DmSettings:
    """GUI-local settings for reaching a deployed bridge remote."""

    host: str = "127.0.0.1"
    port: int = 8522
    token_path: str = ""
    connect_timeout_s: float = 10.0
    io_timeout_s: float = 300.0
    import_root: str = ""
    auto_push: bool = False
    auto_connect: bool = False

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["settings_version"] = SETTINGS_VERSION
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DmSettings":
        version = int(d.get("settings_version", SETTINGS_VERSION))
        if version > SETTINGS_VERSION:
            raise ValueError(
                f"DM settings written by a newer eelsnmf-gui ({version})"
            )
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known and k != "settings_version"})


def settings_from_deployment(deploy_dir: str) -> Dict[str, Any]:
    """Read {port, token_path, session_dir, import_root} from a deployed
    bridge folder (``bridge_config.json``)."""
    with open(os.path.join(deploy_dir, "bridge_config.json"), encoding="utf-8") as fh:
        config = json.load(fh)
    return {
        "port": int(config.get("port", 8522)),
        "token_path": str(config.get("token_file", "")),
        "session_dir": str(config.get("session_dir", "")),
        "import_root": str(config.get("import_root", "")),
    }


def remember_deployment(deploy_dir: str) -> None:
    """Record the deployment folder the GUI takes its connection settings
    from (the ``--dm-dir`` value written into the launcher by --dm-deploy;
    read back by the widget at startup through QSettings)."""
    from qtpy.QtCore import QSettings

    QSettings("eelsnmf-gui", "eelsnmf-gui").setValue(
        "dm/deploy_dir", os.path.abspath(deploy_dir)
    )


def resolve_deployment_settings(deploy_dir: str) -> Optional[Dict[str, Any]]:
    """Connection settings {port, token_path, import_root} from a deployed
    bridge folder, or None when its ``bridge_config.json`` is missing or
    unreadable. The deployment is authoritative: its token file is the one
    the DM-side bridge actually uses."""
    try:
        values = settings_from_deployment(deploy_dir)
    except (OSError, ValueError):
        return None
    return {
        "port": values["port"],
        "token_path": values["token_path"],
        "import_root": values["import_root"],
    }


def default_import_root(session_dir: str) -> str:
    return os.path.join(session_dir or os.getcwd(), IMPORT_SUBDIR)


def new_import_dir(import_root: str) -> str:
    """Timestamped per-import folder: unique source folder per pull, which
    keeps the session cache keys (based on folders) valid."""
    from datetime import datetime

    base = os.path.join(import_root, datetime.now().strftime("dm_%Y%m%d_%H%M%S"))
    target = base
    counter = 2
    while os.path.exists(target):
        target = f"{base}_{counter}"
        counter += 1
    os.makedirs(target, exist_ok=True)
    return target


def deploy(target_dir: str, *, port: int = 8522, gui_cmd: Optional[List[str]] = None) -> List[str]:
    """Deploy the remote bridge configured to auto-launch this GUI.

    The heavy lifting is pydmbridge's installer; we only supply the GUI
    command (this environment's pythonw + ``python -m eelsnmf_gui.cli --dm``)
    and the import root."""
    from pydmbridge import install_remote_scripts

    if gui_cmd is None:
        # --dm-dir makes the auto-launched GUI take port/token from this
        # deployment's bridge_config.json (the freshly generated token) -
        # without it a fresh PC has no token configured and the bridge
        # rejects the connection ("Token mismatch").
        gui_cmd = [
            _gui_python(),
            "-m", "eelsnmf_gui.cli",
            "--dm",
            "--dm-dir", os.path.abspath(target_dir),
        ]
    session_dir = os.path.join(target_dir, "sessions")
    return install_remote_scripts(
        target_dir,
        profile="dm",
        config={
            "port": port,
            "token_file": os.path.join(target_dir, "bridge_token"),
            "session_dir": session_dir,
            "log_file": os.path.join(target_dir, "gui_launch.log"),
            "import_root": os.path.join(session_dir, IMPORT_SUBDIR),
        },
        overwrite=True,
        gui_cmd=gui_cmd,
    )


def _gui_python() -> str:
    exe = sys.executable
    candidate = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return candidate if os.path.isfile(candidate) else exe


class DmBridgeAdapter(QObject):
    """Qt adapter over :class:`pydmbridge.DmBridgeController`.

    Controller callbacks may fire on the controller's worker thread; the
    signals emitted here are automatically queued to the GUI thread."""

    stateChanged = Signal(str, str)
    failed = Signal(str, str)
    logged = Signal(str)
    saved = Signal(dict)
    delivered = Signal(dict)

    def __init__(self, settings: DmSettings, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        from pydmbridge import DmBridgeController

        self.settings = settings
        self._controller = DmBridgeController(
            settings=_controller_settings(settings),
            on_log=lambda msg: self.logged.emit(str(msg)),
            on_state=lambda state, detail="": self.stateChanged.emit(state, detail),
            on_error=lambda op, msg, exc=None: self.failed.emit(op, msg),
            on_done=self._on_done,
        )

    def _on_done(self, operation: str, header: Dict[str, Any]) -> None:
        # Bound method emitting on self: a class-level emit
        # (DmBridgeAdapter.saved.emit) raises on PyQt and the controller's
        # guarded dispatch swallows it - the GUI would never learn that the
        # SI was saved. Field-hit 2026-12: "Error: No folder selected".
        if operation == "save_image":
            self.saved.emit(dict(header))
        elif operation == "deliver_images":
            self.delivered.emit(dict(header))

    def update_settings(self, settings: DmSettings) -> None:
        self.settings = settings
        self._controller.settings = _controller_settings(settings)

    def test_connection(self) -> bool:
        return self._controller.test_connection()

    def save_image(self, path: str, image_id: Optional[int] = None) -> bool:
        return self._controller.save_image(path, image_id=image_id)

    def deliver(self, bundle: Any, *, copy_tags_from: Optional[int] = None,
                save_dir: Optional[str] = None) -> bool:
        return self._controller.deliver_images(
            bundle, save_dir=save_dir, copy_tags_from=copy_tags_from
        )

    def shutdown_remote(self) -> bool:
        return self._controller.shutdown_remote()

    def close(self) -> None:
        self._controller.close()

    @property
    def state(self) -> str:
        return self._controller.state

    @property
    def is_busy(self) -> bool:
        return self._controller.is_busy


def _controller_settings(settings: DmSettings):
    from pydmbridge import ClientSettings

    return ClientSettings(
        host=settings.host,
        port=settings.port,
        token_path=settings.token_path,
        connect_timeout_s=settings.connect_timeout_s,
        io_timeout_s=settings.io_timeout_s,
    )


def _energy_dim_calibration(energy_axis: np.ndarray) -> "Any":
    from pydmbridge.dm import DimCalib

    axis = np.asarray(energy_axis, dtype=np.float64).ravel()
    if axis.size < 2:
        return DimCalib(origin=0.0, scale=1.0, unit="eV")
    scale = float(axis[1] - axis[0])
    return DimCalib(origin=float(axis[0]), scale=scale or 1.0, unit="eV")


def _denoised_model(deco) -> Optional[np.ndarray]:
    """Reconstruction ``X ~ G @ W @ H`` as (nch, n_points), or None.

    EELSNMF's ``get_model()`` returns exactly that shape (X itself is
    ``(nch, n_points)``); decos without it fall back to the explicit
    product when G/W/H are available."""
    if hasattr(deco, "get_model"):
        try:
            return np.asarray(deco.get_model(), dtype=np.float32)
        except Exception:
            return None
    if hasattr(deco, "G") and hasattr(deco, "W") and hasattr(deco, "H"):
        return np.asarray(
            np.asarray(deco.G) @ np.asarray(deco.W) @ np.asarray(deco.H),
            dtype=np.float32,
        )
    return None


def results_to_bundle(
    result: Any,
    *,
    source_name: str = "",
    source_dims: Optional[List[Optional[Dict[str, Any]]]] = None,
) -> Tuple["Any", List[str]]:
    """Convert a ``ProcessingResult`` into a pydmbridge bundle.

    Delivered images (DM dimension order for calibrations):
      - one 1D image per component: the component spectrum ``G @ W[:, k]``
        over the energy axis (EELSNMF models ``X ~ G @ W @ H``; the raw
        ``W`` columns are basis coefficients, not spectra), named
        ``Component k spectrum``;
      - one 2D image per component: the loading map (DM dim 0/1 = the
        spatial calibration of the pulled SI when known), named
        ``Component k loading``;
      - one 3D image: the denoised SI ``G @ W @ H`` reshaped to the SI
        grid (DM dim 0/1 = spatial, dim 2 = energy), named
        ``Denoised SI``.

    Returns ``(bundle, warnings)``; loading maps and the denoised SI are
    skipped (with a warning) when the deco was computed on masked pixels
    or jointly over several SIs, since the flat H rows then cannot be
    folded back to this SI's grid.
    """
    from pydmbridge.dm import Bundle, DMImage, DimCalib

    warnings: List[str] = []
    deco = result.deco
    if hasattr(deco, "G"):
        spectra = np.asarray(
            np.asarray(deco.G) @ np.asarray(deco.W), dtype=np.float32
        )
    else:
        # Decos without a spectral basis (plain SVD-style) degrade to
        # treating W columns as spectra.
        spectra = np.asarray(deco.W, dtype=np.float32)
    loadings = np.asarray(deco.H, dtype=np.float32)
    order = getattr(result.images, "order", None)
    if order is not None:
        order = [int(i) for i in order]
        spectra = spectra[:, order]
        loadings = loadings[order, :]
    n_comp = spectra.shape[1]
    energy_cal = _energy_dim_calibration(result.energy_axis)

    original = (result.images.original or [None])[0]
    spatial_shape = None if original is None else np.asarray(original).shape
    source_dims = list(source_dims or [])
    spatial_dims = [
        DimCalib.from_dict(d) for d in (source_dims + [None, None])[:2]
    ]

    images: List[Any] = []
    for k in range(n_comp):
        name = f"Component {k + 1}"
        images.append(DMImage(
            name=f"{name} spectrum" + (f" of '{source_name}'" if source_name else ""),
            key=f"component_{k + 1}_spectrum",
            data=np.ascontiguousarray(spectra[:, k]),
            dims=[energy_cal],
            tags={"EELSNMF:Component Index": k + 1},
            show=True,
        ))
    if spatial_shape is None or len(spatial_shape) != 2:
        warnings.append("No spatial reference image - loading maps skipped.")
    elif loadings.shape[1] != int(np.prod(spatial_shape)):
        warnings.append(
            "Decomposition used masked pixels - loading maps and the "
            "denoised SI cannot be folded back to the SI grid and were "
            "skipped."
        )
    else:
        for k in range(n_comp):
            name = f"Component {k + 1}"
            images.append(DMImage(
                name=f"{name} loading" + (f" of '{source_name}'" if source_name else ""),
                key=f"component_{k + 1}_loading",
                data=np.ascontiguousarray(loadings[k].reshape(spatial_shape)),
                dims=list(spatial_dims),
                tags={"EELSNMF:Component Index": k + 1},
                show=True,
            ))
        model = _denoised_model(deco)
        if model is None or model.shape[1] != int(np.prod(spatial_shape)):
            warnings.append("Denoised SI unavailable - skipped.")
        else:
            # get_model() is (nch, n_points) in the same row-major pixel
            # order as the loadings: a plain reshape gives (nch, ny, nx),
            # the numpy layout whose last axis maps to DM dim 0 (X).
            images.append(DMImage(
                name="Denoised SI" + (f" of '{source_name}'" if source_name else ""),
                key="denoised_si",
                data=np.ascontiguousarray(
                    model.reshape((spectra.shape[0],) + spatial_shape)
                ),
                dims=list(spatial_dims) + [energy_cal],
                show=True,
            ))
    bundle = Bundle(
        source={"name": source_name or "EELSNMF results"},
        images=images,
    )
    return bundle, warnings
