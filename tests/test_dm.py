"""Tests for the DigitalMicrograph integration (eelsnmf_gui._dm)."""

from types import SimpleNamespace

import numpy as np

from eelsnmf_gui._dm import (
    DmSettings,
    default_import_root,
    deploy,
    new_import_dir,
    results_to_bundle,
    settings_from_deployment,
)
from eelsnmf_gui._results import (
    EdgeCollection,
    EdgeSeries,
    ImageCollection,
    ProcessingResult,
)


def make_result(nch=8, ny=6, nx=8, n_comp=2, order=None):
    W = np.arange(nch * n_comp, dtype=np.float32).reshape(nch, n_comp)
    H = np.arange(n_comp * ny * nx, dtype=np.float32).reshape(n_comp, ny * nx)
    model = (2.0 * W) @ H  # G @ W @ H with G = 2*identity
    deco = SimpleNamespace(
        # Spectral basis: 2*identity, so the component spectra G @ W are
        # 2 * W and a regression to raw W columns is caught.
        G=(2.0 * np.eye(nch)).astype(np.float32),
        W=W,
        H=H,
        get_model=lambda: model,
        energy_axis=np.linspace(100.0, 107.0, nch),
    )
    original = np.zeros((ny, nx), dtype=np.float32)
    return ProcessingResult(
        images=ImageCollection(
            mixed=[np.zeros((ny, nx, 3))],
            original=[original],
            components=[[np.zeros((ny, nx, 3))] for _ in range(n_comp)],
            mask=None,
            order=order,
        ),
        edges=EdgeCollection(
            combined=EdgeSeries(
                x=np.arange(4.0),
                raw=[np.arange(4.0)],
                smoothed=[np.arange(4.0)],
                norm=[np.arange(4.0)],
            ),
            by_label={},
        ),
        pixel_scale=0.5,
        energy_axis=deco.energy_axis,
        list_keys=["k1"],
        W=deco.W.copy(),
        deco=deco,
    )


def test_results_to_bundle_maps_spectra_and_loadings():
    result = make_result(order=[1, 0])
    bundle, warnings = results_to_bundle(
        result, source_name="My SI", source_dims=[
            {"origin": 0.0, "scale": 2.0, "unit": "nm"},
            {"origin": 0.0, "scale": 2.0, "unit": "nm"},
        ]
    )
    assert warnings == []
    assert len(bundle.images) == 5
    spec0, spec1, load0, load1, denoised = bundle.images
    # Component spectra are G @ W columns (= 2 * W here), not raw W.
    np.testing.assert_array_equal(spec0.data, 2.0 * result.deco.W[:, 1])
    np.testing.assert_array_equal(spec1.data, 2.0 * result.deco.W[:, 0])
    assert spec0.dims[0].unit == "eV" and abs(spec0.dims[0].scale - 1.0) < 1e-9
    np.testing.assert_array_equal(load0.data, result.deco.H[1].reshape(6, 8))
    assert load0.dims[0].scale == 2.0 and load0.dims[0].unit == "nm"
    assert spec0.tags == {"EELSNMF:Component Index": 1}
    assert "My SI" in spec0.name and "My SI" in load1.name
    # Denoised SI: (nch, n_points) model reshaped to (nch, ny, nx), with
    # DM dims X, Y (spatial calibration) then energy.
    np.testing.assert_array_equal(
        denoised.data, result.deco.get_model().reshape(8, 6, 8)
    )
    assert denoised.data.shape == (8, 6, 8)
    assert [d.unit for d in denoised.dims] == ["nm", "nm", "eV"]
    assert denoised.dims[0].scale == 2.0 and denoised.dims[2].scale == 1.0
    assert "My SI" in denoised.name
    wire = bundle.to_wire()
    assert len(__import__("pydmbridge").dm.Bundle.from_wire(wire).images) == 5


def test_results_to_bundle_denoised_fallback_without_get_model():
    """Without get_model(), the denoised SI falls back to G @ W @ H."""
    result = make_result()
    result.deco = SimpleNamespace(
        G=result.deco.G, W=result.deco.W, H=result.deco.H,
        energy_axis=result.deco.energy_axis,
    )
    bundle, warnings = results_to_bundle(result)
    assert warnings == []
    expected = result.deco.G @ result.deco.W @ result.deco.H
    np.testing.assert_array_equal(bundle.images[-1].data, expected.reshape(8, 6, 8))


def test_results_to_bundle_denoised_skipped_without_model():
    """A deco with neither get_model() nor G gives spectra+loadings only."""
    result = make_result()
    result.deco = SimpleNamespace(
        W=result.deco.W, H=result.deco.H,
        energy_axis=result.deco.energy_axis,
    )
    bundle, warnings = results_to_bundle(result)
    assert len(bundle.images) == 4  # 2 spectra + 2 loadings
    assert any("Denoised SI unavailable" in w for w in warnings)


def test_results_to_bundle_defaults_to_deco_order():
    result = make_result(order=None)
    bundle, _ = results_to_bundle(result)
    np.testing.assert_array_equal(bundle.images[0].data, 2.0 * result.deco.W[:, 0])


def test_results_to_bundle_skips_loadings_when_masked():
    result = make_result()
    result.deco.H = result.deco.H[:, :24]  # masked pixels: flat rows != ny*nx
    bundle, warnings = results_to_bundle(result)
    assert len(warnings) == 1 and "mask" in warnings[0].lower()
    assert len(bundle.images) == 2  # spectra only


def test_dm_settings_ignores_unknown_keys():
    settings = DmSettings.from_dict({"port": 9999, "future_flag": True})
    assert settings.port == 9999
    assert not hasattr(settings, "future_flag")


def test_settings_from_deployment(tmp_path):
    deploy_dir = tmp_path / "dmbridge"
    deploy_dir.mkdir()
    (deploy_dir / "bridge_config.json").write_text(
        '{"port": 8523, "token_file": "C:/t/tok", "session_dir": "C:/s",'
        ' "import_root": "C:/s/imports"}'
    )
    values = settings_from_deployment(str(deploy_dir))
    assert values["port"] == 8523
    assert values["token_path"] == "C:/t/tok"
    assert values["import_root"] == "C:/s/imports"


def test_resolve_deployment_settings_none_when_config_missing(tmp_path):
    from eelsnmf_gui._dm import resolve_deployment_settings

    assert resolve_deployment_settings(str(tmp_path / "nope")) is None
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "bridge_config.json").write_text("{not json")
    assert resolve_deployment_settings(str(broken)) is None


def test_new_import_dir_is_timestamped_and_unique(tmp_path):
    import_root = default_import_root(str(tmp_path))
    first = new_import_dir(import_root)
    second = new_import_dir(import_root)
    assert first.startswith(import_root)
    assert first != second


def test_deploy_configures_gui_autostart(tmp_path):
    target = tmp_path / "dmbridge"
    paths = deploy(str(target))
    assert (target / "start_bridge.py").exists()
    assert (target / "start_bridge.s").exists()
    import json

    config = json.loads((target / "bridge_config.json").read_text())
    assert config["spawn_cmd"][1:4] == ["-m", "eelsnmf_gui.cli", "--dm"]
    assert config["spawn_cmd"][-2:] == ["--dm-dir", str(target)]
    assert len(paths) > 5


def test_adapter_done_callback_reaches_instance_slots(qtbot):
    """on_done must emit on the adapter *instance*: a class-level emit
    raises on PyQt and is swallowed by the controller's guarded dispatch,
    so the GUI never learns the SI was saved (field-hit)."""
    from qtpy.QtCore import QObject

    from eelsnmf_gui._dm import DmBridgeAdapter, DmSettings

    saved, delivered = [], []

    class Recorder(QObject):
        def __init__(self, adapter):
            super().__init__()
            adapter.saved.connect(lambda h: saved.append(h))
            adapter.delivered.connect(lambda h: delivered.append(h))

    adapter = DmBridgeAdapter(DmSettings())
    Recorder(adapter)
    # Drive the callback exactly as the controller does (guarded dispatch):
    # with the old class-level emit the raise was swallowed and the slots
    # never fired.
    adapter._controller._fire(adapter._controller.on_done, "save_image",
                              {"image_id": 3, "name": "SI"})
    adapter._controller._fire(adapter._controller.on_done, "deliver_images",
                              {"delivered": 4})
    adapter._controller._fire(adapter._controller.on_done, "test_connection", {})
    assert saved == [{"image_id": 3, "name": "SI"}]
    assert delivered == [{"delivered": 4}]
    adapter.close()
