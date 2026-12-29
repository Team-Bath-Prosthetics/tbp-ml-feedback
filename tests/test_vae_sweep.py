"""Checks for the VAE W&B sweep config (configs/vae_sweep.yaml)."""

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("wandb")
yaml = pytest.importorskip("yaml")

from tactile.data_format import ADC_MAX, FRAME_SHAPE
from tactile.models.vae import MLPVAE
from tactile.training import VAETrainConfig, train_vae

REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP_PATH = REPO_ROOT / "configs" / "vae_sweep.yaml"


@pytest.fixture
def sweep():
    return yaml.safe_load(SWEEP_PATH.read_text())


def _write_npz(path: Path, n_frames: int = 8, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, ADC_MAX + 1, size=(n_frames, *FRAME_SHAPE), dtype=np.uint16)
    np.savez_compressed(path, frames=frames, fs=np.float32(30.0), meta=np.array("{}"))


def test_sweep_program_exists(sweep):
    assert (REPO_ROOT / sweep["program"]).is_file()


def test_sweep_parameters_are_vae_train_config_fields(sweep):
    fields = {f.name for f in dataclasses.fields(VAETrainConfig)}
    unknown = set(sweep["parameters"]) - fields
    assert not unknown, f"sweep parameters train_vae() would ignore: {unknown}"


def test_kl_warmup_finishes_before_training_ends(sweep):
    """Otherwise a run would never train at the beta it is labelled with."""
    params = sweep["parameters"]
    assert max(params["kl_warmup_epochs"]["values"]) < params["epochs"]["value"]


def test_sweep_values_are_used_and_metric_is_logged(sweep, tmp_path: Path):
    """Simulate an agent run: run.config holds sampled values that train_vae() must use."""
    for i in range(3):
        _write_npz(tmp_path / f"rec_{i}.npz", seed=i)

    sampled = {"hidden_dims": [32, 16], "latent_dim": 4, "beta": 0.01, "kl_warmup_epochs": 2,
               "batch_size": 4, "epochs": 3, "lr": 1e-3, "weight_decay": 1e-4,
               "data_dir": str(tmp_path)}
    mock_run = MagicMock()
    mock_run.config = sampled
    mock_run.summary = {}
    mock_run.__enter__.return_value = mock_run

    with patch("tactile.training.vae_train.wandb.init", return_value=mock_run), \
         patch("tactile.training.vae_train.MLPVAE", wraps=MLPVAE) as model_cls:
        train_vae(VAETrainConfig(data_dir=Path("does-not-exist"), wandb_mode="disabled"))

    kwargs = model_cls.call_args.kwargs
    assert kwargs["hidden_dims"] == (32, 16)
    assert kwargs["latent_dim"] == 4

    # One log call per epoch; beta climbs to 0.01 over the 2 warmup epochs, then stays
    logged = [call.args[0] for call in mock_run.log.call_args_list]
    assert [metrics["beta"] for metrics in logged] == pytest.approx([0.005, 0.01, 0.01])
    assert sweep["metric"]["name"] in logged[-1]
