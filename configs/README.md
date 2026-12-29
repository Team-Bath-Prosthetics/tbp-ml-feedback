# Configs

W&B sweep configs. Each YAML file defines one hyperparameter sweep.

| File | Sweeps |
|---|---|
| `mlp_ae_sweep.yaml` | `MLPAutoencoder` via `src/tactile/training/mlp_ae_train.py` |
| `vae_sweep.yaml` | `MLPVAE` via `src/tactile/training/vae_train.py` |

## Logging in to W&B

Run `wandb login` once and paste your API key from https://wandb.ai/authorize. It's saved to `~/.netrc`, so you won't need it again on that machine.

Keep the key secret: never commit it, paste it into code or configs, or share it in chat. `.env` and `.netrc` are git-ignored. If a key leaks, revoke it on the same page and make a new one.

Runs should go to the team's W&B workspace (`<entity>` below). If you don't have access, contact Toby (tdv28@bath.ac.uk).

## Running a sweep

From the repo root (`data_dir` is relative to where the agent runs):

```bash
wandb sweep configs/mlp_ae_sweep.yaml         # creates the sweep, prints the command to run the agent
wandb agent --count 20 <entity>/tbp-ml-feedback/<sweep-id> # Note: you can copy this ^^ and add the --count 20 flag instead
```

Run `wandb agent` on more machines (or terminals) with the same ID to run trials in parallel. Results show up under the project's **Sweeps** tab.

For the VAE, only the config file and run count change:

```bash
wandb sweep configs/vae_sweep.yaml
wandb agent --count 40 <entity>/tbp-ml-feedback/<sweep-id> # always give a --count: this sweep never stops by itself
```

## Reading the VAE sweep

Don't just pick the run with the lowest `val_loss`. A VAE balances two things, and `beta` sets the balance:

- `val_loss`: reconstruction error. Low means the frames are rebuilt accurately.
- `val_kl_loss`: how far the latent codes are from a standard normal distribution. Low means a smoother, more regular latent space, but almost 0 means the model has collapsed and ignores its input.

`val_loss` alone tends to favour the smallest `beta`. Instead, make a scatter plot in W&B of `val_loss` against `val_kl_loss`, coloured by `beta`, and pick the run with the lowest `val_kl_loss` whose `val_loss` is still acceptable. Don't rank runs by `val_elbo_loss`: `beta` is part of its formula, so runs with different `beta` values aren't comparable.

## Editing or adding a sweep

- Parameter types: `values: [...]` (pick from a list), `value: x` (fixed), or `distribution` + `min`/`max` (e.g. `log_uniform_values` for learning rates).
- `method`: `bayes` (used by the MLP AE sweep), `random` (used by the VAE sweep), or `grid` (grid only works with `values`/`value`, no distributions).
- `metric.name` must be something the script logs (`val_loss`, `val_adc_mae`, `train_loss`; the VAE also logs `val_kl_loss` and `val_elbo_loss`).
- For a new model, copy `mlp_ae_sweep.yaml`, point `program` at its training script, and make sure that script reads its hyperparameters from `run.config`.

Full syntax: https://docs.wandb.ai/guides/sweeps/define-sweep-configuration
