# Jet projection experiments

Experimental code for **Projection Geometry, Placement, and Timing in Diffusion
Models for Particle Jets**. This repository contains the article's JetNet30
experiments, shared numerical routines and small CPU tests.

PS-A and PS-B use a preceding feasible auxiliary state; PS-C uses instantaneous
relaxation. PD is the hard-projection comparator. The unrestricted, terminal,
rejection and clean-estimate controls are retained. Historical configurations
and saved arrays use `PSA`, `PSB` and `RELAX`; `RELAX` corresponds to **PS-C**.

## Quick check

The code was checked in the existing Python 3.10 `pc-jedi` environment. For a
separate environment, install `requirements.txt` using the PyTorch build
appropriate for your CPU/CUDA installation. From this repository:

```bash
conda run -n pc-jedi python -m pytest -q tests
conda run -n pc-jedi python -m scripts.analytic_control
```

The Gaussian control runs on CPU without JetNet files or pretrained weights.
Its output goes under `artifacts/`.

## Inputs and outputs

Set `PAPER_DATA_ROOT` to the directory containing the experiment artifacts;
the default is `./artifacts`. Source code and configurations remain local to
this repository. Historical paths beneath that directory are preserved so
that saved configurations, row IDs and checksums remain traceable.

The full JetNet runs require the original prepared partitions, masks, selected
schedules, protocol seals and input receipts and, for evaluation, generated
clouds and fitted checkpoints. These
large inputs are external to Git. A physical-cloud NPZ contains `x[N,30,3]`
in `(eta_rel, phi_rel, pt_rel)` order, `mask[N,30]`, `labels[N]` in `0..4`, and
unique `ids[N]`. Training archives additionally use standardized energy
coordinates and the ordinary/in-band class tokens.

The original preparation used paired JetNet30/150 donor IDs. Its auxiliary
JetNet150 inputs are needed to reconstruct those exact masks; the article's
training and generation commands are restricted to JetNet30. Use the saved
JetNet30 partitions when available. This repository does not download a new
split or silently replace missing historical inputs. Frozen-input checks
report missing or changed artifacts.

## Experiments

Run any listed module with `python -m scripts.NAME --help` for its interface.
The JSON files in `configs/` retain the original seeds, budgets and selections.

| Article experiment | Main modules in `scripts/` |
|---|---|
| Exact Gaussian control | `analytic_control` |
| Denoiser training and variance calibration | `ps_gain_train`, `ps_gain_calibration` |
| Original unit-energy study and schedule selection | `ps_gain_generation`, `ps_gain_generation_analysis`, `ps_gain_paired_intervals` |
| Q2/Q3 follow-up | `jetnet30_mass_tradeoff` |
| Energy geometry and box controls | `dictamen_breadth`, `dictamen_breadth_score`, `dictamen_breadth_uncertainty`, `dictamen_bridge`, `dictamen_bridge_score` |
| Clean-estimate placement | `placement_sample`, `placement_score`, `placement_intervals` |
| Constituent energy-rank profiles | `analysis.ranks` (run with `python -m analysis.ranks`) |
| Deferred projection and timing | `ps_gain_lazy_profile`, `ps_gain_lazy_clock` |
| Classifier utility | `ps_gain_utility`, `jetnet30_mass_utility`, `dictamen_utility`, `dictamen_mixed_utility` |

Training and profiling retain the original CUDA requirements and check device
ownership. The Gaussian control, tests and analysis of supplied clouds run on
CPU. Runtime results depend on the hardware and implementation.

Classifier runs additionally use pinned upstream sources. Their manifests and
licenses are in `vendor/`; fetch and verify the sources once with:

```bash
python -m scripts.prepare_utility_sources
python -m pip install --target .tools/omnijet_deps -r configs/omnijet_dependencies.txt
```

The second command isolates the small OmniJet display dependencies from the
main environment. Downloaded sources and optional packages are ignored by Git.

`analysis.metrics` computes the joint six-observable distance, W1-M, W1-P,
W1-EFP, coverage and feasibility from explicitly supplied files.
`analysis.coverage` performs the reference-versus-reference calibration.
`analysis.contrasts` computes paired aggregate and class-specific gains from
saved CSVs. Each has `--help`; none opens a dataset on import. Normalization
and coverage radii come from fitting rows, with reference IDs checked for
overlap. The paper's historical test evaluation is descriptive.

The independent statistical units are fitted denoisers. A global gain averages
the classes **before** forming the within-fit ratio, then averages those ratios
over fits. It is different from averaging class-specific percentage gains.
