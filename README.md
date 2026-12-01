# Lead-field-projected 1/f noise matches biophysical simulation for synthetic EEG pretraining

**BioDiff: code and manuscript for a shaped-noise control of biophysical EEG
simulators.**
Paper: [`paper/condensed/main.pdf`](paper/condensed/main.pdf) (13 pages).

Simulated EEG is often used to pretrain neural networks before they see real
recordings, and when that helps, the credit usually goes to the biology in the
simulator. We tested that with a control that has no biology at all: random
noise placed on the brain's surface and passed through a head model. Our most
detailed biophysical pipeline never beat it.

## The question

When a network pretrained on simulated EEG does better on real EEG, three
things could be responsible:

1. **The head model.** The skull and scalp blur brain activity, so nearby
   electrodes see similar signals. The matrix that maps brain activity to
   electrodes is called the *lead field*.
2. **The spectrum.** Real EEG has more power at low frequencies than at high
   ones, roughly following a 1/f curve.
3. **The neural dynamics.** Rhythms, coupling between brain regions, and
   events such as epileptic spikes.

A detailed simulator supplies all three. Our control supplies only the first
two, and it costs one matrix multiplication.

## Method

```mermaid
flowchart LR
    A["Shaped-noise control<br/>1/f noise on 448 brain regions"] --> L["Head model (lead field)<br/>brain regions to electrodes"]
    B["Biophysical pipeline<br/>neural-mass simulator,<br/>diffusion model,<br/>tuning on real EEG"] --> L
    L --> P["Pretrain one small encoder<br/>to fill in masked signal"]
    C["Real EEG"] --> P
    P --> T["Freeze the encoder,<br/>fit a linear probe,<br/>score on real EEG"]
```

Every pretraining source supplies the same amount of data (1,024 two-second
windows) to the same small convolutional encoder, which learns by
reconstructing masked parts of the signal. The encoder is then frozen and a
linear classifier on top of it (a *linear probe*) is scored on real recordings
from people it has never seen.

The pretraining sources:

- **Shaped-noise control.** Independent 1/f noise on each of 448 brain
  regions, projected through the lead field. The *pink* control uses a fixed
  1/f slope; the *matched* control uses the slope measured in the real data.
- **Biophysical pipeline.** Jansen-Rit neural-mass models (a standard model of
  a small patch of cortex) coupled across the brain, with labelled epileptic
  patches. A diffusion model is trained on the simulator's output and then
  tuned on real EEG. After the control first beat it, we recalibrated the
  simulator three times.
- **Real EEG**, as the reference.
- **Scratch**, an encoder with no pretraining, as the floor.

The real-data tests:

| Test | Data | Score |
|---|---|---|
| Sex and age of children from resting EEG | Healthy Brain Network, 21 held-out subjects | Balanced accuracy (sex), correlation with true age |
| Seizure detection | CHB-MIT (23 patients) and Siena (14 patients), held-out patients | AUROC per patient (0.5 is chance, 1.0 is perfect) |

All comparisons are paired, with 95% confidence intervals that resample
subjects or patients, and on the seizure test the pretraining seeds as well.

## Results

### 1. On sex and age, the control sets the bar

![Each simulator generation compared with the pink control on sex and age](paper/condensed/figures/fig1_hbn_contrasts.png)

*Each row is one version of the simulator, shown as its score minus the
control's. Points left of the vertical line are worse than the control. The
bottom row is pretraining on real EEG.*

| Pretraining data | Sex (balanced accuracy) | Age (correlation) |
|---|---|---|
| None (scratch) | 0.710 | 0.335 |
| **Pink control** | **0.803** | **0.520** |
| Biophysical pipeline, first version | 0.731 | 0.421 |
| Biophysical pipeline, second version (broadband) | 0.765 | 0.450 |
| Biophysical pipeline, third version (alpha-tamed, 3 seeds) | 0.797 | 0.517 |
| Biophysical pipeline, fourth version (9 Hz, clean rerun) | 0.792 | 0.519 |
| Real EEG | 0.785 | 0.512 |

The pipeline rows are samples from the diffusion model trained on each
simulator version.

- The control matches pretraining on real EEG.
- The first two versions are clearly worse than the control.
- The recalibrated versions catch up with the control and never pass it.
- Tuning the diffusion model on real EEG made its output measurably more
  realistic and changed these scores by nothing we could detect.

**Why the early simulators lost.** They produced a far stronger alpha rhythm
(around 10 Hz) than real EEG has. A signal dominated by one rhythm is easy to
fill in when parts are masked, so the encoder learned little from it. Each
recalibration that weakened the rhythm closed the gap.

### 2. On seizure detection, the simulator ties the control and real data wins

Sex and age might be readable from the head model and spectrum alone, which
would favour the control. Seizure detection is a test where the simulator's
epileptic patches should matter.

![Each pretraining source compared with the matched control on seizure detection](paper/condensed/figures/fig2_seizure_contrasts.png)

*Each row is one pretraining source, shown as its AUROC minus the matched
control's. Open circles repeat the run after a simulator defect was fixed.*

| Pretraining data | CHB-MIT | Siena |
|---|---|---|
| None (scratch) | 0.691 | 0.704 |
| **Matched control** | **0.717** | **0.772** |
| Simulator without epileptic patches | 0.713 | 0.783 |
| Simulator with epileptic patches | 0.717 | 0.764 |
| Real EEG between seizures | 0.763 | 0.798 |

- Every synthetic source is within about 0.01 AUROC of the control.
- The simulated epileptic patches add nothing: the simulator scores the same
  with and without them.
- Real EEG is better than every synthetic source on CHB-MIT (+0.046 over the
  control, interval above zero) and leads on Siena (+0.026, interval includes
  zero). So the test can tell sources apart; the simulator just does not
  separate from noise.

**Why the patches did not help.** They do reach the electrodes, but over a
two-second window they look like a smooth rhythm, not a distinctive spike
shape. The strongest sign of a seizure in these windows is simply amplitude,
and the standard step of normalizing each window removes it for every source.

### 3. More realistic data was not more useful

![Transfer scores against two measures of realism and against pretraining loss](paper/condensed/figures/fig3_realism_utility.png)

*Each point is one pretraining source. Left and centre: how far its spectrum
is from real EEG. Right: how hard its masked signal was to reconstruct.*

The pink control (the green triangle at 0.7 in the left panels) is far from
real EEG by spectral slope and has no alpha rhythm, yet it transfers as well
as real EEG. The only pattern is coarse: sources with a much too strong alpha
rhythm (orange squares) are the easiest to reconstruct and transfer worst.

## What this means

- For this kind of encoder, the head model and a 1/f spectrum supply the
  benefit of synthetic EEG pretraining. The neural dynamics added nothing we
  could measure.
- Any study that reports a gain from simulated EEG should include this
  control and report paired differences against it.
- Realism scores should be reported as realism, not as evidence that the data
  is useful for pretraining.

**Limits.** These results are for one small encoder, two-second windows with
amplitude normalized, and one training objective. Under a contrastive
objective, real EEG does beat the control on the sex test. The head model is a
population template, and the sex and age test has 21 held-out subjects. The
results are about pretraining usefulness; they do not show that neural-mass
models are poor models of EEG.

## Using this repository

```bash
uv sync --extra dev                      # Python 3.12, PyTorch from the CUDA 12.4 index
uv run python -m pytest tests/ -q        # 58 tests, CPU, about a minute
```

| Path | Contents |
|---|---|
| `src/biodiff/` | The simulator, lead-field construction, diffusion model, refinement and evaluation code |
| `scripts/` | Numbered in the order the project ran them, from simulation (`01`) to the paper's figures (`33`) |
| `configs/` | One YAML file per simulator version |
| `paper/condensed/` | The manuscript (`main.tex`, `main.pdf`), its checked bibliography, tables and figures |
| `paper/paper.md` | The longer first draft, with the result file behind every number |
| `docs/PROJECT_LOG.md` | The full project record: every claim, its status and its result files, and the script table |

Not in the repository:

- **Results and generated data.** `data/` and `runs/` are not tracked. The
  scripts regenerate them, but a full run takes days of GPU time, so the
  paper's numbers cannot be re-read from a fresh clone without rerunning.
  Once they exist, `scripts/33_condensed_figures.py` rebuilds the paper's
  tables and figures on a CPU.
- **The real datasets.** CHB-MIT and Siena are fetched by
  `scripts/30_seizure_ingest.py --download`. LEMON and HBN (the `HBN_EEG_R1`
  release) are downloaded by hand from their own sites; point the scripts at
  them with the environment variables `BIODIFF_LEMON_DIR` and
  `BIODIFF_HBN_DIR`.
- **Some audit scripts.** The scratch scripts behind three parts of the
  seizure audit were not kept in the repository; details are in the project
  log.

## AI use

AI tools were used in this project to write and revise code and to assist
with the literature review.

## Citation and license

If you use this work, please cite the manuscript in `paper/condensed/`:

> Lianxi Song. *Lead-field-projected 1/f noise matches biophysical simulation
> for synthetic EEG pretraining.* 2026. https://github.com/LianxiSong04/BioDiff

The code is under the MIT license (see `LICENSE`). Contact: Lianxi Song,
<lxs10998@gmail.com>.
