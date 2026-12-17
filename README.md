# Lesion-and-Restore (v0.1)

Code and data for the preliminary technical report
**"Lesion-and-Restore: Preliminary Evidence That Structured Temporary Leg Impairment During Pretraining Improves Later Learning of a New Task (SAC, MuJoCo Ant)"**
by Sun Yuxuan (independent researcher), v0.1, December 2026. Not peer-reviewed.

The question: if a robot's legs are disabled one at a time during pretraining and its full body is then restored, does it learn a new task faster than a robot pretrained with its full body throughout?

In the ten primary seed pairs, lesion-and-restore pretraining raised the new-task learning-curve AUC by 26.9% over full-body pretraining (paired t-test p = 0.035). These are preliminary results from one robot, one transfer task and one algorithm; see the report for all comparisons, limitations and disclosures.

## Contents

| Path | What it is |
| --- | --- |
| `technical_report.pdf` | The v0.1 report |
| `train.py` | The training script that produced every run in the report (groups A, B, C, D, S, T). Kept byte-for-byte as run; its docstring still calls it `lesion.py`, its name during the study. |
| `run_jobs.sh` | Runs several training jobs in parallel and reports any that fail |
| `reproduce_report.py` | Regenerates the statistical tables and figures in Sections 5 and 6 of the report from `results/` |
| `PREREG.txt` | The timestamped analysis plan written during the study (in Chinese; translated in Section 4 of the report) |
| `results/` | One folder per run, `<group>_seed<N>` (66 runs) |
| `figures/` | The three figures in the report |
| `requirements-analysis.txt`, `requirements-training.txt` | Python packages for analysis and for training |

Each run folder holds:

- `finetune/evaluations.npz`: evaluation on the new task (walking backward) every 15,000 steps for 300,000 steps, 5 deterministic episodes each
- `train_monitor/0.monitor.csv`: every pretraining episode (return, length); not present for group S, which has no pretraining
- `lesion_steps.json`: how many pretraining steps were spent with each leg disabled
- `leg_importance.json` (group T only): the leg-reliance measurement used to choose T's target leg

Trained model weights are not included.

## Reproduce the report's numbers

Requires Python 3.12 or later.

```bash
python -m pip install -r requirements-analysis.txt
python reproduce_report.py            # prints Tables 1 and 2 and the Section 6 analysis
python reproduce_report.py --figures  # also writes fig1-3 as PNG files in the current folder
```

All comparisons are paired by seed (paired t-test and Wilcoxon signed-rank test).

## Rerun training

Each run (1M pretraining steps, then 300k fine-tuning steps) took about 3.5 hours on a laptop CPU and up to about 9 hours on a shared cloud VM, one thread per run.

```bash
python -m pip install -r requirements-training.txt
python train.py --group B --seed 0 --out new_results
# or several at once:
./run_jobs.sh "A B" "0 1 2"
```

`run_jobs.sh` writes to `new_results/` so it never overwrites the released results. Runs in the report used Python 3.13.9 (laptop) and 3.12.3 (cloud); results may differ slightly across machines and library versions.

## Groups

| Group | Pretraining (1M steps) |
| --- | --- |
| A | Full body throughout (control) |
| B | Full 400k, then each leg disabled in turn for 100k, then full 200k (lesion-and-restore) |
| C | A random leg disabled in 40% of episodes, whole run (stopped after 4 seeds) |
| D | Full 400k, a random leg disabled every episode for 400k, full 200k |
| S | No pretraining; learns the new task from scratch |
| T | Full 400k, the most relied-on leg disabled 300k, each other leg about 33k, full 200k |

## How to cite

Sun, Y. (2026). *Lesion-and-Restore: Preliminary evidence that structured temporary leg impairment during pretraining improves later learning of a new task.* Preliminary Technical Report v0.1. DOI: [10.5281/zenodo.25309787](https://doi.org/10.5281/zenodo.25309787).

See also `CITATION.cff`.

## License

- Code (`train.py`, `run_jobs.sh`, `reproduce_report.py`): MIT License, see `LICENSE`.
- Report, data and figures (`technical_report.pdf`, `results/`, `figures/`, `PREREG.txt`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA.md`.
