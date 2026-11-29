# WavLM-based speech anti-spoofing

Research scripts associated with *A lightweight end-to-end anti-spoofing voice model based on WavLM* (ICACS 2024).

The paper-related research snapshot is in [`paper-icacs-2024/`](paper-icacs-2024/). Earlier repository files are retained at the root.

## Setup

```bash
cd paper-icacs-2024
pip install -r requirements.txt
```

Obtain ASVspoof 2019 LA from its official source under its dataset terms. Place its audio and protocol directories under `data/ASVspoof2019/LA/` relative to the working directory, or edit `asv2019_path`. The feature extractor uses `microsoft/wavlm-base` from Hugging Face. Model checkpoints and datasets are not bundled.

## Scripts

- `train.py`: model training with Hugging Face Trainer.
- `custom3.py`: model implementation and pooling.
- `dataset1.py`: audio loading and batching.
- `eval.py`, `eval-new.py`: experimental evaluation variants.
- `eer1.py`: legacy EER utility.

Example entry point: `python train.py`. For evaluation, configure the checkpoint and protocol paths in the evaluation script before running `python eval.py`. The snapshot preserves experimental model and evaluation logic; the checkpoint architecture and library versions require validation. Legacy EER variants are not authoritative (including integer versus string label handling in `eer1.py` and class normalization in `eer_numpy`); use official ASVspoof evaluation tools to report comparable metrics. This is not a verified end-to-end reproduction of the paper.

## Citation

J. Fu et al., “A lightweight end-to-end anti-spoofing voice model based on WavLM,” Proceedings of the 8th International Conference on Algorithms, Computing and Systems (ICACS), 2024.

