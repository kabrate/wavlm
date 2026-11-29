# WavLM-based speech anti-spoofing

Research scripts associated with *A lightweight end-to-end anti-spoofing voice model based on WavLM* (ICACS 2024).

## Paper code

The main implementation is in [paper-icacs-2024/](paper-icacs-2024/).

| File | Purpose |
| --- | --- |
| model.py | Classifier and attention pooling |
| dataset.py | ASVspoof 2019 LA data loading |
| train.py | Training |
| evaluate.py | Evaluation, optional fixed-length input and score export |
| metrics.py | EER utility |
| requirements.txt | Python dependencies |

```bash
cd paper-icacs-2024
pip install -r requirements.txt
python train.py
python evaluate.py --checkpoint ./models/wavlm-custom-5
# Optional six-second input variant
python evaluate.py --checkpoint ./models/wavlm-custom-5 --fixed-seconds 6
```

Obtain ASVspoof 2019 LA from its official provider under its dataset terms. Place audio and protocols under `data/ASVspoof2019/LA/` or configure the paths. Checkpoint architecture and dependency versions must match the experiment. Weights and datasets are not included.

Evaluation now shares a single script, using bona fide-oriented logit differences and class-normalized ROC-based EER. For published comparisons use the official challenge metrics. No end-to-end reproduction has been validated.

The [legacy/](legacy/) directory preserves distinct earlier WavLM-Large and feature-extraction experiments. These prototypes are not part of the main workflow and are not validated.

## Citation

J. Fu et al., “A lightweight end-to-end anti-spoofing voice model based on WavLM,” Proceedings of the 8th International Conference on Algorithms, Computing and Systems (ICACS), 2024.
