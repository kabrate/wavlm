"""Evaluate an ASVspoof 2019 LA checkpoint and optionally save scores."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainingArguments, Wav2Vec2FeatureExtractor

from dataset import ASVspoof2019Dataset
from metrics import eer
from model import CustomWav2Vec2ForSequenceClassification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="./models/wavlm-custom-5")
    parser.add_argument("--data-root", type=Path, default=Path("./data/ASVspoof2019/LA"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fixed-seconds", type=float, default=0,
                        help="0: dynamic padding; 6: six-second evaluation variant")
    parser.add_argument("--scores", type=Path, default=Path("scores.txt"))
    args = parser.parse_args()
    if args.fixed_seconds < 0:
        parser.error("--fixed-seconds must be non-negative")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(args.checkpoint)
    model = CustomWav2Vec2ForSequenceClassification.from_pretrained(args.checkpoint)
    dataset = ASVspoof2019Dataset(
        str(args.data_root / "ASVspoof2019_LA_eval/flac") + "/",
        str(args.data_root / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"),
    )

    def collate(batch):
        audio, labels = zip(*batch)
        audio = [np.asarray(a, dtype=np.float32) for a in audio]
        audio = [a.mean(axis=1) if a.ndim == 2 else a for a in audio]
        options = {"padding": True}
        if args.fixed_seconds:
            options = dict(padding="max_length", max_length=int(args.fixed_seconds * 16000),
                           truncation=True)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", **options)
        inputs["labels"] = torch.tensor([0 if label == "spoof" else 1 for label in labels])
        return inputs

    trainer = Trainer(model=model, args=TrainingArguments(
        output_dir="./logs/evaluation", per_device_eval_batch_size=args.batch_size,
        do_train=False, do_eval=True, report_to=[]), data_collator=collate)
    output = trainer.predict(dataset)
    scores = output.predictions[:, 1] - output.predictions[:, 0]
    value, threshold = eer(scores, output.label_ids)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w") as handle:
        for file, label, score in zip(dataset.file_paths, dataset.labels, scores):
            handle.write(f"{Path(file).stem} {label} {score}\n")
    print(f"EER: {value * 100:.4f}% (threshold {threshold:.6f})")


if __name__ == "__main__":
    main()
