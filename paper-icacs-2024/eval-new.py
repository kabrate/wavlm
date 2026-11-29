import os
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
from transformers import Trainer, TrainingArguments
from dataset1 import ASVspoof2019Dataset, collate_fn
#from dataset_uniform import ASVspoof2019Dataset,collate_fn
from eer1 import eer
import torch
import numpy as np
from custom3 import CustomWav2Vec2ForSequenceClassification
# Specify the path to your dataset and pre-trained model

def eer_numpy(scores, labels, pos_label=1):
    y = np.array([1 if l == pos_label else 0 for l in labels], dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)

    # 候选阈值：所有 unique score（加上边界）
    thresholds = np.unique(s)
    thresholds = np.concatenate(([thresholds[0] - 1e-12], thresholds, [thresholds[-1] + 1e-12]))

    # 预测：score >= thr 判为 bonafide(1)
    eer_best, thr_best = 1.0, thresholds[0]
    for thr in thresholds:
        pred = (s >= thr).astype(np.int32)
        # FAR: spoof(0) 被判成 bonafide(1)
        far = np.mean((pred == 1) & (y == 0))
        # FRR: bonafide(1) 被判成 spoof(0)
        frr = np.mean((pred == 0) & (y == 1))
        if abs(far - frr) < abs(eer_best - (far + frr) / 2):
            eer_best = (far + frr) / 2
            thr_best = thr
    return eer_best, thr_best


model_save_path='./models/wavlm-custom-3'
asv2019_path = './data/ASVspoof2019/LA/'
model_path = './models/wavlm-custom-3'  # Path where the trained model is saved
model_path2='./models/wavlm-large-finetuned'
max_eval_samples = 2500  # Number of samples to evaluate

# Initialize the feature extractor and load the pre-trained model
processor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
#model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
model = CustomWav2Vec2ForSequenceClassification.from_pretrained(model_path)
# Load the evaluation dataset
eval_dataset = ASVspoof2019Dataset(
    os.path.join(asv2019_path, 'ASVspoof2019_LA_eval/flac/'),
    os.path.join(asv2019_path, 'ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt'),
    max_samples=None
)
SR = 16000
FIXED_SEC = 6
FIXED_LEN = SR * FIXED_SEC  # 96000 samples
def collate_fn_6s(batch, feature_extractor=processor, fixed_len=FIXED_LEN, sr=SR):
    audios, labels = zip(*batch)

    # 统一变成 1D float32（如果是多通道，做平均）
    audios = [np.asarray(a, dtype=np.float32) for a in audios]
    audios = [a.mean(axis=1) if a.ndim == 2 else a for a in audios]

    # 用 HF feature_extractor 直接做 “截断 + pad 到固定长度”
    inputs = feature_extractor(
        list(audios),
        sampling_rate=sr,
        return_tensors="pt",
        padding="max_length",
        max_length=fixed_len,
        truncation=True,
    )

    # label: spoof->0, bonafide->1（和你 dataset1 一致）
    labels = torch.tensor([0 if l == "spoof" else 1 for l in labels], dtype=torch.long)
    inputs["labels"] = labels
    return inputs
# Setup training arguments for evaluation
training_args = TrainingArguments(
    output_dir=model_save_path,  # Directory for saving evaluation logs
    per_device_eval_batch_size=1,  # Batch size for evaluation
    do_train=False,
    do_eval=True
)

# Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=eval_dataset,  # Evaluation dataset
    data_collator=collate_fn_6s
)

# # Evaluate the model
# evaluation_results = trainer.evaluate()

# # Print the evaluation results
# print("Evaluation Results:", evaluation_results)
output = trainer.predict(eval_dataset)
predictions = output.predictions
labels = output.label_ids

# Assuming the output is logits; convert to scores
# scores = np.exp(predictions) / np.sum(np.exp(predictions), axis=1, keepdims=True)
scores = predictions[:, 1] - predictions[:, 0]
# positive_class_scores = scores[:, 1]  # Assuming class 1 is the positive class

# file_path = os.path.join('scores_batch3.txt')

# data = np.genfromtxt(os.path.join(asv2019_path, 'ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt'), dtype='str', delimiter=' ')
# labels= data[:, -1].tolist()

# # 使用 with 语句打开文件，确保正确地关闭文件
# with open(file_path, 'w') as file:
#     # 遍历列表中的每个元素
#     for label, score in zip(labels, positive_class_scores):
#         # 将文件名和对应的分数写入文件，每个元素后跟一个换行符
#         file.write(f'{label} {score}\n')

# print("Scores have been saved to:", file_path)
# 计算 EER
eer_score, threshold = eer(scores, labels)
print("Equal Error Rate (EER): {:.2f}%".format(eer_score * 100))
eer_score, threshold = eer_numpy(scores, labels)
print("Equal Error Rate (EER): {:.2f}%".format(eer_score * 100))