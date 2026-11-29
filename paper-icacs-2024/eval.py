import os
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
from transformers import Trainer, TrainingArguments
from dataset1 import ASVspoof2019Dataset, collate_fn
#from dataset_uniform import ASVspoof2019Dataset,collate_fn
from eer1 import eer
import numpy as np
from custom3 import CustomWav2Vec2ForSequenceClassification
# Specify the path to your dataset and pre-trained model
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

# Setup training arguments for evaluation
training_args = TrainingArguments(
    output_dir=model_save_path,  # Directory for saving evaluation logs
    per_device_eval_batch_size=2,  # Batch size for evaluation
    do_train=False,
    do_eval=True
)

# Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=eval_dataset,  # Evaluation dataset
    data_collator=collate_fn
)

# # Evaluate the model
# evaluation_results = trainer.evaluate()

# # Print the evaluation results
# print("Evaluation Results:", evaluation_results)
output = trainer.predict(eval_dataset)
predictions = output.predictions
labels = output.label_ids

# Assuming the output is logits; convert to scores
scores = np.exp(predictions) / np.sum(np.exp(predictions), axis=1, keepdims=True)
positive_class_scores = scores[:, 1]  # Assuming class 1 is the positive class

file_path = os.path.join('scores_batch3.txt')

data = np.genfromtxt(os.path.join(asv2019_path, 'ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt'), dtype='str', delimiter=' ')
labels= data[:, -1].tolist()

# 使用 with 语句打开文件，确保正确地关闭文件
with open(file_path, 'w') as file:
    # 遍历列表中的每个元素
    for label, score in zip(labels, positive_class_scores):
        # 将文件名和对应的分数写入文件，每个元素后跟一个换行符
        file.write(f'{label} {score}\n')

print("Scores have been saved to:", file_path)
# 计算 EER
eer_score, threshold = eer(positive_class_scores, labels)
print("Equal Error Rate (EER): {:.2f}%".format(eer_score * 100))