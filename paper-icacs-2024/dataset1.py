from torch.utils.data import Dataset, DataLoader
import torch
import glob
import os
import numpy as np
import soundfile as sf
from transformers import Wav2Vec2FeatureExtractor

class ASVspoof2019Dataset(Dataset):
    def __init__(self, root_dir, labels_dir,max_samples=None):
        #self.file_paths = glob.glob(os.path.join(root_dir, '*.pckl'))
        # Load the data from the text file
        data = np.genfromtxt(labels_dir, dtype='str', delimiter=' ')
        # Extract the last column which contains the labels
        labels = data[:, -1].tolist()
        files= data[:, 1].tolist()
        self.file_paths = [root_dir + file +'.flac' for file in files]
        self.labels = labels
        if max_samples:
            self.file_paths = self.file_paths[:max_samples]
            self.labels = self.labels[:max_samples]

    def __len__(self):
        return len(self.file_paths)
    def __getitem__(self, idx):
        audio, sample_rate = sf.read(self.file_paths[idx])
        label = self.labels[idx]
        return audio, label


def collate_fn(batch):
    audios, labels = zip(*batch)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base')
    inputs = feature_extractor(audios, return_tensors="pt", padding=True, sampling_rate=16000)

    # inputs现在是一个字典，包含了'input_values'和'attention_mask'
    input_values = inputs.input_values  # 特征值
    attention_mask = inputs.attention_mask  # 注意力掩码
    # Convert labels from 'bonafide'/'spoof' to 0/1 integers if they are not already integers
    labels = [0 if label == 'spoof' else 1 for label in labels]
    labels = torch.tensor(labels, dtype=torch.long)  # Ensure labels are torch.long for classification
    return {"input_values": input_values, "attention_mask": attention_mask,"labels": labels}



# traindata=ASVspoof2019Dataset('./data/ASVspoof2019/LA/ASVspoof2019_LA_train/flac/','./data/ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt')
# t=1