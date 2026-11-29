from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector, WavLMModel,Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
from transformers import TrainingArguments
from transformers import Trainer
from dataset1 import ASVspoof2019Dataset,collate_fn
#from dataset_uniform import ASVspoof2019Dataset,collate_fn
from transformers import EarlyStoppingCallback
import os
from custom3 import CustomWav2Vec2ForSequenceClassification
#from transformers import DataCollatorWithPadding

asv2019_path='./data/ASVspoof2019/LA/'
max_train_samples = 10000  # e.g., train on 1000 samples
max_eval_samples = 2500    # e.g., evaluate on 200 samples

processor =Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base')
model = CustomWav2Vec2ForSequenceClassification.from_pretrained('microsoft/wavlm-base')
#for param in model.wav2vec2.parameters():    #freeze wavlm part
    #param.requires_grad = False
    
train_dataset = ASVspoof2019Dataset(os.path.join(asv2019_path,'ASVspoof2019_LA_train/flac/') , os.path.join(asv2019_path,'ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt'),max_samples=None)

eval_dataset=ASVspoof2019Dataset(os.path.join(asv2019_path,'ASVspoof2019_LA_dev/flac/'),os.path.join(asv2019_path,'ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt'),max_samples=None)

training_args = TrainingArguments(
    output_dir="./models/wavlm-custom-process-5",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=32,
    num_train_epochs=15,
    save_steps=1000,
    eval_strategy="steps",
    eval_steps=1000,
    logging_dir='./logs',
    logging_steps=100,
    gradient_accumulation_steps=4,
    # fp16=True,
    learning_rate=1e-5,
    max_grad_norm=1.0,
    load_best_model_at_end=True,
    metric_for_best_model="loss",
    greater_is_better=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,  # training dataset
    eval_dataset=eval_dataset,    # evaluation dataset
    data_collator=collate_fn,
    # callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

trainer.train()
trainer.evaluate()
model.save_pretrained("./models/wavlm-custom-5")
processor.save_pretrained("./models/wavlm-custom-5")


