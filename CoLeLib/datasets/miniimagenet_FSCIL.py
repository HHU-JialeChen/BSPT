import os

from torchvision import transforms as T
from torch.utils.data import Dataset

import numpy as np
import pandas as pd
from PIL import Image
import pickle
import json
import copy
from transformers import CLIPProcessor

class PKLDatasetTrain(Dataset):
    def __init__(self, data, transforms):
        super().__init__()
        self.x = data['images']
        self.y = data['labels']
        
        clip_proc = CLIPProcessor.from_pretrained(
            "/home/user/cjl/local_clip_model"
        ).feature_extractor
        mean = clip_proc.image_mean
        std  = clip_proc.image_std

        self.transform = T.Compose([
            T.RandomResizedCrop(224, scale=(0.9, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            #T.ColorJitter(0.4, 0.4, 0.4, 0.1),
            T.ToTensor(),
            T.Normalize(mean, std)
        ])

        self.transform2 = copy.deepcopy(self.transform)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = Image.open(self.x[idx]).convert('RGB')
        x1 = self.transform(img)
        x2 = self.transform2(img)
        #x = self.transforms(img, return_tensors="pt").pixel_values[0]
        y = self.y[idx]

        return x1, y,x2

class PKLDataset(Dataset):
    def __init__(self, data, transforms,code):
        super().__init__()
        self.x = data['images']
        self.y = data['labels']
        self.transforms = transforms
        self.code = code


    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = Image.open(self.x[idx]).convert('RGB')
        x = self.transforms(img, return_tensors="pt").pixel_values[0]
        y = self.y[idx]
        cls_y = self.code[y]

        return x, y, cls_y

class MiniImageNetFSCIL:
    def __init__(self, transforms, root="/data/cjl_data/CIL/miniimagenet/miniimagenet/"): 
        n_exps = 8
        self.num_classes_per_exp = [60] + [5]*n_exps
        self.classes_per_exp = [[i for i in range(60)]] + list(np.split(np.arange(60,100), n_exps))
        
        self.text_label_mapping = {v:k for k,v in pd.read_pickle(os.path.join(root, 'class_to_id.pkl')).items()}
        
        with open(os.path.join('./CoLeLib/datasets/miniimagent_description.json'), 'r') as f:
            self.text_description_mapping = json.load(f)

        self.train_stream = [PKLDatasetTrain(pd.read_pickle(os.path.join(root, "base_class.pkl"))['train'], transforms)]
        self.eval_stream = [PKLDatasetTrain(pd.read_pickle(os.path.join(root, "base_class.pkl"))['test'], transforms)]
        for i in range(n_exps):
            data = pd.read_pickle(os.path.join(root, f"exp{i}.pkl"))
            train_data = data["train"]
            test_data = data["test"]
            self.train_stream.append(PKLDatasetTrain(train_data, transforms))
            self.eval_stream.append(PKLDatasetTrain(test_data, transforms))