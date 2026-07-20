import warnings
from typing import Optional, List

import math
import numpy as np
import json
import torch.nn.functional as F
import torch
from torch import nn
import random
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts

import os
from sklearn.manifold import TSNE
import matplotlib
# Use non-interactive backend so saving works on headless servers
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

# Hard-coded colors for up to 12 episodes (episode 0 = base)
EPISODE_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
    '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#393b79', '#637939'
]

from transformers import CLIPProcessor

from CoLeLib.training.templates import SupervisedTemplate
from CoLeLib.models import CLIPParameterEfficient

class CLIPPE(SupervisedTemplate):
    def __init__(self,
            seed: int,
            L_g: int, 
            deep_g: int, 
            text_deep_replace_method: str,
            vision_deep_replace_method: str,
            regularization_method: str = 'balance',
            manual_prompt: str = '[].',
            lr: float = 0.00325,
            gradient_accumulation_steps: int = 1,
            grad_clip_max_norm = None,
            train_mb_size_base_class = 4,
            train_epochs_base_class = 3,
            use_scheduler = True,
            train_mb_size: int = 4,
            eval_mb_size: int = 4,
            train_epochs: int = 5,
            device='cpu',
            evaluation_metrics: List[str] = ['acc', 'loss', 'forgetting','acc_cls',"acc_cls_all"],
            loggers: List[str] = ['interactive', 'json'],
            json_file_name: str = 'results.json',
            base_num: int=60,
            novel_num: int=5,
            result_dir: str="./"
    ):
        
        model = CLIPParameterEfficient(
            L_g = L_g, 
            deep_g = deep_g, 
            text_deep_replace_method = text_deep_replace_method,
            vision_deep_replace_method = vision_deep_replace_method,
            base_num = base_num,
            novel_num = novel_num
        )
            
        self.regularization_method = regularization_method

        self.lr = lr
        self.use_scheduler = use_scheduler
        self.train_mb_size_base_class = train_mb_size_base_class
        self.train_epochs_base_class = train_epochs_base_class
        self.result_dir = result_dir

        super().__init__(
            model=model,
            optimizer=None,
            criterion=nn.CrossEntropyLoss(),
            gradient_accumulation_steps=gradient_accumulation_steps,
            grad_clip_max_norm=grad_clip_max_norm,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            seed=seed,
            evaluation_metrics=evaluation_metrics,
            loggers=loggers,
            json_file_name=json_file_name,
        )
                
        self.actual_text_labels = None
        self.text_tokens = None
        self.attn_mask = None
        self.prototype_memory = []

        self.manual_prompt = manual_prompt
        self.prompt_labels = []
        self.prompt_labels = [self.manual_prompt.replace('[]', i) for i in self.prompt_labels]
        
        self.text_preprocess = CLIPProcessor.from_pretrained("/home/user/cjl/local_clip_model").tokenizer
        
        self.critern_cls = nn.BCELoss()
        
        self.base_num = base_num
        self.novel_num = novel_num
        
        

    def forward(self,stage="train"):
        #with open('model_layers.txt', 'w') as f:
        #    for name, param in self.model.named_parameters():
        #        f.write(f"Layer: {name}, requires_grad: {param.requires_grad}\n")
        #return logits,cls
        
        if(stage=="train"):
            #for name, param in self.model.named_parameters():
            #    if param.requires_grad:
            #        print("[Trainable]", name)
            logits,logits2,cls,cls_all,reg_loss = self.model(self.mb_x,self.mb_x2, self.mb_y,self.text_tokens, self.attn_mask, stage ,self.prototype_memory)
            return logits,logits2,cls,cls_all,reg_loss
        else:
            logits,cls,cls_all = self.model(self.mb_x,self.mb_x2, self.mb_y,self.text_tokens, self.attn_mask,stage ,self.prototype_memory)
            return logits,cls,cls_all

    def criterion(self,stage="train"):
        loss = self._criterion(self.mb_output, self.mb_y)
        loss_cls = self._criterion(self.mb_cls, self.mb_y)#self.critern_cls(self.mb_cls,self.mb_cls_y)
        if(stage=="train"):
            loss2 = self._criterion(self.mb_output2, self.mb_y)
            loss_cls_all = self._criterion(self.mb_cls_all, self.mb_y)#self.critern_cls(self.mb_cls,self.mb_cls_y)
            return loss+ loss2+5*loss_cls+5*loss_cls_all+self.reg_loss
        else:
            loss_cls_all = self._criterion(self.mb_cls_all, self.mb_y)#self.critern_cls(self.mb_cls,self.mb_cls_y)
            return loss+loss_cls+loss_cls_all

    def make_optimizer(self):
        
        g_params     = [p for n, p in self.model.named_parameters() if 'g_values'     in n and p.requires_grad]
        v_params     = [p for n, p in self.model.named_parameters() if 'v_values'     in n and p.requires_grad]
        base_proto   = [p for n, p in self.model.named_parameters() if 'base_prototype' in n and p.requires_grad]
        new_proto    = [p for n, p in self.model.named_parameters() if 'new_prototype' in n and p.requires_grad]
        #reprojeter    = [p for n, p in self.model.named_parameters() if 'reprojeter' in n and p.requires_grad]
        self.optimizer = torch.optim.SGD([
                {'params': g_params,     'lr': self.lr},   # g_values
                {'params': v_params,     'lr': self.lr},   # v_values
                {'params': base_proto,   'lr': self.lr},  # base_prototype *5
                {'params': new_proto,    'lr': self.lr},  # new_prototype *5
                #{'params': reprojeter,    'lr': self.lr*5}
            ],
            momentum=0.9,
            weight_decay=1e-5
        )
        
        #self.optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, self.model.parameters()),
        #                          lr=self.lr,
        #                          momentum=0.9,
        #                          weight_decay=1e-5)
        if self.use_scheduler:
            self.scheduler = CosineAnnealingWarmupRestarts(
                self.optimizer,
                first_cycle_steps=200,
                cycle_mult=1.0,
                max_lr=0.1, min_lr=0.001,
                warmup_steps=50, gamma=1.0
            )

    def model_adaptation(self, model=None):
        if model is None:
            model = self.model
        if self.is_training:
            if self.num_actual_experience > 1:
                model = super().model_adaptation(model)

        return model.to(self.device)

    def _after_forward(self):
        old_nclasses = sum(self.num_classes_per_exp[:self.num_actual_experience-1])
        self.mb_output[:, :old_nclasses] = -9999
        super()._after_forward()

    def _after_training_epoch(self):
        if self.use_scheduler:
            self.scheduler.step()
        super()._after_training_epoch()
     
    def _before_training_exp(self):   
        if self.num_actual_experience == 0:
            self.train_mb_size = self.train_mb_size_base_class
            self.train_epochs = self.train_epochs_base_class
        else:
            self.train_mb_size = 4
            self.train_epochs = 10
        
        if self.regularization_method == 'freeze':
            if self.num_actual_experience > 1:
                self.model.g_values.requires_grad = False
                self.model.prompt_proj.requires_grad = False
        
        super()._before_training_exp()
         
        #self.actual_text_labels = [self.experiences.text_label_mapping[i] for i in self.classes_per_exp[self.num_actual_experience-1]]
        self.actual_text_labels = [self.experiences.text_label_mapping[i] for i in self.classes_per_exp[self.num_actual_experience-1]]
        #self.prompt_labels += [
        #    random.choice(self.experiences.text_description_mapping[str(label)])
        #    for label in self.actual_text_labels
        #]
        
        self.prompt_labels += [
            f"a photo of {label}"
            for label in self.actual_text_labels
        ]
        #print(len(self.prompt_labels))
        
        #self.prompt_labels += [self.manual_prompt.replace('[]', i) for i in self.actual_text_labels]

        out_text_tokens = self.text_preprocess(self.prompt_labels, padding=True, return_tensors="pt")
        self.text_tokens = out_text_tokens["input_ids"]
        self.attn_mask = out_text_tokens["attention_mask"]
        
        self.text_tokens = self.text_tokens.to(self.device)
        self.attn_mask = self.attn_mask.to(self.device)

        if self.num_actual_experience == 1:
            with torch.no_grad(): 
                text_outputs = self.model.clip_model.text_model(input_ids=self.text_tokens, attention_mask=self.attn_mask)
                text_embeds = self.model.text_proj(text_outputs.pooler_output)
                text_embeds = F.normalize(text_embeds, dim=1)
            #self.model.base_prototype.data.copy_(text_embeds)
            rand = torch.randn(self.base_num, 512).to(self.device)
            self.model.base_prototype.data.copy_(rand * 0.5 + text_embeds * 0.5)
            self.prototype_memory = torch.tensor(self.prototype_memory).to(self.device)
        elif(self.num_actual_experience == 2):  
            self.prototype_memory=self.model.base_prototype.clone().detach()          
            with torch.no_grad(): 
                text_outputs = self.model.clip_model.text_model(input_ids=self.text_tokens[-self.novel_num:], attention_mask=self.attn_mask[-self.novel_num:])
                text_embeds = self.model.text_proj(text_outputs.pooler_output)
                text_embeds = F.normalize(text_embeds, dim=1)
            #self.model.new_prototype.data.copy_(text_embeds)
            rand = torch.randn(self.novel_num, 512).to(self.device)
            self.model.new_prototype.data.copy_(rand * 0.5 + text_embeds * 0.5)   
            #for i in range(self.prototype_memory.size(0)):
            #    self.model.g_values[i].requires_grad = False  
        else:
            #if self.prototype_memory.size(0)-60>0:
            #    self.prototype_memory = torch.cat((self.model.base_prototype.clone().detach(), self.prototype_memory[60:,:].clone().detach(),self.model.new_prototype.clone().detach()), dim=0)
            #else:
            #    self.prototype_memory = torch.cat((self.model.base_prototype.clone().detach(),self.model.new_prototype.clone().detach()), dim=0)
            self.prototype_memory = torch.cat((self.prototype_memory, self.model.new_prototype.clone().detach()), dim=0)
            with torch.no_grad(): 
                text_outputs = self.model.clip_model.text_model(input_ids=self.text_tokens[-self.novel_num:], attention_mask=self.attn_mask[-self.novel_num:])
                text_embeds = self.model.text_proj(text_outputs.pooler_output)
                text_embeds = F.normalize(text_embeds, dim=1)
            #self.model.new_prototype.data.copy_(text_embeds)
            rand = torch.randn(self.novel_num, 512).to(self.device)
            self.model.new_prototype.data.copy_(rand * 0.5 + text_embeds * 0.5)   
            #for i in range(self.prototype_memory.size(0)):
            #    self.model.g_values[i].requires_grad = False   
            #rand = torch.randn(5, 512).to(self.device)
            #rand_bn = F.normalize(rand)
            #with torch.no_grad():
            #    self.model.new_prototype.copy_(rand_bn)

        
                
        
    def _after_eval_exp(self):
        super()._after_eval_exp()
        '''
        try:
            proto_mem = self.prototype_memory
            if isinstance(proto_mem, list):
                if len(proto_mem) == 0:
                    proto_mem = torch.empty((0, self.model.base_prototype.size(1)))
                else:
                    proto_mem = torch.tensor(proto_mem, device=self.device)
            if isinstance(proto_mem, torch.Tensor):
                proto_mem_cpu = proto_mem.detach().cpu()
            else:
                proto_mem_cpu = torch.empty((0, self.model.base_prototype.size(1)))

            new_proto = self.model.new_prototype.detach().cpu()
            base_proto = self.model.base_prototype.detach().cpu()
        except Exception as e:
            print(f"skip t-SNE:{e}")
            return

        if proto_mem_cpu.numel() == 0:
            old_protos = base_proto
            old_label = 'base_prototype'
        else:
            old_protos = proto_mem_cpu
            old_label = 'memory_prototype'


        include_new = (int(self.num_actual_experience) >= 2)

        if include_new:
            all_protos = torch.cat([old_protos, new_proto], dim=0).numpy()
        else:
            all_protos = old_protos.numpy()

        try:
            # Only draw once per experience: when the eval index equals the latest trained experience
            try:
                if self.num_actual_experience_eval != self.num_actual_experience:
                    print(f"[tSNE] Skip draw: eval_idx={self.num_actual_experience_eval} != trained_idx={self.num_actual_experience}")
                    return
            except Exception:
                pass

            n_samples = all_protos.shape[0]
            perp = min(30, max(5, n_samples // 3))
            tsne = TSNE(n_components=2, perplexity=perp, random_state=getattr(self, 'seed', None))
            z = tsne.fit_transform(all_protos)
        except Exception as e:
            print(f"error:{e}")
            return

        try:
            fig, ax = plt.subplots(figsize=(8, 6))
            
            ax.set_xticks([])
            ax.set_yticks([])

            n_old = old_protos.size(0)
            n_new = new_proto.size(0) if include_new else 0

            try:
                base_num = int(self.base_num)
            except Exception:
                base_num = int(getattr(self.model, 'base_num', max(1, n_old)))

            try:
                novel_num = int(self.novel_num)
            except Exception:
                novel_num = int(getattr(self.model, 'novel_num', n_new))

            # assign episode ids to old prototypes (0 = base, 1.. = incremental episodes)
            old_eps = []
            for i in range(n_old):
                if i < base_num:
                    ep = 0
                else:
                    ep = 1 + ((i - base_num) // novel_num)
                old_eps.append(ep)

            current_ep = int(self.num_actual_experience) - 1
            if current_ep < 0:
                current_ep = 0

            eps_seen = sorted(set(old_eps + [current_ep]))

            # use hard-coded EPISODE_COLORS (clamped to 12)
            def ep_color(ep):
                return EPISODE_COLORS[ep % len(EPISODE_COLORS)]

            if n_old > 0:
                old_colors_np = np.array([ep_color(ep) for ep in old_eps])
                ax.scatter(z[:n_old, 0], z[:n_old, 1], c=old_colors_np, s=100, edgecolors='k')

            if include_new and n_new > 0:
                new_color = ep_color(current_ep)
                for i in range(n_new):
                    idx = n_old + i
                    ax.scatter(z[idx:idx+1, 0], z[idx:idx+1, 1], c=[new_color], s=100, marker='X', edgecolors='k')

            # compact legend: episode id -> color
            legend_handles = []
            legend_labels = []
            for ep in eps_seen:
                c = ep_color(ep)
                h = ax.scatter([], [], c=[c], s=80, marker='o', edgecolors='k')
                legend_handles.append(h)
                legend_labels.append(str(ep))
            ax.legend(legend_handles, legend_labels, title='episode', fontsize='small', bbox_to_anchor=(1.05, 1), loc='upper left')

            fname = os.path.join(self.result_dir , f'tsne_exp{self.num_actual_experience}_eval{self.num_actual_experience_eval}.png')
            fig.tight_layout()
            fig.savefig(fname, dpi=200)
            plt.close(fig)

            print(f't-SNE saved: {fname}')
        except Exception as e:
            print(f"error:{e}")    
        '''
        
            
        
         
        
        
    def _before_update(self):
        if self.num_actual_experience > 1:
            if self.regularization_method == 'balance':
                reg_lambda = self.num_classes_per_exp[self.num_actual_experience-1] / sum(self.num_classes_per_exp[:self.num_actual_experience])
                self.model.g_values.grad *= reg_lambda
                #for p in self.model.g_values:
                #    if p.grad is not None:
                #        p.grad *= reg_lambda
                self.model.v_values.grad *= reg_lambda
                #self.model.new_prototype.grad *= reg_lambda*10
                #self.model.prompt_proj.weight.grad *= reg_lambda
                #self.model.prompt_proj.bias.grad *= reg_lambda