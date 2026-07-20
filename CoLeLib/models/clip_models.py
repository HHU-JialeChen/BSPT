import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel
from CoLeLib.models.resnet import resnet18
from geomloss import SamplesLoss

import matplotlib.pyplot as plt
import numpy as np
import torchvision.transforms as T
import os
#############################################
### CLIP Text Encoder Parameter-Efficient ###
#############################################

class CLIPTextModelForPromptTuning(nn.Module):
    def __init__(self, model: object, deep_g: int, deep_replace_method: str = "replace"):
        '''
        CLIP Text Encoder for PE
        model: CLIP Text Encoder
        deep_g: number of layers to append prompts
        deep_replace_method: "replace", "accumulate", or "accumulate_same" prompts to every layer
        '''
        super().__init__()
        self.model = model
        self.d_model = 512
        self.deep_g = deep_g
        self.deep_replace_method = deep_replace_method

    def forward(self, 
            text_tokens: torch.Tensor, #n_classes,12
            attn_mask: torch.Tensor,   #n_classes,12
            g_prompt: torch.Tensor     #[n_classes,12,2,512]
        ):
        '''
        text_tokens: [n_classes, n_tokens]
        attn_mask: [n_classes, n_tokens]
        g_prompt: [n_classes, n_deep, n_prompts, d_model]
        '''
        
        bs = g_prompt.size(0)

        g_prompt = g_prompt.to(text_tokens.device)#[n_classes,12,2,512]
        
        x = self.model.embeddings.token_embedding(text_tokens) #[n_classes,12,512]
        g = g_prompt[:, 0]#[n_classes,2,512]
        L_g = g.size(1)#2

        x = torch.cat([x[:,0:1,:], g, x[:,1:,:]], dim=1)#[n_classes,0,512] + [n_classes,2,512] + [n_classes,1-11,512] = [n_classes,14,512]
        x = x + self.model.embeddings.position_embedding(torch.arange(x.size(1), device=attn_mask.device).unsqueeze(0))#[n_classes,14,512] + [1, 14, feature_dim]

        for i,l in enumerate(self.model.encoder.layers):
            if i > 0:
                if i < self.deep_g:#12
                    if self.deep_replace_method == "replace":
                        g = g_prompt[:, i] #[n_classes,2,512]
                    elif self.deep_replace_method == "accumulate":
                        previous_g_out = x[:,1:(L_g+1),:]
                        g = torch.cat([previous_g_out, g_prompt[:, i]], dim=1)
                    elif self.deep_replace_method == "accumulate_same":
                        g = torch.cat([g, g_prompt[:, i]], dim=1)
                    x = torch.cat([x[:,0:1,:], g, x[:,(L_g+1):,:]], dim=1)#[n_classes,14,512]
                    L_g = g.size(1)

            attn_mask_ = torch.cat([torch.ones(bs, L_g, device=attn_mask.device), attn_mask], dim=-1)#[n_classes,14,512] 
            res = x
            x = l.layer_norm1(x)

            q = l.self_attn.q_proj(x) * 0.125
            k = l.self_attn.k_proj(x)
            v = l.self_attn.v_proj(x)

            extended_attn_mask = (attn_mask_.unsqueeze(1).unsqueeze(1) == 0).float()
            extended_attn_mask[extended_attn_mask==1] = torch.finfo(x.dtype).min

            q = q.view(x.size(0), x.size(1), 8, -1).transpose(1,2)
            k = k.view(x.size(0), x.size(1), 8, -1).transpose(1,2)
            v = v.view(x.size(0), x.size(1), 8, -1).transpose(1,2)
            w = q @ k.transpose(-1,-2) 
            c_mask = self.model._build_causal_attention_mask(x.size(0), x.size(1), x.dtype).float().to(attn_mask.device)
            w = w + c_mask + extended_attn_mask
            w = w.softmax(dim=-1)
            v = (w @ v).transpose(1,2).contiguous().view(x.size(0), x.size(1), -1)
            x = l.self_attn.out_proj(v)
            x = res + x

            res = x
            x = l.layer_norm2(x)
            x = l.mlp(x)
            
            x = res + x

        x = self.model.final_layer_norm(x)         #[n_classes, 14, 512]

        index = text_tokens.argmax(dim=-1) + L_g   
        return x[torch.arange(x.size(0)), index]   #[n_classes, 512]
    
###############################################
### CLIP Vision Encoder Parameter-Efficient ###
###############################################
    
class CLIPVisionModelForPromptTuning(nn.Module):
    def __init__(self, 
            model: object, 
            deep_g: int, 
            deep_replace_method: str = "replace"
        ):
        '''
        CLIP Vision Encoder for PE
        model: CLIP Vision Encoder
        deep_g: number of layers to append prompts
        deep_replace_method: "replace", "accumulate", or "accumulate_same" prompts to every layer
        '''
        super().__init__()
        self.model = model
        self.d_model = 768
        self.deep_g = deep_g
        self.deep_replace_method = deep_replace_method

    def forward(self, 
            image: torch.Tensor, 
            g_prompt: torch.Tensor,
        ):
        '''
        image: [batch_size, 3, 224, 224]
        g_prompt: [batch_size, n_deep, n_prompts, d_model]#[n_classes,12,2,512]
        '''
        B = image.size(0)
        x = self.model.embeddings(image)
        HW = x.size(1)-1
        
        g = g_prompt[:, 0]

        x = torch.cat([x, g], dim=1)
        x = self.model.pre_layrnorm(x)
        L_g = g.size(1)
        
        for i,l in enumerate(self.model.encoder.layers):

            if i > 0:
                if i < self.deep_g:
                    if self.deep_replace_method == "replace":
                        g = g_prompt[:, i]
                    elif self.deep_replace_method == "accumulate":
                        previous_g_out = x[:,-L_g:,:]
                        g = torch.cat([previous_g_out, g_prompt[:, i]], dim=1)
                    elif self.deep_replace_method == "accumulate_same":
                        g = torch.cat([g, g_prompt[:, i]], dim=1)
                    x = torch.cat([x[:, :-L_g, :], g], dim=1)
                    L_g = g.size(1)

            res = x
            x = l.layer_norm1(x)

            q = l.self_attn.q_proj(x) * 0.125
            k = l.self_attn.k_proj(x)
            v = l.self_attn.v_proj(x)

            q = q.view(x.size(0), x.size(1), 12, -1).transpose(1,2)
            k = k.view(x.size(0), x.size(1), 12, -1).transpose(1,2)
            v = v.view(x.size(0), x.size(1), 12, -1).transpose(1,2)
            w = q @ k.transpose(-1,-2)
            w = w.softmax(dim=-1)
            
            v = (w @ v).transpose(1,2).contiguous().view(x.size(0), x.size(1), -1)
            x = l.self_attn.out_proj(v)
            x = res + x

            res = x
            x = l.layer_norm2(x)
            x = l.mlp(x)
            
            x = res + x
        
        pooled = self.model.post_layernorm(x[:, 0, :])
        return pooled
    
################################
### CLIP Parameter-Efficient ###
################################

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss
    ref: https://arxiv.org/abs/2004.11362
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):

        device = features.device
        batch_size = features.shape[0]

        sim = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )  # (2B, 2B)

        logits_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - logits_max.detach()

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -mean_log_prob_pos
        loss = loss.view(2, -1).mean() 
        return loss

class CLIPParameterEfficient(nn.Module):
    def __init__(self, 
            L_g: int = 2, 
            deep_g: int = 3, 
            text_deep_replace_method: str = "replace",
            vision_deep_replace_method: str = "replace",
            base_num = 60,
            novel_num = 5
        ):
        '''
        CLIP Parameter-Efficient
        L_g: number of g-prompts
        deep_g: number of layers to attach g-prompts
        deep_replace_method: "replace", "accumulate", or "accumulate_same" prompts to every layer
        '''
        super().__init__()
        self.clip_model = CLIPModel.from_pretrained("/home/user/cjl/local_clip_model")

        ### Text Encoder ###
        self.text_model = CLIPTextModelForPromptTuning(
            model = self.clip_model.text_model, 
            deep_g = deep_g, 
            deep_replace_method = text_deep_replace_method
        )

        ### Vision Encoder ###
        self.vision_model = CLIPVisionModelForPromptTuning(
            model = self.clip_model.vision_model, 
            deep_g = deep_g, 
            deep_replace_method = vision_deep_replace_method
        )

        self.image_proj = self.clip_model.visual_projection
        self.text_proj = self.clip_model.text_projection
        self.eval()
        for p in self.parameters():
            p.requires_grad = False
        
        self.prompt_proj = nn.Linear(self.text_model.d_model, self.vision_model.d_model)#[512,718]
        self.g_values = nn.Parameter(torch.zeros(deep_g, L_g, self.text_model.d_model))#[12,2,512]
        #self.g_values = nn.ParameterList([
        #    nn.Parameter(torch.zeros(deep_g, L_g, self.text_model.d_model))
        #    for _ in range(100)
        #])
        #with torch.no_grad():  
        #    for p in self.g_values:  
        #        nn.init.xavier_uniform_(p)
        
        self.v_values = nn.Parameter(torch.zeros(deep_g, L_g, self.vision_model.d_model))#[12,2,718]
        
        nn.init.xavier_uniform_(self.g_values.data)
        nn.init.xavier_uniform_(self.v_values.data)
        
        #resnet encoder
        #self.encoder = resnet18()
        #self.reprojeter = nn.Sequential(
        #    nn.Linear(512, 512),
        #    nn.BatchNorm1d(512),
            #nn.Dropout(0.2), 
            #nn.LeakyReLU(0.01),
        #)
        #self.sigmoid = nn.Sigmoid() 
        
        self.base_prototype = nn.Parameter(torch.randn(base_num, 512), requires_grad=True)
        self.new_prototype = nn.Parameter(torch.randn(novel_num, 512), requires_grad=True)
        self.feature_norm = nn.LayerNorm(512, elementwise_affine=False)
        #with torch.no_grad():
        #    self.base_prototype.data = F.normalize(self.base_prototype.data, dim=1)
        #    self.new_prototype.data  = F.normalize(self.new_prototype.data,  dim=1)
        
        self.L_g = L_g
        self.deep_g = deep_g
        #self.kl_div_loss = SamplesLoss(loss="sinkhorn", p=2, blur=.05)#nn.KLDivLoss(reduction='batchmean')
        self.supcon_fn = SupConLoss(temperature=0.07)
        
        self.base_num = base_num
        self.novel_num = novel_num
    
    def compute_d(self, f1, f2):
        t1 = f1.unsqueeze(1).expand(len(f1), len(f2), f1.shape[1])
        t2 = f2.unsqueeze(0).expand(len(f1), len(f2), f2.shape[1])
        d = (t1 - t2).pow(2).sum(2)
        return d
        
    def forward(
            self, 
            image: torch.Tensor, #image: [batch_size, 3, 224, 224]
            image2: torch.Tensor, #image: [batch_size, 3, 224, 224]
            label,
            text_tokens: torch.Tensor, #text_tokens: [n_classes, max_length]
            attn_mask: torch.Tensor,#attn_mask: [n_classes, max_length]
            stage,
            prototype_memory,
            device = "cuda"
        ):
        
        batch_size = image.shape[0]

        text_g_prompt = self.g_values.repeat(text_tokens.size(0), 1, 1, 1).to(device)#[n_classes,12,2,512]
        vision_g_prompt = self.v_values.repeat(batch_size, 1, 1, 1).to(device)
        
        text_out = self.text_model(text_tokens, attn_mask, text_g_prompt)
        img_out = self.vision_model(image, vision_g_prompt)
                 
        # Project to common dimensional space
        text_proj = self.text_proj(text_out)
        img_proj = self.image_proj(img_out)
        
        text_proj = self.feature_norm(text_proj)
        img_proj = self.feature_norm(img_proj)
        
        # Normalize
        text_embed = F.normalize(text_proj, dim=1)
        img_embed = F.normalize(img_proj, dim=1)
        
        
        sim = 100 * img_embed @ text_embed.T
        
        #############################################################################################
        if stage=="train":
            ##########################  CL
            img_out2 = self.vision_model(image2, vision_g_prompt)
            img_proj2 = self.image_proj(img_out2)
            img_proj2 = self.feature_norm(img_proj2)
            img_embed2 = F.normalize(img_proj2, dim=1)
            sim2 = 100 * img_embed2 @ text_embed.T
            
            img_all = torch.cat([img_embed, img_embed2], dim=0)  # (2B, D)
            labels_all = label.repeat(2)                        # (2B,)

            scl_loss = self.supcon_fn(img_all, labels_all)
            
            #####################################################
            if (prototype_memory.size(0)==0):
                #re_img_embed = self.reprojeter(img_embed.detach())
                cls_sim = 100 * img_embed @ self.base_prototype.T
                cls_sim_all = cls_sim 
                
                ###########   noise reput
                #noise = torch.randn_like(self.base_prototype) * 0.2
                #perturbed_old_prototypes = self.base_prototype * 0.8 + noise #[oldproto,512]
                #cls_sim_all = 100 * img_embed @ perturbed_old_prototypes.T                                         
                ##############
                
                ######  reg_loss       ##############################################           
                sim_mat = self.base_prototype @ self.base_prototype.T
                mask = torch.eye(sim_mat.size(0), device=sim_mat.device).bool()
                sim_mat.masked_fill_(mask, 0.0)
                reg_loss = torch.mean((sim_mat - 0.5 ) ** 2) 
                #######################################################################
                
                #noise_idx = torch.randint(0, 60, (60,), device=sim_mat.device)
                #noise = self.base_prototype[noise_idx]  # [60,512]
                #perturbed_old_prototypes = self.base_prototype * 0.8 + noise * 0.2  # [60,512]
                #logits_perturbed = 100 * perturbed_old_prototypes @ self.base_prototype.T                    
                #targets_perturbed = torch.arange(60, device=logits_perturbed.device, dtype=torch.long)  # 0..old_num-1
                #perturb_ce = F.cross_entropy(logits_perturbed, targets_perturbed)
                
                #perturb_ce = torch.tensor(0.0, device=sim_mat.device) 
                
                
                base_proto = self.base_prototype              # [60, 512]
                sim_perturbed = base_proto @ base_proto.T               # [60, 60]
                sim_perturbed.fill_diagonal_(-float('inf'))
                nearest_other = sim_perturbed.argmax(dim=1)             # [60]
                
                sim_scores = sim_perturbed[torch.arange(sim_perturbed.size(0)), nearest_other]
                dynamic_coeff = 0.03 + 0.07 * (1 - sim_scores)  # 0.03-0.10范围
                
                delta = F.normalize(base_proto[nearest_other] - base_proto, dim=1)  # [60, 512]
                perturbed = base_proto + dynamic_coeff.unsqueeze(1) * delta         # [60, 512]
                logits = 100 * perturbed @ base_proto.T       # [60, 60]
                perturb_ce = F.cross_entropy(logits, torch.arange(self.base_prototype.size(0), device=logits.device))
            else:  
                old_num = prototype_memory.size(0)
                mask = torch.full((batch_size, old_num), 20.0, device=device) #20   
                
                ###########   reput
                #noise = torch.randn_like(prototype_memory) * 0.2
                #perturbed_old_prototypes = prototype_memory * 0.8 + noise #[oldproto,512]
                #cls_perturbed = 100 * img_embed @ perturbed_old_prototypes.T                                         
                ##############
                #re_img_embed = self.reprojeter(img_embed.detach())
                cls_sim = 100 * img_embed @ self.new_prototype.T
                cls_sim = torch.cat((mask, cls_sim), dim=1)     
          
                
                ######  reg_loss       ##############################################
                #reg_loss = torch.tensor(0.0, device=device)            
                old_p, new_p = prototype_memory, self.new_prototype
                sim_mat = new_p @ old_p.T
                reg_loss = torch.mean((sim_mat - 0.5 ) ** 2) 
                #####################################################################
                
                #################################################
                #old_p, new_p = prototype_memory, self.new_prototype
                #if old_num-60>0:
                #    middle_poto = prototype_memory[60:,:]
                #    all_prototype = torch.cat((self.base_prototype, middle_poto, new_p), dim=0)
                #else:
                #    all_prototype = torch.cat((self.base_prototype, new_p), dim=0)
                all_prototype = torch.cat((old_p, new_p), dim=0)
                cls_sim_all = 100 * img_embed @ all_prototype.T
                ################################################
                
                ###########   reput
                #noise = torch.randn_like(prototype_memory[:60,:]) * 0.2
                #perturbed_old_prototypes = prototype_memory[:60,:] * 0.8 + noise #[oldproto,512]
                
                #noise_idx = torch.randint(0, 5, (60,), device=prototype_memory.device)
                #noise = self.new_prototype[noise_idx]  # [60,512]
                #perturbed_old_prototypes = prototype_memory[:60, :] * 0.8 + noise * 0.2  # [60,512]
                #logits_perturbed = 100 * perturbed_old_prototypes @ self.base_prototype.T                           
                #targets_perturbed = torch.arange(60, device=logits_perturbed.device, dtype=torch.long)  # 0..old_num-1
                #perturb_ce = F.cross_entropy(logits_perturbed, targets_perturbed)    
                
                #K=5
                #V=prototype_memory.size(0)
                #idx = torch.randint(0, 5, (K, V), device=prototype_memory.device)  # [K,V]
                #noise = self.new_prototype[idx]                                      # [K,60,512]
                #proto = prototype_memory.unsqueeze(0).expand(K, -1, -1)         # [K,60,512]
                #perturbed = proto * 0.8 + noise * 0.2                                # [K,60,512]
                #logits = 100 * perturbed.view(-1, 512) @ all_prototype.T       # [K*60, 60]
                #targets = torch.arange(V, device=logits.device).repeat(K)           # [K*60]
                #perturb_ce = F.cross_entropy(logits, targets)
                
                #V = prototype_memory.size(0)
                #similarity = prototype_memory @ self.new_prototype.T
                #_, nearest_new = similarity.max(dim=1)
                #noise = self.new_prototype[nearest_new]
                #perturbed = prototype_memory * 0.9 + noise * 0.1  # [V, 512]
                #logits = 100 * perturbed @ all_prototype.T  # [V, 总原型数]
                #targets = torch.arange(V, device=logits.device)  # [V]
                #perturb_ce = F.cross_entropy(logits, targets) 
                
                '''
                #V_base = prototype_memory.size(0)
                similarity_old = prototype_memory @ self.new_prototype.T
                _, nearest_new = similarity_old.max(dim=1)
                nearest_new_proto = self.new_prototype[nearest_new]
                delta_old = F.normalize(nearest_new_proto - prototype_memory, dim=1)  # [V, 512]
                perturbed_memory = prototype_memory + 0.05 * delta_old  # [V, 512]
                
                #V_new = self.new_prototype.size(0)
                similarity_new = self.new_prototype @ prototype_memory.T
                _, nearest_old = similarity_new.max(dim=1)
                nearest_old_proto = prototype_memory[nearest_old]
                delta_new = F.normalize(nearest_old_proto - self.new_prototype, dim=1)  # [V, 512]
                perturbed_new = self.new_prototype + 0.05 * delta_new  # [V, 512]
                
                perturbed = torch.cat([perturbed_memory, perturbed_new], dim=0)

                V = all_prototype.size(0)
                logits = 100 * perturbed @ all_prototype.T  
                targets = torch.arange(V, device=logits.device)  # [V]
                perturb_ce = F.cross_entropy(logits, targets)
                '''
                
                ###########################################
                similarity_old = prototype_memory @ self.new_prototype.T
                _, nearest_new = similarity_old.max(dim=1)
                nearest_new_proto = self.new_prototype[nearest_new]
                
                sim_scores_old = similarity_old[torch.arange(similarity_old.size(0)), nearest_new]
                dynamic_coeff_old = 0.03 + 0.07 * (1 - sim_scores_old)  # 0.03-0.10范围
                
                delta_old = F.normalize(nearest_new_proto - prototype_memory, dim=1)
                perturbed_memory = prototype_memory + dynamic_coeff_old.unsqueeze(1) * delta_old
                
                similarity_new = self.new_prototype @ prototype_memory.T
                _, nearest_old = similarity_new.max(dim=1)
                nearest_old_proto = prototype_memory[nearest_old]
                
                sim_scores_new = similarity_new[torch.arange(similarity_new.size(0)), nearest_old]
                dynamic_coeff_new = 0.03 + 0.07 * (1 - sim_scores_new)  # 0.03-0.10范围
                
                delta_new = F.normalize(nearest_old_proto - self.new_prototype, dim=1)
                perturbed_new = self.new_prototype + dynamic_coeff_new.unsqueeze(1) * delta_new
                
                perturbed = torch.cat([perturbed_memory, perturbed_new], dim=0)

                logits = 100 * perturbed @ all_prototype.T
                targets = torch.arange(perturbed.size(0), device=logits.device)
                perturb_ce = F.cross_entropy(logits, targets)
                
                ##############
                '''
                K = 5
                #proto = prototype_memory#[:60]  # [60, 512]
                proto = prototype_memory.unsqueeze(0).expand(K, -1, -1)  # [K, 60, 512]
                base_proto = prototype_memory#self.base_prototype  # [60, 512]
                sim_perturbed = base_proto @ base_proto.T  # [60, 60]
                sim_perturbed.fill_diagonal_(-float('inf'))
                nearest_other_class = sim_perturbed.argmax(dim=1)  # [60]
                direction_away = base_proto[nearest_other_class] - base_proto  # [60, 512]
                direction_toward = base_proto[:60] - proto.mean(0)  # [60, 512]
                epsilon = 0.05  #
                perturb_direction = F.normalize(direction_away[:60] + 0.3 * direction_toward, dim=1)  # [60, 512]
                perturb_direction = perturb_direction.unsqueeze(0).expand(K, -1, -1)  # [K, 60, 512]
                perturbed = proto + epsilon * perturb_direction  # [K, 60, 512]
                logits_perturbed = 100 * perturbed.view(-1, 512) @ self.base_prototype.T  # [K*60, 60]
                targets = torch.arange(prototype_memory.size(0), device=logits_perturbed.device).repeat(K)  # [K*60]
                perturb_ce = F.cross_entropy(logits_perturbed, targets)
                '''
                #####################################################################
            return sim,sim2,cls_sim,cls_sim_all,reg_loss+scl_loss+perturb_ce
        else:
            if prototype_memory.size(0) == 0:
                all_proto = self.base_prototype
            else:
                all_proto = torch.cat((prototype_memory, self.new_prototype), dim=0)    
                
            #elif prototype_memory.size(0) == 60:
            #    all_proto = torch.cat((self.base_prototype, self.new_prototype), dim=0)
            #else:
            #    middle_poto = prototype_memory[60:,:]
            #    all_proto = torch.cat((self.base_prototype, middle_poto, self.new_prototype), dim=0)
            #re_img_embed = self.reprojeter(img_embed.detach())
            cls_sim_all = 100 * img_embed @ all_proto.T
            
            #cls_sim = cls_sim_all + sim
            he = all_proto + text_embed
            cls_sim = 100 * img_embed @ he.T
            
            ##########################  CL
            #img_out2 = self.vision_model(image2, vision_g_prompt)
            #img_proj2 = self.image_proj(img_out2)
            #img_proj2 = self.feature_norm(img_proj2)
            #img_embed2 = F.normalize(img_proj2, dim=1)
            #sim2 = 100 * img_embed2 @ all_proto.T
            ################################################
            
            return sim,cls_sim,cls_sim_all   
        ############################################################################################## 
        
