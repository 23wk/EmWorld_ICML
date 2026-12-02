import logging
import numpy as np
import torch
from torch import nn
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import scipy.stats as stats
from statsmodels.tsa.stattools import acf
import copy
import ot
import matplotlib.pyplot as plt
from torch.amp import autocast, GradScaler
from methods.base import BaseLearner
from models.vit_inc import IncViTCosine
from utils.toolkit import state_dict_to_vector, vector_to_state_dict
from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights, Raft_Small_Weights
import cv2  # <<< 新增，用于计算光流

# --------------------------
# Flow Encoder
# --------------------------
class FlowEncoder(nn.Module):
    def __init__(self, flow_dim=2, feat_dim=768):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(flow_dim, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten()
        )
        self.fc_mean = nn.Linear(32, feat_dim)
        self.fc_logvar = nn.Linear(32, feat_dim)

    def forward(self, flow):  # flow: (B, T-1, 2, H, W)
        B, Tm1, C, H, W = flow.shape
        v_list, logvar_list = [], []

        for t in range(Tm1):
            x = self.encoder(flow[:, t])        # (B,32)
            v_list.append(self.fc_mean(x))     # (B,feat_dim)
            logvar_list.append(self.fc_logvar(x))  # (B,feat_dim)

        v = torch.stack(v_list, dim=1)        # (B,T-1,feat_dim)
        logvar = torch.stack(logvar_list, dim=1)  # (B,T-1,feat_dim)
        return v, logvar
        
class WFP_DUCT(BaseLearner):
    remove_keys = ['vit_backbone.head', 'fc.']

    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self._network = IncViTCosine(args)
        for name, param in self._network.vit_backbone.named_parameters():
            if "blocks.11" in name or "head" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        self.train_loader = None

        self.task_cl_inc = self.args['increment']
        self.epochs = args['epochs']
        self.lrate = args['lrate']
        self.lrate_decay = args['lrate_decay']
        self.weight_decay = args['weight_decay']
        self.batch_size = args['batch_size']
        self.bcb_lr_scale = args['bcb_lr_scale']

        self.model_init_state = copy.deepcopy(self._network.state_dict())
        self.model_init_vector = (state_dict_to_vector(self.model_init_state, 
                                    remove_keys=self.remove_keys).to(self._device))
        self.model_merged_vector = torch.zeros_like(self.model_init_vector).cpu()
        self.scaler = GradScaler(enabled=torch.cuda.is_available())

        self.domain_mu = {}     
        self.domain_var = {}     
        self.domain_sigma = args.get("domain_sigma", 0.1)
        self.obs_noise = args.get("domain_sigma", 0.1)
        self.lambda_domain = args.get("lambda_domain", 0.01)

        # RAFT 光流模块 (eval 模式)
        self.raft_model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).to(self._device)
        self.raft_model.eval()

        # FlowEncoder: 用于映射光流->特征速度
        self.flow_encoder = FlowEncoder(flow_dim=2, feat_dim=768).to(self._device)
        self.lambda_flow = args.get("lambda_flow", 0.0001)

    @torch.no_grad()
    def _compute_task_delta(self, data_manager):
        """Task-level δ: compute per-class domain mean"""
        self._network.eval()
        for class_id in range(self._known_classes, self._total_classes):
            class_data = data_manager.get_dataset([class_id], source='train', mode='train')
            class_loader = DataLoader(class_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
            all_feats = []
            for _, inputs, _ in class_loader:
                inputs = inputs.to(self._device)
                feats = self._network(inputs)["feature"]
                feats = F.normalize(feats, p=2, dim=1)  # normalize for stable L2
                all_feats.append(feats)
            all_feats = torch.cat(all_feats, dim=0)
            class_mean = all_feats.mean(dim=0)
            class_mean = F.normalize(class_mean, p=2, dim=0)  # normalize δ

            # Kalman-style Bayesian update
            if class_id not in self.domain_mu:
                mu_prev = class_mean.detach()
                var_prev = torch.ones_like(class_mean) * self.domain_sigma
            else:
                mu_prev = self.domain_mu[class_id]
                var_prev = self.domain_var[class_id]

            K = var_prev / (var_prev + self.domain_sigma)
            mu_new = mu_prev + K * (class_mean - mu_prev)
            var_new = (1 - K) * var_prev

            self.domain_mu[class_id] = mu_new.detach()
            self.domain_var[class_id] = var_new.detach()

    def _pinn_class_level_loss(self, feats, targets):
        """
        Posterior-weighted PINN loss:
        Mahalanobis distance between batch mean and Bayesian posterior mean.
        """
        feats = F.normalize(feats, p=2, dim=1)
        valid = (targets != -100)
        feats = feats[valid]
        targets = targets[valid]

        loss, count = 0.0, 0
        for c in torch.unique(targets):
            c = c.item()
            if c not in self.domain_mu:
                continue

            idx = (targets == c).nonzero(as_tuple=True)[0]
            n_c = len(idx)
            if n_c < 2:
                continue

            feats_c = feats[idx]
            batch_mean = feats_c.mean(dim=0)

            mu = self.domain_mu[c].to(self._device)
            var = self.domain_var[c].to(self._device)

            inv_var = 1.0 / (var + 1e-6)  
            diff = batch_mean - mu
            loss += torch.sum(diff * inv_var * diff)
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=self._device)

        return loss / count
    
    def _flow_consistency_loss(self, feats, flows):
        """
        frame_feats: (B,T,D)
        flows: (B,T-1,2,H,W)
        flow_encoder: 输出 (v, logvar)
        """
        z_t = feats[:,1:]       # (B,T-1,D)
        z_prev = feats[:,:-1]   # (B,T-1,D)
        dz = z_t - z_prev             # feature velocity
        v, logvar = self.flow_encoder(flows)   # predicted velocity from flow
        
        # NLL loss
        var = F.softplus(logvar).clamp(min=1e-2, max=1.0)
        inv_var = 1.0 / var

        nll = (dz - v).pow(2) * inv_var + torch.log(var)
        uncertainty_weight = torch.exp(-var.mean(dim=-1, keepdim=True))  # 高不确定性 → 低权重
        flow_loss = (nll * uncertainty_weight).mean()
        return flow_loss
    
    def after_task(self):
        self._known_classes = self._total_classes
        
    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        self._network.update_fc(self._total_classes)
        self._network.to(self._device)

        self._network.load_state_dict(self.model_init_state, strict=False)
        self._compute_task_delta(data_manager)
        self._compute_class_mean(data_manager)

        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),source="train", mode="train")
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,num_workers=self.num_workers)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False,num_workers=self.num_workers)

        self._train(self.train_loader, self.test_loader, mode='train')
        self._stage1_merge_backbone(data_manager)
        self._train(self.train_loader, self.test_loader, mode='retrain')
        self._stage2_transport_classifier()

    def _train(self, train_loader, test_loader, mode='train'):
        assert mode in ['train', 'retrain']

        base_params = self._network.vit_backbone.parameters()

        base_fc_params = [p for p in self._network.fc.parameters() if p.requires_grad]
        head_scale = 1.

        bcb_lr = self.lrate * self.bcb_lr_scale
        if self.args.get('lr_last', False) and self._cur_task == self.args['total_sessions'] - 1:
            bcb_lr = self.args["lr_last"]
            logging.info('Last session lr: {}'.format(bcb_lr))

        base_params = {'params': base_params, 'lr': bcb_lr,'weight_decay': self.weight_decay}
        base_fc_params = {'params': base_fc_params, 'lr': self.lrate * head_scale,'weight_decay': self.weight_decay}

        if mode == 'retrain':
            network_params = [base_fc_params]
            lrate = self.args['lr_re'] if self.args.get('lr_re', False) else self.lrate
            epochs = self.args['epc_re'] if self.args.get('epc_re', False) else 5
        else:
            network_params = [base_params, base_fc_params]
            lrate = self.lrate
            epochs = self.epochs
            if not self._cur_task:
                epochs = self.args['epc_init'] if self.args.get('epc_init', False) else epochs
                logging.info('Initial epochs: {}'.format(epochs))

        optimizer = optim.AdamW(network_params, lr=lrate, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        warmup_epochs = max(1, int(epochs * 0.3)) if self._cur_task > 0 else 0

        for epoch in range(1, epochs + 1):
            self._network.train()
            self.flow_encoder.train()
            losses = 0.
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                
                # ==== RAFT 光流计算 ====
                flows = []
                T = inputs.shape[1]
                with torch.no_grad():
                    for t in range(T-1):
                        img1 = inputs[:,t]
                        img2 = inputs[:,t+1]
                        list_of_flows = self.raft_model(img1, img2)
                        flow = list_of_flows[-1] 
                        flows.append(flow)
                flows = torch.stack(flows, dim=1)  # (B,T-1,2,H,W)

                optimizer.zero_grad()
                device_type = "cuda" if torch.cuda.is_available() else "cpu"
                with autocast(device_type=device_type, enabled=torch.cuda.is_available()):
                    out_dict = self._network(inputs)
                    logits = out_dict["logits-l"]
                    global_feats = out_dict["feature"]  # 新增：与_compute_task_delta一致
                    frame_feats = out_dict["frame_feats"]  # 保留用于flow loss
                    cur_targets = torch.where(targets - self._known_classes >= 0, targets - self._known_classes, -100)

                    if self.args.get('cls_fixed', False) and self.args['cls_fixed']:
                        cls_loss = F.cross_entropy(logits, cur_targets)
                    else:
                        cls_loss = F.cross_entropy(logits[:, self._known_classes:], cur_targets)
                    
                    # ===== warmup scaling =====
                    scale = 1.0
                    if self._cur_task > 0:
                        scale = min(1.0, epoch / warmup_epochs)

                    pin_loss = self._pinn_class_level_loss(global_feats, cur_targets)
                    flow_loss = self._flow_consistency_loss(frame_feats, flows)
                    loss = cls_loss + scale * (self.lambda_domain * pin_loss + self.lambda_flow * flow_loss)
                    # print(f"cls_loss: {cls_loss.item():.3f}, pinn_loss: {pin_loss.item():.3f}, flow_loss: {flow_loss.item():.3f}")

                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()

                losses += loss.item()

            scheduler.step()
            if epoch % 5 == 0:
                train_acc = self._compute_accuracy_domain(self._network, train_loader)
                test_acc = self._compute_accuracy_domain(self._network, test_loader)
                info = 'Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.3f}, Test_accy {:.3f}'.format(
                    self._cur_task, epoch, epochs, losses / len(train_loader), train_acc, test_acc)
            else:
                info = 'Task {}, Epoch {}/{} => Loss {:.3f}'.format(
                    self._cur_task, epoch, epochs, losses / len(train_loader))
            logging.info(info)

        if mode == 'retrain':
            test_acc = self._compute_accuracy_domain(self._network, self.test_loader)
            logging.info('Test accuracy of model after retraining: {}'.format(test_acc))

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    @torch.no_grad()
    def _stage1_merge_backbone(self, data_manager):

        vector_model_updated = state_dict_to_vector(self._network.state_dict(), remove_keys=self.remove_keys)
        vector_model_updated = vector_model_updated.to(self._device)
        vector_model_inc = (vector_model_updated - self.model_init_vector).detach()

        merge_scalar = 0.99
        if self.args.get('merge_scalar', False):
            merge_scalar = self.args['merge_scalar']

        cl_means_updated = self._cal_means_cur(data_manager)
        re_scalar = self._calculate_adjust_ratio(cl_means_updated)

        self.model_merged_vector += vector_model_inc.cpu().squeeze() * merge_scalar * re_scalar

        if self.args.get('continual_merge', False) and self.args['continual_merge']:
            self.model_init_vector = vector_model_inc.squeeze() * merge_scalar + self.model_init_vector
            self._network.load_state_dict(
                vector_to_state_dict(self.model_init_vector.to(self._device), self._network.state_dict(),
                                     remove_keys=self.remove_keys), strict=False)

        del vector_model_updated, vector_model_inc

        if self.args.get('continual_merge', False) and self.args['continual_merge']:
            pass
        else:
            self._network.load_state_dict(
                vector_to_state_dict(self.model_merged_vector.to(self._device) + self.model_init_vector,
                                     self._network.state_dict(),
                                     remove_keys=self.remove_keys), strict=False)

        test_acc = self._compute_accuracy_domain(self._network, self.test_loader)
        logging.info('Test accuracy of model after backbone merge: {}'.format(test_acc))

    @torch.no_grad()
    def _stage2_transport_classifier(self):
        def _get_task_range(task_id):
            task_start = task_id * self.task_cl_inc
            task_end = (task_id + 1) * self.task_cl_inc
            return task_start, task_end

        if not self._cur_task:
            return

        self._network.eval()

        cur_range_start, cur_range_end = _get_task_range(self._cur_task)
        cur_head_weight = self._network.fc.weight[cur_range_start:cur_range_end]
        cur_cl_means = torch.tensor(self._class_means[cur_range_start:cur_range_end]).to(self._device)

        for old_task_id in range(self._cur_task):
            old_range_start, old_range_end = _get_task_range(old_task_id)
            old_head_weight = self._network.fc.weight[old_range_start:old_range_end]
            old_cl_means = torch.tensor(self._class_means[old_range_start:old_range_end]).to(self._device)

            cost_matrix = torch.cdist(cur_cl_means, old_cl_means, p=2)
            prob_source = torch.ones(self.task_cl_inc).to(self._device) / self.task_cl_inc * 1.0
            prob_target = torch.ones(self.task_cl_inc).to(self._device) / self.task_cl_inc * 1.0
            reg = self.args["ot_reg"] if self.args.get("ot_reg", False) else 0.02
            T_matrix = ot.sinkhorn(prob_source, prob_target, cost_matrix, reg)  # @return: torch.DoubleTensor

            old_head_weight_transported = torch.matmul(T_matrix.T, cur_head_weight.to(torch.double)).to(torch.float32)
            ot_cost = np.multiply(T_matrix.cpu().numpy(), cost_matrix.cpu().numpy())
            ot_cost = ot_cost.sum()
            merge_ratio = self.args['head_merge_ratio'] if self.args.get('head_merge_ratio', False) else 0.5

            old_head_weight_updated = (1 - merge_ratio) * old_head_weight + merge_ratio * old_head_weight_transported
            self._network.fc.weight[old_range_start:old_range_end] = old_head_weight_updated

        test_acc = self._compute_accuracy_domain(self._network, self.test_loader)
        logging.info('Test accuracy of model after classifier transport: {}'.format(test_acc))

    def _cal_means_cur(self, data_manager):
        class_means = []
        for class_id in range(self._known_classes, self._total_classes):
            class_data = data_manager.get_dataset([class_id], source='train', mode='train')
            class_loader = DataLoader(class_data, batch_size=self.batch_size, shuffle=False,
                                      num_workers=self.num_workers)
            vectors, _ = self._extract_vectors(class_loader)
            class_mean = np.mean(vectors, axis=0)
            class_means.append(class_mean)

        class_means = np.array(class_means)

        return class_means

    def _calculate_adjust_ratio(self, cur_cl_means_updated):
        """
        Calculate the average cosine similarity between `cur_cl_means` and `cur_cl_means_updated`.
        """
        cur_cl_means = self._class_means[self._known_classes:self._total_classes]

        cos_sim = nn.CosineSimilarity(dim=0)
        cos_sim_list = []
        for i in range(len(cur_cl_means)):
            cos_sim_list.append(cos_sim(torch.tensor(cur_cl_means[i]), torch.tensor(cur_cl_means_updated[i])))

        avg_sim = np.mean(cos_sim_list)

        return avg_sim
    
