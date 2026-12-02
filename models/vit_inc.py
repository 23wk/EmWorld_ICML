import torch
from torch import nn
from models.vit import _create_vision_transformer
import copy
import logging
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence
import timm
from torch.amp import autocast, GradScaler
from models.linears import SimpleLinear, CosineLinear, SplitCosineLinear
import torch.distributions as td

def get_vit_backbone(args):
    # 根据 backbone 选择 embed_dim 和 checkpoint 路径
    backbone = args["backbone"]
    if backbone == "vit_small_patch16_224":
        ckpt_path = "/home/yy/data/WK/Domain-Incremental/DUCT-main/checkpoints/S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_224.npz"
        model = _create_vision_transformer(backbone, pretrained=False, embed_dim=384, num_heads=6)
    elif backbone == "vit_base_patch16_224":
        ckpt_path = "/home/yy/data/WK/Domain-Incremental/DUCT-main/checkpoints/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz"
        model = _create_vision_transformer(backbone, pretrained=False, embed_dim=768, num_heads=12)

    elif backbone == "vit_small_patch16_224_in21k":
        ckpt_path = "/home/yy/data/WK/Domain-Incremental/DUCT-main/checkpoints/S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0.npz"
        model = _create_vision_transformer(backbone, pretrained=False, embed_dim=384, num_heads=6)
    elif backbone == "vit_base_patch16_224_in21k":
        ckpt_path = "/home/yy/data/WK/Domain-Incremental/DUCT-main/checkpoints/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz"
        model = _create_vision_transformer(backbone, pretrained=False, embed_dim=768, num_heads=12)

    elif backbone == "vit_small_patch16_224_dino":
        ckpt_path = "/home/yy/data/WK/Domain-Incremental/DUCT-main/checkpoints/dino_deitsmall16_pretrain.pth"
        model = _create_vision_transformer(backbone, pretrained=False, embed_dim=384, num_heads=6)
    elif backbone == "vit_base_patch16_224_dino":
        ckpt_path = "/home/yy/data/WK/Domain-Incremental/DUCT-main/checkpoints/dino_vitbase16_pretrain.pth"
        model = _create_vision_transformer(backbone, pretrained=False, embed_dim=768, num_heads=12)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    logging.info(f"Loading checkpoint for {backbone} from {ckpt_path}")

    # 根据文件类型加载权重
    if ckpt_path.endswith(".npz"):
        # ckpt = np.load(ckpt_path)
        # print("Patch embedding shape:", ckpt['embedding/kernel'].shape)
        model.load_pretrained(ckpt_path)  # 原 npz 加载方式
    elif ckpt_path.endswith(".pth"):
        state_dict = torch.load(ckpt_path, map_location='cpu')
        # DINO 的 state_dict 可能在 'student' 或 'model' 里
        if 'student' in state_dict:
            state_dict = state_dict['student']
        elif 'model' in state_dict:
            state_dict = state_dict['model']
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded DINO weights for {backbone}")
    else:
        raise ValueError(f"Unknown checkpoint format: {ckpt_path}")

    return model

    # return model

class IncViT(nn.Module):
    """
    Enable to learn incremental classifier heads.
    """

    def __init__(self, args: dict) -> None:
        super(IncViT, self).__init__()

        self.vit_backbone = get_vit_backbone(args)
        
        # 冻结 backbone
        self.freeze_backbone()
        self.fc = None

        if args["dataset"] == "mafw":
            self.class_num = 11
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "dfew":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "dfew_ferv39k":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "language":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "ferv39k":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "rafdb":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "ferv39kai":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "ferv39kdl":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "ferv39ksi":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "ferv39kwi":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "raer":
            self.class_num = 5
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "few_mafw":
            self.class_num = 11
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)  
        elif args["dataset"] == "few_dfew":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)      
        elif args["dataset"] == "few_ferv39kai":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)  
        elif args["dataset"] == "few_ferv39kdl":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)       
        elif args["dataset"] == "few_ferv39ksi":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        elif args["dataset"] == "few_ferv39kwi":
            self.class_num = 7
            self.fc = nn.Linear(args["embd_dim"], self.class_num, bias=True)
        else:
            raise ValueError('Unknown datasets: {}.'.format(args["dataset"]))

        self.numtask = 0

        self._device = args["device"][0]
    

    @property
    def feature_dim(self):
        return self.vit_backbone.out_dim

    def extract_vector(self, x):
        return self.vit_backbone(x)["features"]

    def forward(self, x):
        """
        :return:
        {
            'fmaps': [x_1, x_2, ..., x_n],
            'features': features
            'logits': logits  ### shape: (N, known_classes + new_classes)
        }
        """
        x = self.vit_backbone(x)
        out = {'logits': self.fc(x["features"])}
        out.update(x)

        return out

    def interface(self, image, selection):
        # todo: implement this
        pass

    def update_fc(self, nb_classes):
        """
        extension of FC layer -- add new nodes beneath the original FC layer
        NB: supposed to adopt `Xavier initialization` for new class nodes (w.r.t. LwF's paper)
        """
        self.numtask += 1
        fc = self.generate_fc(self.feature_dim, nb_classes)
        if self.fc is not None:
            nb_output = self.fc.out_features
            weight = copy.deepcopy(self.fc.weight.data)
            bias = copy.deepcopy(self.fc.bias.data)
            fc.weight.data[:nb_output] = weight
            fc.bias.data[:nb_output] = bias

        del self.fc
        self.fc = fc

    def generate_fc(self, in_dim, out_dim) -> nn.Module:
        fc = SimpleLinear(in_dim, out_dim)

        return fc

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self

    def un_freeze(self):
        for param in self.parameters():
            param.requires_grad = True
        self.train()

    def load_checkpoint(self, args):
        if args["init_cls"] == 50:
            pkl_name = "{}_{}_{}_B{}_Inc{}".format(
                args["dataset"],
                args["seed"],
                args["convnet_type"],
                0,
                args["init_cls"],
            )
            checkpoint_name = f"checkpoints/finetune_{pkl_name}_0.pkl"
        else:
            checkpoint_name = f"checkpoints/finetune_{args['csv_name']}_0.pkl"
        model_infos = torch.load(checkpoint_name)
        self.vit_backbone.load_state_dict(model_infos['convnet'])
        self.fc.load_state_dict(model_infos['fc'])
        test_acc = model_infos['test_acc']
        return test_acc
    
    def freeze_backbone(self):
        """
        Freeze all parameters in the backbone and unfreeze block + head.
        """
        for param in self.vit_backbone.parameters():
            param.requires_grad = False

        # 解冻最后一个 block 和 head
        # 解冻head
        self.unfreeze_blocks(1)

    def unfreeze_blocks(self, num_blocks=1):
        """
        解冻最后 `num_blocks` 个 blocks 和 head
        """
        num_total_blocks = len(self.vit_backbone.blocks)
        if num_blocks > 0:
            for i in range(num_total_blocks - num_blocks, num_total_blocks):
                for param in self.vit_backbone.blocks[i].parameters():
                    param.requires_grad = True
            # 解冻 head
            for param in self.vit_backbone.head.parameters():
                param.requires_grad = True
        else:
            # 解冻 head
            for param in self.vit_backbone.head.parameters():
                param.requires_grad = True

class IncViTCosine(IncViT):
    def __init__(self, args: dict, nb_proxy=1) -> None:
        super().__init__(args)
        self.nb_proxy = nb_proxy
        self.fc = None
        self.logit_norm = args.get("logit_norm", False)
        self.logit_ensemble = args.get("logit_ensemble", False)
        self.args = args

    def forward(self, x) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x = x.view(-1, C, H, W) 
        x = self.vit_backbone(x) 
        feats = x["features"].view(B, T, -1) 
        hidden_states = torch.mean(feats, dim=1) 

        logit_output_ori = self.fc(hidden_states)
        logit_output = logit_output_ori

        if self.logit_norm:
            logit_split = torch.split(logit_output_ori, self.class_num, dim=1)
            logit_softmax = [torch.nn.functional.softmax(logit, dim=1) for logit in logit_split]
            if self.logit_ensemble:
                logit_output = torch.sum(torch.stack(logit_softmax), dim=0)
            else:
                logit_output = torch.cat(logit_softmax, dim=1)
        out = {
            'logits-l': logit_output_ori,
            'logits': logit_output,
            'feature': hidden_states,
            'frame_feats': feats}

        return out

    def update_fc_split(self, nb_classes):
        fc = self.generate_fc(self.feature_dim, nb_classes)
        if self.fc is not None:
            if not hasattr(fc, "fc1"):
                fc.fc1.weight.data = self.fc.weight.data
                fc.sigma.data = self.fc.sigma.data
            else:
                # concatenate the embeddings of the original PTM and adapted PTM
                prev_out_features1 = self.fc.fc1.out_features
                fc.fc1.weight.data[:prev_out_features1] = self.fc.fc1.weight.data
                fc.fc1.weight.data[prev_out_features1:] = self.fc.fc2.weight.data
                fc.sigma.data = self.fc.sigma.data

        del self.fc
        self.fc = fc

    def generate_fc(self, in_dim, out_dim):
        if self.fc is None:
            fc = CosineLinear(in_dim, out_dim, self.nb_proxy, to_reduce=True)
        else:
            prev_out_features = self.fc.out_features // self.nb_proxy
            # prev_out_features = self.fc.out_features
            fc = SplitCosineLinear(
                in_dim, prev_out_features, out_dim - prev_out_features, self.nb_proxy
            )

        return fc

    def update_fc(self, nb_classes):
        if self.fc is None:
            self.fc = CosineLinear(self.feature_dim, nb_classes, self.nb_proxy, to_reduce=False)
        else:
            old_weight = copy.deepcopy(self.fc.weight.data)
            fc = CosineLinear(self.feature_dim, nb_classes, self.nb_proxy, to_reduce=False)
            fc.weight.data[:old_weight.shape[0]] = old_weight
            del self.fc
            self.fc = fc
