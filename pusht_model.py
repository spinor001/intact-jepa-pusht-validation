"""Build the upstream PushT model and normalize a pair of RGB frames."""
from pathlib import Path
import sys
import torch
from torch import nn
from transformers import ViTConfig, ViTModel
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "INTACT-JEPA"))
import jepa, module

def build(cls, device):
    # stable_pretraining 0.1.7 vit_hf(size='tiny'), config/train/model/intact.yaml
    cfg = ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                    intermediate_size=768, patch_size=14, image_size=224)
    def proj():
        return module.MLP(192, 2048, 192, nn.BatchNorm1d)
    m = cls(encoder=ViTModel(cfg, add_pooling_layer=False, use_mask_token=False),
            projector=proj(), pred_proj=proj(), action_encoder=module.Embedder(10),
            predictor=module.ARPredictor(num_frames=3, depth=6, heads=16, mlp_dim=2048,
                                         input_dim=192, hidden_dim=192, dropout=0.1),
            intent_actor=module.IntentActionActor(embed_dim=192, action_emb_dim=192, action_dim=10))
    path = ROOT / 'checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt'
    m.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
    return m.eval().to(device)

def prepare(pair, device):
    assert pair.shape == (2,224,224,3)
    frames = torch.from_numpy(pair).to(device).permute(0,3,1,2)/255.
    mean = frames.new_tensor([.485,.456,.406])[:,None,None]
    std = frames.new_tensor([.229,.224,.225])[:,None,None]
    return (frames-mean)/std
