# Inference-only assembly of Meta VGGT; see ../LICENSE.txt.
import torch.nn as nn
from .aggregator import Aggregator
from ..heads.camera_head import CameraHead
from ..heads.dpt_head import DPTHead
class VGGT(nn.Module):
    def __init__(self, enable_track=False):
        super().__init__()
        if enable_track: raise ValueError("Tracking is not part of TwinRecon inference")
        self.aggregator = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        self.camera_head = CameraHead(dim_in=2048)
        self.point_head = DPTHead(dim_in=2048, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.depth_head = DPTHead(dim_in=2048, output_dim=2, activation="exp", conf_activation="expp1")
        self.track_head = None
