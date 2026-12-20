"""Refiner R (design: Conv3D 3^3 C_in->16->16, Conv1^3 16->4, IN+LeakyReLU, last layer zero-init),
gates G (boundary / entropy / boundary+entropy / error-risk) and the full segmenter  Z_final = Z0 + G * R([X, q, U, G]).
Gates use ONLY predictions (never ground truth)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from .components import act, ComponentUnavailable
from .uncertainty import entropy_uncertainty, margin_uncertainty
from .labels import region_probs

GUIDANCE = {"M0": [], "M1": [0], "M2": [1], "M3": [2], "M4": [3], "M5": [0, 1], "M6": [2, 3], "M7": [1, 3], "M8": [0, 1, 2, 3]}
# channel order: t1=0, t1ce=1, t2=2, flair=3.  NOTE M6 = T2 + FLAIR (design file; the ChatGPT roadmap had T1ce+T2 by mistake).


class RefinerCNN(nn.Module):
    def __init__(self, c_in, width=16, n_classes=4):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(c_in, width, 3, padding=1, bias=False), nn.InstanceNorm3d(width, affine=True), act(),
                                 nn.Conv3d(width, width, 3, padding=1, bias=False), nn.InstanceNorm3d(width, affine=True), act(),
                                 nn.Conv3d(width, n_classes, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def predicted_boundary_band(probs, width_mm, spacing=(1.0, 1.0, 1.0)):
    """Union of ET/TC/WT boundary bands of the PREDICTED mask: voxels within `width_mm` (physical, EDT) of any predicted region surface.
    probs (B,4,D,H,W) torch -> (B,1,D,H,W) float {0,1}. Computed on CPU, no gradient."""
    pred = probs.argmax(1).cpu().numpy()
    out = np.zeros(pred.shape, dtype=np.float32)
    for b in range(pred.shape[0]):
        band = np.zeros(pred.shape[1:], dtype=bool)
        for lab in ((3,), (1, 3), (1, 2, 3)):
            m = np.isin(pred[b], lab)
            if m.any() and not m.all():
                # distance to the mask surface: inside -> edt(m) (>=1 at the first interior voxel), outside -> edt(~m)
                dist = np.where(m, ndi.distance_transform_edt(m, sampling=spacing) - 1.0, ndi.distance_transform_edt(~m, sampling=spacing))
                band |= dist <= width_mm
        out[b] = band
    return torch.from_numpy(out).unsqueeze(1).to(probs.device)


def topk_mask(score, frac, valid=None):
    """Hard top-k gate: keep the `frac` highest-score voxels per item (within `valid`). score (B,1,D,H,W)."""
    B = score.shape[0]; out = torch.zeros_like(score)
    for b in range(B):
        s = score[b].flatten().clone()
        if valid is not None:
            s[~(valid[b].flatten() > 0)] = -1.0
            n = int((valid[b] > 0).sum().item())
        else:
            n = s.numel()
        k = max(int(frac * n), 1)
        idx = torch.topk(s, k).indices
        flat = torch.zeros_like(s); flat[idx] = 1.0
        out[b] = flat.view_as(score[b])
    return out


class RefinedSegmenter(nn.Module):
    """backbone(+context) -> Z0 ; optional refiner.  The backbone ALWAYS receives all four modalities (design TN2.2).
    gate in {None,'none','boundary','entropy','boundary_entropy','error_risk'}; gate=None means no refiner (R0/R1)."""
    def __init__(self, backbone, fusion=None, gate=None, guidance="M8", band_mm=4.0, topk_frac=None, combine="max",
                 uncertainty_input="entropy", detach_gate=True, spacing=(1.0, 1.0, 1.0), width=16):
        super().__init__()
        self.backbone, self.fusion = backbone, fusion
        self.gate, self.guidance_idx = gate, GUIDANCE[guidance] if isinstance(guidance, str) else list(guidance)
        self.band_mm, self.topk_frac, self.combine, self.detach_gate = band_mm, topk_frac, combine, detach_gate
        self.uncertainty_input, self.spacing = uncertainty_input, spacing
        if gate is not None:
            from .components import ModalityFusion
            self.fusion = fusion if fusion is not None else ModalityFusion("F0")
            self.refiner = RefinerCNN(c_in=4 + 4 + 1 + 1, width=width)       # fused MRI(4) + q(4) + U(1) + G(1): fixed for all configs

    def _guided(self, x):
        keep = torch.zeros(1, x.shape[1], 1, 1, 1, device=x.device, dtype=x.dtype)
        keep[:, self.guidance_idx] = 1.0          # zeroing after normalisation (design): channel count never changes
        return x * keep

    def uncertainty_and_gate(self, probs, risk=None):
        B, _, D, H, W = probs.shape
        zeros = torch.zeros(B, 1, D, H, W, device=probs.device, dtype=probs.dtype)
        ones = torch.ones_like(zeros)
        if self.gate in (None, "none"):
            return zeros, ones                                    # R2: G=1, U=0
        ent = entropy_uncertainty(probs).unsqueeze(1)
        U = ent if self.uncertainty_input == "entropy" else margin_uncertainty(probs).unsqueeze(1)
        if self.gate == "boundary":
            return zeros, predicted_boundary_band(probs, self.band_mm, self.spacing)
        if self.gate == "entropy":
            G = topk_mask(ent, self.topk_frac) if self.topk_frac else ent
            return U, G
        if self.gate == "boundary_entropy":
            Gb = predicted_boundary_band(probs, self.band_mm, self.spacing)
            Gu = topk_mask(ent, self.topk_frac) if self.topk_frac else ent
            return U, (torch.maximum(Gb, Gu) if self.combine == "max" else Gb * Gu)
        if self.gate == "error_risk":
            if risk is None:
                raise ComponentUnavailable("R6 needs an OOF-trained error-risk map (U5); not available -> mark NOT_RUN")
            return risk, risk
        raise ValueError(self.gate)

    def forward(self, x, risk=None):
        z0 = self.backbone(x)
        if self.gate is None:
            return {"coarse": z0, "final": z0}
        q = F.softmax(z0.float(), 1).to(z0.dtype)
        with torch.no_grad():
            U, G = self.uncertainty_and_gate(q.detach(), risk)
        if self.detach_gate:
            G = G.detach()
        fused = self.fusion(self._guided(x))
        res = self.refiner(torch.cat([fused, q, U, G], 1))
        return {"coarse": z0, "final": z0 + G * res, "gate": G, "residual": res, "U": U}
