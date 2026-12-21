"""Architecture components: backbone registry (B1-B6), context modules (C0-C5), fusion (F0-F5)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComponentUnavailable(RuntimeError):
    """Raised when a component cannot run in the current environment. Notebooks must record it as NOT_RUN (never fake a result)."""


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def act():
    return nn.LeakyReLU(0.01, inplace=True)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        layers = [nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), act(),
                  nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), act()]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


# ============================================================ context modules (bottleneck, channel-preserving)
class C0Identity(nn.Identity):
    pass


class C1ResConv(nn.Module):
    def __init__(self, ch, n_blocks=1):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv3d(ch, ch, 3, padding=1, bias=False), nn.InstanceNorm3d(ch, affine=True), act(),
                                                   nn.Conv3d(ch, ch, 3, padding=1, bias=False), nn.InstanceNorm3d(ch, affine=True)) for _ in range(n_blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = F.leaky_relu(x + b(x), 0.01)
        return x


class C2LargeKernelDW(nn.Module):
    def __init__(self, ch, k=7):
        super().__init__()
        self.dw = nn.Conv3d(ch, ch, k, padding=k // 2, groups=ch, bias=False)
        self.norm = nn.InstanceNorm3d(ch, affine=True)
        self.pw = nn.Sequential(nn.Conv3d(ch, 2 * ch, 1), act(), nn.Conv3d(2 * ch, ch, 1))

    def forward(self, x):
        return x + self.pw(self.norm(self.dw(x)))


class C3Dilated(nn.Module):
    def __init__(self, ch, dilations=(1, 2, 4)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv3d(ch, ch, 3, padding=d, dilation=d, bias=False), nn.InstanceNorm3d(ch, affine=True), act()) for d in dilations])

    def forward(self, x):
        for c in self.convs:
            x = x + c(x)
        return x


class C4MHSA(nn.Module):
    def __init__(self, ch, heads=4, ffn_mult=2, max_tokens=4096):
        super().__init__()
        self.cpe = nn.Conv3d(ch, ch, 3, padding=1, groups=ch)      # conditional positional encoding
        self.n1, self.n2 = nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(ch, ffn_mult * ch), nn.GELU(), nn.Linear(ffn_mult * ch, ch))
        self.max_tokens = max_tokens

    def forward(self, x):
        x = x + self.cpe(x)
        B, C, D, H, W = x.shape
        if D * H * W > self.max_tokens:
            raise ComponentUnavailable(f"C4: {D*H*W} tokens > max_tokens={self.max_tokens}; use a smaller patch or deeper bottleneck")
        t = x.flatten(2).transpose(1, 2)
        h = self.n1(t); t = t + self.attn(h, h, h, need_weights=False)[0]
        t = t + self.ffn(self.n2(t))
        return t.transpose(1, 2).reshape(B, C, D, H, W)


class C5Mamba(nn.Module):
    def __init__(self, ch):
        super().__init__()
        try:
            from mamba_ssm import Mamba            # needs CUDA kernels; not available on every Kaggle image
        except Exception as e:
            raise ComponentUnavailable(f"C5 requires mamba_ssm with CUDA kernels: {e!r}")
        self.norm = nn.LayerNorm(ch); self.m = Mamba(d_model=ch)

    def forward(self, x):
        B, C, D, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        t = t + self.m(self.norm(t))
        return t.transpose(1, 2).reshape(B, C, D, H, W)


def build_context(kind, ch, **kw):
    k = kind.upper()
    if k == "C0": return C0Identity()
    if k == "C1": return C1ResConv(ch, kw.get("n_blocks", 1))
    if k == "C2": return C2LargeKernelDW(ch, kw.get("k", 7))
    if k == "C3": return C3Dilated(ch, kw.get("dilations", (1, 2, 4)))
    if k == "C4": return C4MHSA(ch, kw.get("heads", 4))
    if k == "C5": return C5Mamba(ch)
    raise ValueError(kind)


class C1Bottleneck(nn.Module):
    """Residual CNN context with 1x1 reduce -> 3x3x3 -> 1x1 expand (width `mid`). Used only to build parameter-matched CNN controls (A7)."""
    def __init__(self, ch, mid, n_blocks=1):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv3d(ch, mid, 1, bias=False), nn.InstanceNorm3d(mid, affine=True), act(),
                                                   nn.Conv3d(mid, mid, 3, padding=1, bias=False), nn.InstanceNorm3d(mid, affine=True), act(),
                                                   nn.Conv3d(mid, ch, 1, bias=False), nn.InstanceNorm3d(ch, affine=True)) for _ in range(n_blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = F.leaky_relu(x + b(x), 0.01)
        return x


def param_matched_cnn_context(ch, target_params, tol=0.05, max_blocks=8):
    """A7: residual CNN context whose #params is within `tol` of target (searches block count and bottleneck width)."""
    best, best_gap = None, None
    for n in range(1, max_blocks + 1):
        for mid in range(2, ch + 1, 2):
            m = C1Bottleneck(ch, mid, n); gap = abs(n_params(m) - target_params) / target_params
            if best_gap is None or gap < best_gap:
                best, best_gap = m, gap
        if best_gap <= tol:
            break
    if best_gap > tol:
        raise ComponentUnavailable(f"could not match {target_params} params within {tol:.0%} (best gap {best_gap:.1%})")
    return best


# ============================================================ backbones
class UNet3D(nn.Module):
    """B1. Plain 3D U-Net (InstanceNorm, LeakyReLU, strided-conv downsampling). Optional bottleneck context + dropout (needed for MC dropout)."""
    def __init__(self, in_ch=4, n_classes=4, base=16, depth=4, dropout=0.0, context=None):
        super().__init__()
        self.depth = depth
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([ConvBlock(in_ch if i == 0 else ch[i], ch[i]) for i in range(depth)])
        self.down = nn.ModuleList([nn.Conv3d(ch[i], ch[i + 1], 2, stride=2) for i in range(depth)])
        self.bott = ConvBlock(ch[depth], ch[depth], dropout=dropout)
        self.context = context if context is not None else nn.Identity()
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([ConvBlock(2 * ch[i], ch[i], dropout=dropout if i >= depth - 2 else 0.0) for i in range(depth)])
        self.head = nn.Conv3d(ch[0], n_classes, 1)
        self.bottleneck_channels = ch[depth]

    def forward(self, x):
        skips = []
        for e, d in zip(self.enc, self.down):
            x = e(x); skips.append(x); x = d(x)
        x = self.context(self.bott(x))
        for i in reversed(range(self.depth)):
            x = self.up[i](x)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.head(x)


def check_patch(patch, divisor=16):
    bad = [p for p in patch if p % divisor]
    if bad:
        raise ValueError(f"patch {patch} must be divisible by {divisor}")


BACKBONES = {
    "B1": {"name": "3D U-Net (own PyTorch)", "status": "implemented", "divisor": 16},
    "B2": {"name": "DynUNet (MONAI)", "status": "monai_wrapper", "divisor": 16},
    "B3": {"name": "SegResNet (MONAI)", "status": "monai_wrapper", "divisor": 8},
    "B4": {"name": "MedNeXt-S", "status": "external_repo_wrapper (MIC-DKFZ/MedNeXt)", "divisor": 16},
    "B5": {"name": "nnU-Net v2 3d_fullres", "status": "external_pipeline (own preprocessing/training); NOT implemented here", "divisor": None},
    "B6": {"name": "nnU-Net v2 ResEnc M", "status": "external_pipeline (own preprocessing/training); NOT implemented here", "divisor": None},
}


def bottleneck_channels(bid, base=16, depth=4):
    """So kenh bottleneck thuc te cua tung backbone (dung khi dung context o TN1.2)."""
    bid = bid.upper()
    if bid == "B1":
        return base * (2 ** depth)       # base=16, depth=4 -> 256
    if bid == "B3":
        return base * (2 ** 3)           # SegResNet mac dinh blocks_down=(1,2,2,4) -> 8 * init_filters = 128
    if bid == "B2":
        return 320                       # MONAI DynUNet mac dinh 5 stage: (32, 64, 128, 256, 320)
    if bid == "B4":
        return 512                       # MedNeXt-S mac dinh n_channels=32, 4 lan downsample -> 512 (kiem lai bang smoke test)
    raise ValueError(f"Chua ro bottleneck_channels cho {bid}")


def _attach_segresnet_context(net, context):
    """Gan context tai bottleneck (output cua down_layers[-1]) ma van giu nguyen state_dict goc cua SegResNet."""
    if context is None or isinstance(context, nn.Identity):
        return net
    if not hasattr(net, "down_layers") or len(net.down_layers) < 1:
        raise ComponentUnavailable("MONAI SegResNet khong co thuoc tinh down_layers de gan context hook")
    net.context = context

    def _ctx_hook(_module, _inp, out):
        return net.context(out)

    net._context_hook_handle = net.down_layers[-1].register_forward_hook(_ctx_hook)
    return net


def _import_create_mednext_v1():
    last_err = None
    for mod_path in (
        "nnunet_mednext",
        "nnunet_mednext.network_architecture.mednextv1.create_mednext_v1",
    ):
        try:
            mod = __import__(mod_path, fromlist=["create_mednext_v1"])
            if hasattr(mod, "create_mednext_v1"):
                return mod.create_mednext_v1
        except Exception as e:
            last_err = e
    raise ComponentUnavailable(
        f"Khong import duoc create_mednext_v1 tu MIC-DKFZ/MedNeXt ({last_err!r}). "
        "Cai bang: pip install -q --no-deps git+https://github.com/MIC-DKFZ/MedNeXt.git"
    )


def build_backbone(bid, in_ch=4, n_classes=4, context=None, **kw):
    bid = bid.upper()
    has_ctx = context is not None and not isinstance(context, nn.Identity)

    if bid == "B1":
        return UNet3D(in_ch, n_classes, base=kw.get("base", 16), depth=kw.get("depth", 4),
                      dropout=kw.get("dropout", 0.0), context=context)

    if bid in ("B2", "B3"):
        if bid == "B2" and has_ctx:
            raise ComponentUnavailable("context injection is only implemented for B1 and B3 (got B2)")
        try:
            from monai.networks.nets import DynUNet, SegResNet
        except Exception as e:
            raise ComponentUnavailable(f"MONAI import failed ({e!r}). Install a MONAI version compatible with the Kaggle PyTorch.")
        if bid == "B2":
            strides = [[1, 1, 1]] + [[2, 2, 2]] * 4
            return DynUNet(spatial_dims=3, in_channels=in_ch, out_channels=n_classes,
                           kernel_size=[[3, 3, 3]] * 5, strides=strides,
                           upsample_kernel_size=strides[1:], norm_name="instance",
                           deep_supervision=False, res_block=True)
        init_f = kw.get("init_filters", kw.get("base", 16))
        net = SegResNet(spatial_dims=3, init_filters=init_f, in_channels=in_ch,
                        out_channels=n_classes, dropout_prob=kw.get("dropout", 0.0), norm="instance")
        return _attach_segresnet_context(net, context)

    if bid == "B4":
        if has_ctx:
            raise ComponentUnavailable("context injection is only implemented for B1 and B3 (got B4); implement bottleneck hook for B4 before TN1.2 on it")
        create_mednext_v1 = _import_create_mednext_v1()
        try:
            return create_mednext_v1(
                num_input_channels=in_ch,
                num_classes=n_classes,
                model_id=kw.get("model_id", "S"),
                kernel_size=kw.get("kernel_size", 3),
                deep_supervision=False,
            )
        except Exception as e:
            raise ComponentUnavailable(f"B4 MedNeXt-S build failed: {e!r}")

    raise ComponentUnavailable(f"{bid}: {BACKBONES.get(bid, {}).get('status', 'unknown backbone')}")


# ============================================================ multimodal fusion at the refiner input (F0-F5)
class ModalityFusion(nn.Module):
    """Input (B,M,D,H,W) -> (B,out_ch,D,H,W).  out_ch is the same for every F so the refiner C_in stays fixed (design: keep R fixed)."""
    def __init__(self, kind="F0", n_mod=4, out_ch=4, stem_ch=8, heads=2, pool=4):
        super().__init__()
        self.kind, self.M, self.stem_ch, self.pool = kind.upper(), n_mod, stem_ch, pool
        if self.kind == "F0":
            assert out_ch == n_mod, "F0 passes the raw modalities through"
            return
        self.stem = nn.Sequential(nn.Conv3d(n_mod, n_mod * stem_ch, 3, padding=1, groups=n_mod, bias=False),
                                  nn.InstanceNorm3d(n_mod * stem_ch, affine=True), act())     # one stem per modality (grouped)
        if self.kind == "F1":
            self.proj = nn.Conv3d(n_mod * stem_ch, out_ch, 1)
        else:
            self.proj = nn.Conv3d(stem_ch, out_ch, 1)
        if self.kind == "F3":
            self.w = nn.Parameter(torch.zeros(n_mod))
        elif self.kind == "F4":
            self.gate = nn.Conv3d(n_mod * stem_ch, n_mod, 1)
        elif self.kind == "F5":
            self.attn = nn.MultiheadAttention(stem_ch, heads, batch_first=True)
            self.norm = nn.LayerNorm(stem_ch)
        elif self.kind not in ("F1", "F2"):
            raise ValueError(kind)

    def forward(self, x):
        if self.kind == "F0":
            return x
        B, M, D, H, W = x.shape
        s = self.stem(x).view(B, M, self.stem_ch, D, H, W)          # (B,M,c,D,H,W)
        if self.kind == "F1":
            return self.proj(s.reshape(B, M * self.stem_ch, D, H, W))
        if self.kind == "F2":
            return self.proj(s.mean(1))
        if self.kind == "F3":
            w = torch.softmax(self.w, 0).view(1, M, 1, 1, 1, 1)
            return self.proj((w * s).sum(1))
        if self.kind == "F4":
            g = torch.softmax(self.gate(s.reshape(B, M * self.stem_ch, D, H, W)), 1).unsqueeze(2)   # (B,M,1,D,H,W)
            return self.proj((g * s).sum(1))
        # F5: pooled-token cross-attention. Queries: pooled mean-over-modality tokens; keys/values: pooled tokens of all modalities.
        mean = s.mean(1)
        pt = F.adaptive_avg_pool3d(s.reshape(B * M, self.stem_ch, D, H, W), self.pool)          # (B*M,c,p,p,p)
        kv = pt.view(B, M, self.stem_ch, -1).permute(0, 1, 3, 2).reshape(B, M * self.pool ** 3, self.stem_ch)
        q = F.adaptive_avg_pool3d(mean, self.pool).flatten(2).transpose(1, 2)
        out = self.attn(self.norm(q), self.norm(kv), self.norm(kv), need_weights=False)[0]
        out = out.transpose(1, 2).reshape(B, self.stem_ch, self.pool, self.pool, self.pool)
        out = F.interpolate(out, size=(D, H, W), mode="trilinear", align_corners=False)
        return self.proj(mean + out)