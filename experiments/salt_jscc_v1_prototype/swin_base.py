"""BASE: the ready-trained SwinJSCC (arXiv 2308.09361, authors' weights) sends the whole picture.

In the real SALT-JSCC a light Swin encoder of our own replaces this heavy one.
"""
import contextlib, io, sys, types
from pathlib import Path
import torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
NAME = "SwinJSCC_w/o_SAandRA"
FILES = {C: f"{'SwinJSCC' if C == 32 else 'SwinJSCC_extra'}/SwinJSCC_wo_SAandRA_AWGN_HRimage_snr10_psnr_C{C}.model" for C in (32, 64, 96)}


def _import_upstream():
    """The authors' code needs three tiny helpers from 'timm' and calls .cuda(); neither is needed here."""
    if "timm" not in sys.modules:
        class DropPath(nn.Module):
            def __init__(self, p=0.0): super().__init__()
            def forward(self, x): return x
        layers = types.ModuleType("timm.models.layers")
        layers.DropPath, layers.to_2tuple = DropPath, lambda x: x if isinstance(x, tuple) else (x, x)
        layers.trunc_normal_ = lambda t, std=0.02, **k: nn.init.trunc_normal_(t, std=std)
        sys.modules.update({"timm": types.ModuleType("timm"), "timm.models": types.ModuleType("timm.models"), "timm.models.layers": layers})
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **k: self
    sys.path.insert(0, str(ROOT / ".upstream/swinjscc"))
    from net.encoder import create_encoder
    from net.decoder import create_decoder
    return create_encoder, create_decoder


class SwinBase:
    """C = real values per 16x16 patch: 32, 64 or 96 (ratios 1/48, 1/24, 1/16). Weights trained at 10 dB, AWGN."""

    def __init__(self, C):
        self.C = C
        make_enc, make_dec = _import_upstream()
        kw = dict(model=NAME, C=C, window_size=8, mlp_ratio=4.0, qkv_bias=True, qk_scale=None, norm_layer=nn.LayerNorm, patch_norm=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.enc = make_enc(img_size=(256, 256), patch_size=2, in_chans=3, embed_dims=[128, 192, 256, 320], depths=[2, 2, 6, 2], num_heads=[4, 6, 8, 10], **kw)
            self.dec = make_dec(img_size=(256, 256), embed_dims=[320, 256, 192, 128], depths=[2, 6, 2, 2], num_heads=[10, 8, 6, 4], **kw)
        weights = torch.load(ROOT / "Models/pretrained_downloads" / FILES[C], map_location="cpu", weights_only=True)
        for net, prefix in ((self.enc, "encoder."), (self.dec, "decoder.")):
            r = net.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}, strict=False)
            bad = [k for k in r.missing_keys + r.unexpected_keys if "attn_mask" not in k and "relative_position_index" not in k]
            assert not bad, f"weights do not fit: {bad[:5]}"
            net.eval()

    def _size(self, H, W):
        with contextlib.redirect_stdout(io.StringIO()):
            self.enc.update_resolution(H, W); self.dec.update_resolution(H // 16, W // 16)

    @torch.inference_mode()
    def encode(self, x):
        """x: numpy H x W x 3, 0..255 -> values (patches, C)."""
        H, W = x.shape[:2]; self._size(H, W)
        t = torch.from_numpy(x / 255).float().permute(2, 0, 1)[None]
        return self.enc(t, 10, self.C, NAME)[0].numpy().astype(float)

    @torch.inference_mode()
    def decode(self, v, H, W):
        self._size(H, W)
        y = self.dec(torch.from_numpy(v).float()[None], 10, NAME)[0].clamp(0, 1)
        return y.permute(1, 2, 0).numpy().astype(float) * 255
