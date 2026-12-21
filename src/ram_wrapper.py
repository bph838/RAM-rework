"""RAM++ as a module: image [N,3,384,384] -> logits [N,4585]. Upstream's generate_tag with the thresholding
removed and its per-photo Python loop replaced by one batched product (the loop would bake the traced batch
into an exported graph). Run on the pod; needs vendor/recognize-anything (pinned) and the .pth checkpoint."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vendor", "recognize-anything"))

# torch>=2.6 defaults torch.load to weights_only=True; the upstream loader predates that. Trusted checkpoint.
_orig_load = torch.load
torch.load = lambda *a, **k: _orig_load(*a, **{**k, "weights_only": False})
from ram.models import ram_plus  # noqa: E402
import ram.models.swin_transformer as _swin  # noqa: E402


def _window_reverse(windows, window_size, H, W):
    """Upstream's window_reverse with the batch left as -1. Upstream computes B = int(windows.shape[0] / ...), and int()
    turns the traced batch into a constant, which freezes the exported graph at the batch used for tracing.
    Same arithmetic, same result."""
    c = windows.shape[-1]
    x = windows.reshape(-1, H // window_size, W // window_size, window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(-1, H, W, c)


_swin.window_reverse = _window_reverse   # SwinTransformerBlock.forward looks the name up in this module at call time


def load_ram(ckpt=os.path.join(ROOT, "models", "ram_plus_swin_large_14m.pth")):
    m = ram_plus(pretrained=ckpt, image_size=384, vit="swin_l")
    return m.eval()


class RamLogits(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.C = m.num_class                                  # 4585
        self.D = m.label_embed.shape[0] // m.num_class        # 51 descriptions per tag

    def forward(self, image):
        m = self.m
        emb = m.image_proj(m.visual_encoder(image))
        atts = torch.ones(emb.shape[:-1], dtype=torch.long, device=image.device)
        cls = emb[:, 0, :]
        cls = cls / cls.norm(dim=-1, keepdim=True)
        le = m.label_embed                                              # [C*D, 512]
        w = F.softmax(((m.reweight_scale.exp() * cls) @ le.t()).view(-1, self.C, self.D), dim=2)
        rew = torch.einsum("bcd,cde->bce", w, le.view(self.C, self.D, -1))   # == upstream's per-photo loop
        label_embed = F.relu(m.wordvec_proj(rew))
        out = m.tagging_head(encoder_embeds=label_embed, encoder_hidden_states=emb,
                             encoder_attention_mask=atts, return_dict=False, mode="tagging")
        return m.fc(out[0]).squeeze(-1)


@torch.no_grad()
def upstream_logits(m, image):
    """Upstream's own generate_tag arithmetic (with its per-photo loop), logits instead of tags. For checking RamLogits."""
    emb = m.image_proj(m.visual_encoder(image))
    atts = torch.ones(emb.shape[:-1], dtype=torch.long, device=image.device)
    cls = emb[:, 0, :]; cls = cls / cls.norm(dim=-1, keepdim=True)
    bs = emb.shape[0]; D = m.label_embed.shape[0] // m.num_class
    lp = (m.reweight_scale.exp() * cls @ m.label_embed.t()).view(bs, -1, D)
    wn = F.softmax(lp, dim=2)
    rew = torch.empty(bs, m.num_class, 512, device=image.device, dtype=emb.dtype)
    for i in range(bs):
        rew[i] = (wn[i].unsqueeze(-1) * m.label_embed.view(-1, D, 512)).sum(dim=1)
    le = F.relu(m.wordvec_proj(rew))
    out = m.tagging_head(encoder_embeds=le, encoder_hidden_states=emb, encoder_attention_mask=atts,
                         return_dict=False, mode="tagging")
    return m.fc(out[0]).squeeze(-1)
