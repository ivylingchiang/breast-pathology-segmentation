import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/home/ivy/ML2026-Pathology-Segmentation")
from src.losses import subtype_loss, build_loss
from src.config import from_dict
from src.infer import view_scale
torch.manual_seed(0)
# subtype_loss equals a hand-written 2-way CE on tumour pixels
lg = torch.randn(2, 4, 8, 8, requires_grad=True)
t = torch.randint(0, 4, (2, 8, 8)); t[0, 0, :4] = 255
keep = (t == 1) | (t == 2)
two = lg[:, 1:3].permute(0, 2, 3, 1)[keep]; y = (t[keep] == 2).long()
ref = F.cross_entropy(two, y)
assert torch.allclose(subtype_loss(lg, t), ref), (subtype_loss(lg, t), ref)
w = torch.tensor([1.0, 3.0]); ref3 = (F.cross_entropy(two, y, reduction="none") * w[y]).sum() / w[y].sum()
assert torch.allclose(subtype_loss(lg, t, 3.0), ref3)
# no tumour pixels -> 0 with a gradient path
z = subtype_loss(lg, torch.zeros_like(t)); assert z.item() == 0 and z.requires_grad
# gradient only on logits 1 and 2
lg.grad = None; subtype_loss(lg, t).backward()
assert lg.grad[:, [0, 3]].abs().sum() == 0 and lg.grad[:, 1:3].abs().sum() > 0
# build_loss: default off; on adds the term
base = {"name": "x"}
fn0 = build_loss(from_dict(base), [0.6, 0.3, 0.05, 0.05])
fn1 = build_loss(from_dict({"name": "x", "loss": {"subtype": 0.5, "subtype_insitu_weight": 2.0}}), [0.6, 0.3, 0.05, 0.05])
tot0, p0 = fn0(lg, t, 1); tot1, p1 = fn1(lg, t, 1)
assert "subtype" not in p0 and abs(tot1.item() - (tot0.item() + 0.5 * p1["subtype"])) < 1e-5, (tot0, tot1, p1)
assert abs(p1["subtype"] - subtype_loss(lg, t, 2.0).item()) < 1e-6
# old configs (no subtype key) still build
cfg = from_dict(base); del cfg["loss"]["subtype"]; build_loss(cfg)(lg, t, 1)
assert view_scale("tta_s75") == 0.75 and view_scale("s50") == 0.5 and view_scale("tta") is None and view_scale("tta_slide") is None
print("cpu tests OK", p1)
