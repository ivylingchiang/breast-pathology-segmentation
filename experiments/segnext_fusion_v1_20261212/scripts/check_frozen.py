"""CPU loading/forward smoke check of the local selected model; not a new score."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from tigerseg.models import build_model
    from tigerseg.data import make_dataset
    from tigerseg.common import write_json
    torch.set_num_threads(2)
    selected = json.loads((ROOT / "results/selected_model.json").read_text())
    payload = torch.load(ROOT / selected["local_checkpoint"],map_location="cpu",weights_only=False)
    model = build_model(payload["config"],pretrained=False)
    model.load_state_dict(payload["model"],strict=True)
    model.prepare_for_inference(torch.device("cpu"))
    image, _, patch_id = make_dataset(payload["config"],"validation",augment=False)[0]
    with torch.inference_mode():
        logits = model(image[None])
    assert logits.shape == (1,4,512,512) and torch.isfinite(logits).all()
    error = (logits.exp().sum(1)-1).abs().max().item()
    assert error < 1e-5
    write_json(ROOT / "results/standalone_smoke.json", {
        "state":"passed", "device":"cpu", "patch_id":patch_id, "output_shape":list(logits.shape),
        "max_probability_sum_error":error, "parameters":sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256":selected["checkpoint_sha256"], "strict_state_loading":True,
        "note":"One Validation input verifies portability/loading, not an official CPU score or new model selection.",
        "test_evaluated":False})
    print("Selected checkpoint loads and forwards from the standalone snapshot.")


if __name__ == "__main__":
    main()
