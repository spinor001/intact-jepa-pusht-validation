"""Direct inference for a single PushT image pair. Output is in standardized units."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from pusht_model import ROOT, build, jepa, prepare


def load_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path)
    parser.add_argument("--goal", type=Path)
    parser.add_argument("--history", type=float, nargs=10,
                        help="previous 5 x 2 normalized action coordinates, oldest first")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if bool(args.current) != bool(args.goal):
        parser.error("provide both --current and --goal")
    if args.current:
        pair = np.stack([load_rgb(args.current), load_rgb(args.goal)])
    else:
        pair = np.load(ROOT / "pusht_frames.npy")
    if args.history is None:
        print("Demo: using zeros in standardized action space.")
    action = torch.tensor(args.history or [0.] * 10, device=args.device).view(1, 1, 10)
    images = prepare(pair, args.device)
    model = build(jepa.JEPA, args.device)
    with sdpa_kernel(SDPBackend.MATH):
        plan = model.get_action(dict(pixels=images[:1, None], goal=images[1:, None],
                                     action=action), horizon=5)
    assert plan.shape == (1, 5, 10) and torch.isfinite(plan).all()
    print(plan.device, "5 blocks x 5 normalized 2D actions")
    print(plan.reshape(5, 5, 2).cpu().numpy())


if __name__ == "__main__":
    main()
