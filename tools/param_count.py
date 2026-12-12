"""Count GPT parameters for the supplied, GQA and proxy shapes.

SPEC section 6 quotes these numbers; this script is the source of truth.
Run from the repository root:

    python tools/param_count.py
    python tools/param_count.py --config configs/final-gqa.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pysrc"))

from model import Config, GPT

PRESETS = {
    "mha-final": dict(context=512, layers=8, heads=8, width=512),
    "gqa-final-k4": dict(context=512, layers=8, heads=8, width=512,
                         kv_heads=4, ffn_hidden=1600),
    "gqa-final-k2": dict(context=512, layers=8, heads=8, width=512,
                         kv_heads=2, ffn_hidden=1664),
    "mha-proxy": dict(context=512, layers=8, heads=6, width=384),
    "gqa-proxy-k3": dict(context=512, layers=8, heads=6, width=384,
                         kv_heads=3, ffn_hidden=1152),
}


def count(name, settings, vocab_size):
    config = Config(vocab_size=vocab_size, **settings)
    model = GPT(config)
    total = sum(parameter.numel() for parameter in model.parameters())
    attention = sum(parameter.numel() for name, parameter in model.named_parameters()
                    if ".attn." in name)
    ffn = sum(parameter.numel() for name, parameter in model.named_parameters()
              if any(part in name for part in (".gate.", ".up.", ".down.")))
    print(f"{name:14s}  kv_heads={config.effective_kv_heads}  "
          f"ffn_hidden={config.ffn_hidden_size:4d}  "
          f"params={total:10,d}  attention={attention:9,d}  ffn={ffn:10,d}")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        help="JSON config; model fields are read from it")
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()

    if args.config:
        settings = json.loads(args.config.read_text())
        model_keys = ("context", "layers", "heads", "width", "kv_heads",
                      "ffn_hidden", "activation")
        count(args.config.stem, {key: settings[key] for key in model_keys
                                 if key in settings}, args.vocab_size)
        return

    for name, settings in PRESETS.items():
        count(name, settings, args.vocab_size)


if __name__ == "__main__":
    main()
