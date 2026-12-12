# lil-Y

Assignment 1 of the [LLM course](https://github.com/ruggsea/fundamentals-of-llms-course.git): a 28M-parameter GPT-style model, trained once
with AdamW baseline and once with a Muon variant as an ablation.

<p align="center">
  <img src="report/figures/lilly_pc.JPG" width="300" /><br>
  <em>Lilly working on lil-Y</em>
</p>

## Submitted models

Both models are in one public HuggingFace repository:

- Repository: <https://huggingface.co/iiEliJas/lil-Y>
- Revision: `148d5476adc6c4810a87ebe1dc11e6284bd5b151`
- Receipt: [`submissions/a1-receipt.json`](submissions/a1-receipt.json)

The HF repository contains `baseline/` (AdamW) and `variant/` (Muon), each with
`best.pt`, the tokenizer, `run.json`, `metrics.jsonl`, `data-meta.json`,
`environment.txt` and the saved Python source.

![Training runs](report/figures/final-loss.png)

| Model | Optimizer | Params | Tokens | Best val BPB | Runtime | Device |
|---|---|---:|---:|---:|---:|---|
| Baseline | AdamW 1e-3 | 27,795,968 | 500,006,912 | 1.3446 | 6 h 32 min | 1x RTX 2080 Ti, fp32 |
| Variant | Muon 4e-3 + AdamW 4e-3 (embedding/norms) | 27,795,968 | 500,006,912 | 1.3318 | 5 h 03 min | 1x RTX 2080 Ti, fp32 |

The vocabulary is 4,096 tokens. Both runs use the same data, seed, schedule and
token budget. Muon is 0.0128 BPB better; the curves cross twice and both models
were still improving at step 30,518. See the [report](report/report.pdf).

## Environment

Python 3.12, torch 2.11.0+cu128, triton 3.6.0, numpy 2.5.5. The final runs were
float32 on one RTX 2080 Ti.

```sh
python -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest tests -q
```

## Data

The course supplies the raw text. The prepared split used whole documents,
validation fraction 0.01 and seed 0: 535,601 training documents and 5,440
validation documents:

```sh
python pysrc/cli.py split-data --input <raw-text> --out data/a1/split \
  --val-fraction 0.01 --seed 0
python pysrc/cli.py train-tokenizer --input data/a1/split/train.txt \
  --out data/a1/tokenizer
python pysrc/cli.py prepare --input data/a1/split/train.txt \
  --val-input data/a1/split/val.txt --tokenizer data/a1/tokenizer/tokenizer.json \
  --out data/a1/final
```

`data/a1/final` contains `train.bin`, `val.bin`, `tokenizer.json` and `meta.json`.

## Training

Baseline (AdamW):

```sh
python pysrc/train.py --config configs/final.json \
  --data data/a1/final --out runs/<new-name> --device cuda --precision float32
```

Muon variant:

```sh
python pysrc/train.py --config configs/final.json \
  --data data/a1/final --out runs/<new-name> --device cuda --precision float32 \
  --optimizer muon --lr 0.004 --muon-lr 0.004
```

## Evaluation, plotting and generation

```sh
python pysrc/cli.py plot-runs runs/<baseline> runs/<variant> --out comparison.png
python pysrc/cli.py evaluate runs/<name>/best.pt --text <file> --device cuda
python pysrc/cli.py generate runs/<name>/best.pt --prompt "The best cat in the world is " \
  --tokens 40 --seed 0 --device cpu
```

## Optional GQA code

The repository includes grouped-query attention behind `kv_heads`/`ffn_hidden`
config fields. It was tested at 100M proxy tokens (1.4577 BPB versus 1.4567 for
the MHA control) and not run at final scale. The submitted variant is Muon with
the supplied MHA shape.

## Tests and bug demonstration

The three student tests, what each catches and misses, and the bug demonstration
with its failing and passing outputs are in [`docs/tests.md`](docs/tests.md).
Run them with:

```sh
python -m pytest tests -q
```

## Sources

Course assignment and setup notes; Keller Jordan's Muon; Moonlight
(arXiv 2502.16982); Polar Express (arXiv 2505.16932); *Fantastic Pretraining
Optimizers* (arXiv 2509.02046); PyTorch documentation;
