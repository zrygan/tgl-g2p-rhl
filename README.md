# Reducible-Loss Data Selection for Filipino Grapheme-to-Phoneme Conversion

Zhean Ganituen

This is an independent research project. See the blog posts related to this project:
[Reducible Loss, Part 1: What Bob Got Wrong but Can Still Learn](https://zrygan.github.io/pages/blog/zrygan_0003.html)
· [Reducible Loss, Part 2: Ginger Goes Back to Class](https://zrygan.github.io/pages/blog/zrygan_0004.html)

Model: [`zrygan/tgl-g2p-byt5`](https://huggingface.co/zrygan/tgl-g2p-byt5/)
· DOI: [`10.57967/hf/12230`](https://doi.org/10.57967/hf/12230)

## Abstract

A grapheme-to-phoneme (G2P) model's training errors mix two kinds of words:
those it **has not learned yet**, and those that **cannot be learned** from
spelling alone, such as homographs. Reducible holdout loss (Mindermann et al.,
2022) aims to tell them apart by subtracting the loss of a model that never saw
a word from the loss of the model being trained. We test whether finetuning on
the words with the highest reducible loss helps on Filipino (Tagalog) G2P with
ByT5-small. Reducible-loss selection does no better than finetuning for the
same number of steps on all words: over three seeds, the two reach 1.13% and
1.12% multi-reference phoneme error rate (PER), against 1.20% before the second
stage. After the first stage, 89–93% of the words with a reducible loss above
0.1 are spellings with several listed pronunciations, and about two-thirds of
the remaining errors are glottal stops.

## Results

Multi-reference PER on the 3,446 `test` words. A prediction is correct if it
matches any pronunciation listed for its spelling.

| Model                                              |       PER |
| -------------------------------------------------- | --------: |
| ByT5-small, stage 1: finetuned on all words (3 seeds) |  1.20% |
| + stage 2 on the top 20% by reducible loss         |     1.13% |
| + stage 2 on all words (control)                   | **1.12%** |

ByT5 by seed on the 3,446 `test` words:

| Model                   | Seed 67 | Seed 42 | Seed 43 |  Mean |
| ----------------------- | ------: | ------: | ------: | ----: |
| Stage 1                 |   1.24% |   1.20% |   1.16% | 1.20% |
| Stage 2, reducible loss |   1.04% |   1.20% |   1.15% | 1.13% |
| Stage 2, all words      |   1.13% |   1.14% |   1.10% | 1.12% |

- **Selection vs control:** +0.01 points on the original 1,824-word test subset
  (95% paired bootstrap interval −0.09 to +0.11; 86 words gained, 79 lost over
  three seeds).
- **Seeds vary more than methods.** Selection was best on seed 67, but on seed
  42 it never improved on stage 1.
- **Little is left to learn.** After stage 1, 262–384 of 22,205 training words
  have a reducible loss above 0.1, so most of the 4,441 selected words have a
  reducible loss near 0.
- **What remains is mostly ambiguous.** 89–93% of the words with a reducible
  loss above 0.1 have several listed pronunciations, against 13% of all
  training words.

## Method

**Reducible loss.** Training rows are split in half by spelling; a holdout
`google/byt5-small` (Xue et al., 2022) trained on each half scores the other to
give each word an irreducible loss (IL), shared across all seeds. A word's
reducible loss is its stage 1 loss minus its IL.

**Two-stage finetuning.** Stage 1 finetunes `google/byt5-small` on all
training rows for 15 epochs (Adafactor, lr 3e-4, batch 32) and keeps the
lowest-validation-PER epoch. Stage 2 continues for 700 steps (lr 1e-4) either
on the top 20% of words by reducible loss (filtering to `RL > 0`) or on all
words, selecting checkpoints on validation and scoring `test` once.

**Evaluation.** PER is summed phoneme edit distance divided by summed reference
length; multi-reference PER takes the closest listed pronunciation for each
spelling.

## Data

All data is in [`data/tgl-g2p.csv`](/data/tgl-g2p.csv), with the columns
`word`, `ipa`, and `split`. Every pronunciation comes from Wiktionary, through
WikiPron (Lee et al., 2020).

| `split` |  Words |
| ------- | -----: |
| `train` | 22,205 |
| `val`   |  1,824 |
| `test`  |  3,446 |

The dataset combines the original WikiPron Tagalog rows (14,590 `train`, 1,824
`val`, 1,824 `test`) with newer words from WikiPron
[commit `1b6fce9`](https://github.com/CUNY-CL/wikipron/blob/1b6fce9d894e38eb65431676e4b2fcfc3db19db8/data/scrape/tsv/tgl_latn_broad.tsv)
(7,615 `train`, 1,622 `test`, keeping only spellings absent from the first set
and phonemes it already has, split by spelling).

### Usage

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("zrygan/tgl-g2p-byt5")
model = AutoModelForSeq2SeqLM.from_pretrained("zrygan/tgl-g2p-byt5").eval()
word = "kumusta".lower()
ids = tok(word, return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=64, num_beams=1, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
# k u m u s t a
```

## How To

Clone the repository, install dependencies with [uv](https://docs.astral.sh/uv/), and from the root directory run `finetune.py` which runs the holdout models, base finetuning, reducible loss finetuning, and continued finetuning:

```bash
git clone https://github.com/zrygan/tgl-g2p-rhl.git
cd tgl-g2p-rhl
uv sync
uv run python finetune.py --seeds 67 42 43
```

Pass `--online` to run online per-step reducible-loss selection (`src.g2p.online`)
instead of base then continued finetuning (`src.g2p.continued`):

```bash
uv run python finetune.py --online --seeds 67 42 43
```

The paths, filenames, and hyperparameters are defined in [`src/config.py`](/src/config.py).

Usage

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("zrygan/tgl-g2p-byt5")
model = AutoModelForSeq2SeqLM.from_pretrained("zrygan/tgl-g2p-byt5").eval()
word = "kumusta".lower()
ids = tok(word, return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=64, num_beams=1, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
# k u m u s t a
```

If you use our model remember to cite:

```bibtex
@misc{ganituen2026tglg2pbyt5,
  author       = {Ganituen, Zhean},
  title        = {tgl-g2p-byt5: Filipino (Tagalog) Grapheme-to-Phoneme with ByT5-small},
  year         = {2026},
  publisher    = {Hugging Face},
  doi          = {10.57967/hf/12230},
  url          = {https://huggingface.co/zrygan/tgl-g2p-byt5}
}
```

## Bibliography

- Lee, J. L., Ashby, L. F. E., Garza, M. E., Lee-Sikka, Y., Miller, S., Wong,
  A., McCarthy, A. D., & Gorman, K. (2020). Massively multilingual
  pronunciation modeling with WikiPron. *Proceedings of LREC 2020*, 4223–4228.
  <https://aclanthology.org/2020.lrec-1.521/>
- Mindermann, S., Brauner, J., Razzak, M., Sharma, M., Kirsch, A., Xu, W.,
  Höltgen, B., Gomez, A. N., Morisot, A., Farquhar, S., & Gal, Y. (2022).
  Prioritized training on points that are learnable, worth learning, and not
  yet learnt. *ICML 2022*. <https://arxiv.org/abs/2206.07137>
- Xue, L., Barua, A., Constant, N., Al-Rfou, R., Narang, S., Kale, M.,
  Roberts, A., & Raffel, C. (2022). ByT5: Towards a token-free future with
  pre-trained byte-to-byte models. *TACL*, 10, 291–306.
  <https://arxiv.org/abs/2105.13626>
