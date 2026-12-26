# Beyond Attention: Interpreting Disease Classification in Microbiome Foundation Models with Signed Integrated Gradients

[![arXiv](https://img.shields.io/badge/arXiv-2608.06486-b31b1b.svg)](https://arxiv.org/abs/2608.06486) 

## The problem

In a feature-tokenized transformer, each token fuses a fixed identity with a sample specific measurement. Models like this are usually explained by ranking tokens by `[CLS]` attention weight for a given classification task. That has two limits:

1. **Attention is unsigned.** A large weight shows that the model *uses* a token, not which class that token supports.
2. **Attention comes after fusion.** It can't separate the token's sources from its measured value.

The central question: **does greater `[CLS]` attention indicate stronger support for the predicted class?**

## The model

To study this problem, a [BiomeGPT](https://doi.org/10.64898/2026.01.05.697599)-style model was re-implemented. It is a BERT-style encoder over microbiome samples (512-dimensional embeddings, 8 layers, 8 heads per layer). Each of the 1,662 species is a token that combines a species embedding and an abundance embedding, each with its own LayerNorm:

```
t_i = LN_ID(Embed_ID(i)) + LN_AB(MLP_AB(a_i))        # T = S + A,  bin 0 = absent
```

The species embedding `S` is the same in every sample; the abundance embedding `A` is what varies between samples. There are no positional encodings since microbiome species are not ordered. We pretrained the model on about 27K MetaPhlAn stool samples from curatedMetagenomicData using **masked abundance reconstruction**, then fine-tuned a `[CLS]` head on 7,496 samples (3,496 IBD and 4,000 healthy, split into 6,746 training and 750 validation samples). It reached 93.9% validation accuracy (AUROC 0.979). That shows the model learned a signal worth explaining (not a clinical benchmark).

## Approach: signed IG with a source-derived baseline

Integrated Gradients was used to attribute the IBD–healthy logit margin `F = z_IBD − z_Healthy`. Positive scores support IBD and negative scores support healthy.

A naive all zero baseline erases the species identity as well as the abundance. We instead derive the baseline from the token's own sources:

```
T′ = S + A₀,   A₀ = LN_AB(MLP_AB(0))      →      T − T′ = A − A₀
```

The species identity stays fixed along the whole integration path, and only the abundance moves from zero to its observed value. So `IG_S = 0` by construction due to factor (S - S), while `S` still conditions every gradient in the forward. With additive fusion, IG on the fused token with this baseline equals abundance IG. An absent species is already at the baseline, so it gets exactly zero attribution. The same construction carries over to tabular feature-tokenized transformers that add an identity embedding to a value embedding.

We compared five baselines on 752 random samples (150-step Gauss–Legendre quadrature, post-LayerNorm interpolation). The source-derived baseline had the smallest completeness residual |δ| (how far the summed attributions miss the change in the margin). On average its residual was about 7–40× smaller than those of the alternatives:

| Baseline `T′` | P(IBD) at baseline | Mean \|δ\| (10⁻³ logits) | p95 \|δ\| (10⁻³ logits) |
|---|---|---|---|
| `0` (all-zero) | 0.005 | 1.31 | 6.32 |
| `S` (species only) | 0.111 | 2.34 | 8.72 |
| **`S + A₀` (ours)** | 0.805 | **0.18** | **0.044** |
| `S + A(μ_train)` | 0.002 | 2.89 | 9.31 |
| `S + A(μ_healthy)` | 0.0008 | 7.43 | 27.5 |

None of the baselines is output-neutral, but the source-derived one lies closest to the decision boundary. The main experiments interpolate the abundance embedding before its LayerNorm. Interpolating after the LayerNorm gives about 27× smaller residuals and similar attention–attribution results.

```python
_, A0 = model.backbone.build_source_embeddings(species_ids, torch.zeros_like(abundance_bins))
ig.attribute(inputs=(S, A), baselines=(S.clone(), A0), ...)   # forward returns z_IBD − z_Healthy
```

The full implementation is in [`attribution/IG.py`](src/token_source_attributor/attribution/IG.py).

## Reading the attributions

To compare IG with attention, each attribution is reoriented to the model's own prediction:

```
s_i = IG_i    if the model predicts IBD
s_i = −IG_i   if the model predicts healthy
```

`s_i > 0` means species `i` supports the predicted class, and `s_i < 0` means it opposes it. `|s_i| = |IG_i|` is its **contribution magnitude**. Across samples, the **directional consistency score** `C_i = |E[IG_i]| / E[|IG_i|]` (between 0 and 1) shows whether a species keeps one direction. A species is directionally consistent if `C_i ≥ 0.90`. It is directionally heterogeneous if `C_i ≤ 0.30`: it supports different classes in different microbiomes, so its contributions cancel.

## Results

**Greater attention does not reliably indicate stronger support for the predicted class.** These results come from within-sample comparisons over the 7,390 samples with at least 10 present species.

- All-layer mean `[CLS]` attention correlates **weakly with signed support** `s` but **moderately with contribution magnitude** `|s|`:
  - With `s`, the median Spearman ρ is 0.06 for true positives and 0.13 for true negatives. Across TP, TN, FP and FN it ranges from −0.05 to 0.13.
  - With `|s|`, it is 0.43 and 0.40, and the correlation is positive in more than 99% of samples.
- At equal magnitude, attention doesn't separate support from opposition. Within a sample, take two species with similar `|s|`, one supporting and one opposing the predicted class. The supporting species gets more attention in 48.5% of such pairs for true positives and 52.8% for true negatives, close to the 50% expected by chance.
- Final-layer attention barely tracks contribution magnitude (median ρ with `|s|` of 0.12 or less).
- Absent species get exactly zero IG, yet they draw a median 51% of all-layer `[CLS]` attention (90% in the final layer).

![Attention versus signed support](arxiv/images/pooled_attn_vs_s_hexbin_main.png)

*All-layer mean attention rises with contribution magnitude on both sides of zero, producing a V shape. A highly attended species can strongly support or strongly oppose the predicted class.*

**Population averages can hide large, opposing contributions.** Of the 233 species present in at least 5% of the 7,381 correctly classified samples:

- 57 are directionally consistent and 43 are directionally heterogeneous.
- *Roseburia* sp. CAG 303 and *Bacteroides faecis* rank 5th and 7th by mean attention, but neither is among the top 15 species by positive or negative mean IG.
- These two species support IBD in some microbiomes and healthy in others, even at the same abundance (`C_i` = 0.101 and 0.024). The baseline displacement is identical at a fixed abundance, so the flip reflects the surrounding community.

| `[CLS]` attention | IG: IBD drivers | IG: health drivers |
|---|---|---|
| ![attention](arxiv/images/Attn-top-10.png) | ![IBD](arxiv/images/top_net_species.png) | ![healthy](arxiv/images/bottom_net_species.png) |

**Similar accuracy, different explanations.** A 500-tree Random Forest trained on the same features and split reached a similar validation AUROC (0.981 versus 0.979). It agreed with the transformer on 94.5% of validation predictions. The table covers the 240 species present in at least 5% of the 704 correctly classified validation samples:

| | Transformer IG | Random Forest TreeSHAP |
|---|---|---|
| Mean attribution favors the class where the species is more prevalent in training | 63% | 79% |
| Median directional consistency `C_i` | 0.76 | 0.98 |
| Directionally heterogeneous species (`C_i ≤ 0.30`) | 19.6% (47) | 5.4% (13) |

Directionally heterogeneous species also rank among the transformer's largest contributions. *Faecalitalea cylindroides* is 11th by mean `|IG|`, whereas the forest's top heterogeneous species is 162nd. One hypothesis is that masked abundance pretraining teaches the transformer relationships among community members that it then uses during fine-tuning. Comparing it with a randomly initialized transformer could isolate the effect of pretraining.

## Limitations

- An attribution's direction describes how the model uses a species, not its biological effect. These associations can't show whether a species contributes to disease, results from it, or reflects other factors.
- Attributions depend on the integration path and the baseline. Here the baseline is an empty microbial community, for which the model predicts IBD with probability 0.805.
- The study covers a single disease task with a random split. Showing that the results generalize requires independent participants and studies held out from both pretraining and fine-tuning.
- The analysis is first-order only. Next steps include clustering microbiomes by UniFrac, to test whether heterogeneous species become consistent within clusters, and using Integrated Hessians to find the species interactions behind the flips.

## Usage

Set up the environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

The binned data ships in `src/token_source_attributor/data/`. To rebuild it, run the R scripts and then `data_preprocessing.py`. Pretrain the model:

```bash
python -m token_source_attributor.training.pretrain_biomgpt
```

Fine-tune the classifier:

```bash
python -m token_source_attributor.training.classifier_biomgpt
```

Run IG:

```bash
pytest tests/test_IG.py -s
```

Then open `visualizations.ipynb` to make the figures.

## Paper

The LaTeX source is in `arxiv/`. To build the PDF:

```bash
cd arxiv && latexmk -pdf main.tex
```

To make the arXiv submission tarball `dist/arxiv_submission.tar.gz`, run this from the repo root. It builds the paper in a clean temporary folder and packages `main.tex`, the generated `main.bbl`, `neurips_2026.sty`, and only the figures the PDF uses:

```bash
B=$(mktemp -d) && cp -R arxiv/main.tex arxiv/neurips_2026.sty arxiv/references.bib arxiv/images "$B"/ \
  && (cd "$B" && latexmk -pdf -recorder -interaction=nonstopmode -halt-on-error main.tex >build.log 2>&1 \
      || { tail -30 build.log; false; }) \
  && mkdir -p "$B/pkg/images" dist && cp "$B/main.tex" "$B/main.bbl" "$B/neurips_2026.sty" "$B/pkg/" \
  && grep '^INPUT \./images/' "$B/main.fls" | sort -u | sed 's#^INPUT \./##' \
     | while read -r f; do cp "$B/$f" "$B/pkg/$f"; done \
  && (cd "$B/pkg" && COPYFILE_DISABLE=1 tar --no-xattrs -czf - main.tex main.bbl neurips_2026.sty images) \
     > dist/arxiv_submission.tar.gz \
  && tar -tzf dist/arxiv_submission.tar.gz
```

To check that the tarball compiles on its own, as arXiv will compile it (pdfLaTeX, using the `.bbl` file, with no `.bib`):

```bash
V=$(mktemp -d) && tar -xzf dist/arxiv_submission.tar.gz -C "$V" \
  && (cd "$V" && pdflatex -interaction=nonstopmode main.tex >/dev/null \
      && pdflatex -interaction=nonstopmode main.tex >/dev/null) \
  && grep -E 'Output written|undefined' "$V/main.log"
```

This should print only the `Output written on main.pdf (N pages ...)` line. When you upload, select **pdfLaTeX** as the processor, because the figures are PNG files.

## Citation

```bibtex
@article{nelson2026beyondattention,
  title   = {Beyond Attention: Interpreting Disease Classification in Microbiome Foundation Models with Signed Integrated Gradients},
  author  = {Nelson, Oren},
  journal = {arXiv preprint arXiv:2608.06486},
  year    = {2026}
}
```

## License

See [LICENSE](LICENSE).
