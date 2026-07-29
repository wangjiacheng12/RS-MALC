# Code Availability

The code associated with RS-MALC is publicly available on GitHub:

- GitHub repository: https://github.com/wangjiacheng12/RS-MALC

The dataset and supporting metadata are archived on Zenodo:

- Zenodo DOI: https://doi.org/10.5281/zenodo.21642384

## Core scripts

The released codebase includes the core scripts used for caption generation and multi-agent refinement.

### `INFERENCE.py`

`INFERENCE.py` is the script for initial long-form caption generation. It uses Qwen3.5-122B with COCO-style object prompts, object counts, coarse spatial positions, and LAE-DINO/LAE-1M category vocabularies.

The script supports the following reproducibility safeguards:

- deterministic decoding with temperature set to `0.0`;
- RGB image conversion;
- aspect-ratio-preserving resizing with maximum side length capped at `1024` pixels;
- JPEG encoding with quality setting `80` before model inference;
- maximum output length of `32` tokens for object pre-screening;
- maximum output length of `512` tokens for initial caption generation;
- four concurrent workers;
- request timeout of `200` seconds;
- up to three retries for failed requests;
- exponential backoff for transient model-serving or network failures;
- incremental output writing;
- atomic file replacement to avoid corrupting previously generated JSON files;
- resume logic that skips already processed images;
- logging and skipping of missing image files, invalid image identifiers, and invalid category identifiers.

### `caption_quality_feedback.py`

`caption_quality_feedback.py` is the script for text-only multi-dimensional caption review, candidate selection, actionable feedback generation, image-grounded rewriting, accepted-rewrite export, and processing-summary generation.

The reviewer evaluates captions across six dimensions:

- `fluency`;
- `informativeness`;
- `spatial_structure`;
- `specificity`;
- `style_compliance`;
- `conservative_claims`.

The final composite score is computed on a 0--100 scale using the following weights:

- `fluency`: 0.10;
- `informativeness`: 0.15;
- `spatial_structure`: 0.18;
- `specificity`: 0.17;
- `style_compliance`: 0.15;
- `conservative_claims`: 0.25.

The reviewer is text-only and does not inspect the image. Its role is to identify linguistic, structural, and conservative-claim issues during dataset construction, not to serve as a visual ground-truth oracle.

The refinement stage uses:

- deterministic decoding with temperature set to `0.0`;
- maximum output length of `384` tokens for rewritten captions;
- a 4096-token context setting where supported by the serving backend;
- four concurrent rewrite workers;
- up to two retry attempts for failed rewrite requests;
- a fail-safe acceptance rule: a rewritten caption is accepted only when its post-refinement composite score exceeds the original score.

## Main processing outputs

The code produces separate intermediate artefacts to support inspection and reruns:

- initial generation outputs;
- reviewer score files;
- selected low-score candidate files;
- revision logs;
- final accepted caption files;
- per-source processing summaries.

Original generated caption files are not overwritten directly. Revised datasets are exported as new files after accepted rewrites are merged.

## Environment

The data generation and inference pipeline was implemented in Python 3.10 using PyTorch and Hugging Face Transformers. The manuscript reports the implementation environment as:

- Python 3.10;
- PyTorch 2.1.2;
- Hugging Face Transformers 4.38.0.

Users should check the released scripts and their local model-serving backend for additional package-specific requirements.

## Reproducibility recommendations

For reproducible reruns:

1. verify the downloaded data files using `manifest_sha256.txt`;
2. keep the released source identifiers and fine-tuning split files fixed;
3. use the same prompt templates and decoding settings described in the manuscript;
4. preserve intermediate files for auditability;
5. do not randomly re-split the fine-tuning subset when reproducing reported experiments;
6. log missing source images and invalid annotations rather than silently dropping them.

