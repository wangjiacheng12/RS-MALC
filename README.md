# RS-MALC

**RS-MALC: A Dataset for Long-Form Remote Sensing Image Captioning with Multi-Agent Refinement**

RS-MALC is a large-scale remote-sensing vision-language dataset designed for long-form image captioning and related multimodal tasks. The dataset contains **166,599 image-caption records** derived from 13 source subsets in the LAE-DINO/LAE-1M data ecosystem. Each record is associated with a quality-controlled long-form English caption generated and refined through a multi-agent pipeline.

The dataset was constructed to support:

- long-form remote sensing image captioning;
- vision-language pre-training and instruction tuning;
- cross-modal image-text retrieval;
- spatial reasoning evaluation;
- quality-aware caption filtering and analysis;
- object-hallucination analysis in remote-sensing VLMs.

## Dataset overview

RS-MALC was constructed through an iterative multi-agent workflow:

1. source image collection and standardization;
2. COCO-style object and category-vocabulary extraction;
3. initial long-form caption generation with Qwen3.5-122B;
4. text-only multi-dimensional review with GPT-OSS-120B;
5. feedback-driven caption refinement;
6. stratified human verification.

The final release includes caption annotations, quality-control metadata, revision logs, fine-tuning split identifiers, documentation files, and checksum information for transparent inspection and reuse.

## Public data access

The RS-MALC dataset and supporting metadata are archived on Zenodo:

- Zenodo DOI: https://doi.org/10.5281/zenodo.21642384

The GitHub repository provides code, documentation, and usage instructions:

- GitHub: https://github.com/wangjiacheng12/RS-MALC

## Important note on source images

The RS-MALC release does **not** redistribute the original remote sensing images. Users should obtain the corresponding source images from the LAE-DINO/LAE-1M data routes and align them with RS-MALC records using the released image identifiers and source filenames.

Relevant upstream routes include:

- LAE-DINO GitHub: https://github.com/jaychempan/LAE-DINO
- LAE-1M on Hugging Face: https://huggingface.co/datasets/jaychempan/LAE-1M
- LAE-1M on ModelScope: https://www.modelscope.cn/datasets/ML4Sustain/LAE-1M

Users must comply with the licence terms and citation requirements of the upstream source datasets.

## Main release files

The Zenodo release contains the main RS-MALC data and supporting files, including:

- `DATASET.tar.gz`: released RS-MALC caption annotations, metadata, and quality-control files;
- `Fine-Tuning-DataSet.tar.gz`: fine-tuning subset and related materials;
- `train_image_ids.txt`: training image identifiers for the released fine-tuning split;
- `val_image_ids.txt`: validation image identifiers for the released fine-tuning split;
- `manifest_sha256.txt`: SHA-256 checksums for file-integrity verification;
- `DATA_AVAILABILITY.md`: data access, licence, and reuse information;
- `CODE_AVAILABILITY.md`: code access and script descriptions;
- `SOURCE_DATASETS.md`: upstream source-subset provenance and citation notes.

## Fine-tuning split

The released fine-tuning split contains:

- 15,844 training records;
- 2,504 validation records;
- 18,348 records in total.

Users should keep `train_image_ids.txt` and `val_image_ids.txt` fixed when reproducing the fine-tuning experiments reported in the manuscript.

## Quality-control metadata

RS-MALC includes quality-control metadata to support transparent inspection and filtering. Users can filter records using the `final_score` field in the `*.gptoss_scores.jsonl` files. For stricter factual conservativeness or caption quality, users may retain high-scoring records only, for example captions with `final_score >= 85.0`.

Task-specific filtering can also use individual dimensions such as:

- `spatial_structure`;
- `specificity`;
- `style_compliance`;
- `conservative_claims`.

Revision logs record the original caption, accepted revision, score change, and acceptance status for rewritten samples.

## Reproducibility notes

For reproducible reuse:

1. download the Zenodo release;
2. verify file integrity using `manifest_sha256.txt`;
3. obtain the source images from LAE-DINO/LAE-1M;
4. align image files using the released image identifiers and source filenames;
5. use the `*.revised.json` files as the primary RS-MALC caption corpus;
6. keep the released fine-tuning split identifiers fixed for downstream experiments.

Records whose source images are unavailable in a local LAE-DINO/LAE-1M copy should be excluded or handled explicitly.

## Licence

The generated RS-MALC long-form captions, quality-control metadata, and documentation are released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence.

The original remote sensing images are not redistributed by RS-MALC. Their use is governed by the licences and terms of the corresponding upstream datasets.

## Citation

If you use RS-MALC, please cite the RS-MALC dataset DOI:

```text
RS-MALC: A Dataset for Long-Form Remote Sensing Image Captioning with Multi-Agent Refinement.
Zenodo. https://doi.org/10.5281/zenodo.21642384
```

Please also cite LAE-DINO/LAE-1M and the original upstream source datasets as required by their respective licences and citation instructions.

