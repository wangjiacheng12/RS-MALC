# Data Availability

The RS-MALC dataset, including released caption annotations, quality-control metadata, revision logs, fine-tuning split identifiers, documentation files, and checksum manifest, is publicly available from Zenodo:

- Zenodo DOI: https://doi.org/10.5281/zenodo.21642384

The GitHub repository provides code and documentation:

- GitHub repository: https://github.com/wangjiacheng12/RS-MALC

## Files in the public release

The Zenodo release includes:

- `DATASET.tar.gz`: RS-MALC caption annotations, metadata, quality-control files, and revision-related records;
- `Fine-Tuning-DataSet.tar.gz`: released fine-tuning subset and related materials;
- `train_image_ids.txt`: training image identifiers for the released fine-tuning split;
- `val_image_ids.txt`: validation image identifiers for the released fine-tuning split;
- `README.md`: general dataset description and usage notes;
- `README_finetune_splits.md`: fine-tuning split information;
- `README_human_validation.md`: human-validation information;
- `CODE_AVAILABILITY.md`: code access and script descriptions;
- `DATA_AVAILABILITY.md`: data access, licence, and reuse information;
- `SOURCE_DATASETS.md`: upstream source-subset provenance and citation notes;
- `manifest_sha256.txt`: SHA-256 checksum manifest for file-integrity verification;
- `CITATION.cff` and `citation.txt`: dataset citation metadata and citation text.

## Source images

The RS-MALC release does **not** redistribute the original remote sensing images.

Users should obtain the corresponding source images from the LAE-DINO/LAE-1M data routes and align them with RS-MALC records using the released image identifiers and source filenames.

Relevant upstream routes include:

- LAE-DINO GitHub: https://github.com/jaychempan/LAE-DINO
- LAE-1M on Hugging Face: https://huggingface.co/datasets/jaychempan/LAE-1M
- LAE-1M on ModelScope: https://www.modelscope.cn/datasets/ML4Sustain/LAE-1M

Users must comply with the licence terms and citation requirements of LAE-DINO/LAE-1M and the original upstream source datasets.

## Licence

The generated RS-MALC long-form captions, quality-control metadata, revision logs, split identifiers, and documentation are released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence.

The original remote sensing images are not redistributed by RS-MALC. Their use is governed by the licences and terms of the corresponding upstream datasets.

## Fine-tuning split

The released fine-tuning split contains:

- `15,844` training records;
- `2,504` validation records;
- `18,348` records in total.

The split identifiers are provided in:

- `train_image_ids.txt`;
- `val_image_ids.txt`.

Users reproducing the fine-tuning experiments should keep these identifiers fixed and avoid random re-splitting.

## File-integrity verification

Users should verify downloaded files using:

- `manifest_sha256.txt`.

Example command on Linux/macOS:

```bash
sha256sum -c manifest_sha256.txt
```

Example command on Windows PowerShell:

```powershell
Get-FileHash .\DATASET.tar.gz -Algorithm SHA256
```

The computed hashes should match the values listed in `manifest_sha256.txt`.

## Recommended use

For reproducible reuse:

1. download the released files from Zenodo;
2. verify file integrity using `manifest_sha256.txt`;
3. obtain source images from LAE-DINO/LAE-1M;
4. align source images with RS-MALC records using the released identifiers and filenames;
5. use the `*.revised.json` files as the primary caption corpus;
6. use the `*.gptoss_scores.jsonl` files for quality-aware filtering;
7. use the `*.revision_log.jsonl` files to inspect the refinement history of rewritten captions;
8. keep `train_image_ids.txt` and `val_image_ids.txt` fixed for fine-tuning reproducibility.

Records whose source images are unavailable in a local LAE-DINO/LAE-1M copy should be excluded or handled explicitly.

## Suggested data citation

```text
RS-MALC: A Dataset for Long-Form Remote Sensing Image Captioning with Multi-Agent Refinement.
Zenodo. https://doi.org/10.5281/zenodo.21642384
```

Please also cite LAE-DINO/LAE-1M and the original upstream source datasets according to their respective citation requirements.

