# Source Datasets and Provenance

RS-MALC was constructed from 13 source subsets within the LAE-DINO/LAE-1M data ecosystem. These source subsets cover scene classification, object detection, ship/aircraft/vehicle recognition, and complex land-cover understanding in remote sensing imagery.

## Important copyright and redistribution note

RS-MALC does **not** redistribute the original remote sensing images. The RS-MALC release provides generated long-form captions, quality-control metadata, revision logs, split identifiers, and documentation.

Users should obtain the corresponding source images from LAE-DINO/LAE-1M or from the original source-dataset providers, and must comply with the licences and citation requirements of the upstream datasets.

The generated RS-MALC long-form captions and metadata are released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence.

## Upstream LAE-DINO/LAE-1M routes

RS-MALC follows the source-data integration used by LAE-DINO/LAE-1M. Relevant upstream routes include:

- LAE-DINO GitHub: https://github.com/jaychempan/LAE-DINO
- LAE-1M on Hugging Face: https://huggingface.co/datasets/jaychempan/LAE-1M
- LAE-1M on ModelScope: https://www.modelscope.cn/datasets/ML4Sustain/LAE-1M
- LAE-DINO paper DOI: https://doi.org/10.1609/aaai.v39i6.32672
- LAE-DINO arXiv: https://arxiv.org/abs/2408.09110

Users should cite LAE-DINO/LAE-1M when using the source-image ecosystem and should also cite the original upstream datasets listed below when applicable.

## Source subset composition

| Source subset | Number of images/records in RS-MALC | Notes |
|---|---:|---|
| AID | 10,000 | Aerial scene classification subset |
| EMS | 2,605 | Remote-sensing source subset integrated by LAE-DINO/LAE-1M |
| NWPU-RESISC45 | 31,500 | Large-scale remote-sensing scene classification subset |
| SLM | 252 | Remote-sensing source subset integrated by LAE-DINO/LAE-1M |
| DIOR | 11,725 | Object-detection-oriented remote-sensing subset |
| DOTA-2 | 17,480 | Large-scale object detection subset for aerial images |
| FAIR1M | 64,147 | Fine-grained object recognition and detection subset |
| HRSC2016 | 1,680 | High-resolution ship recognition subset |
| NWPU-VHR10 | 650 | Very-high-resolution object detection subset |
| Power-Plant | 892 | Power-plant remote-sensing subset |
| RSOD | 976 | Remote sensing object detection subset |
| xView | 21,100 | Large-scale overhead imagery object detection subset |
| LAE-80C | 3,592 | LAE-DINO/LAE-1M category subset |
| **Total** | **166,599** | 13 source subsets |

## Citation guidance

When using RS-MALC, please cite:

1. the RS-MALC dataset DOI;
2. LAE-DINO/LAE-1M;
3. the original upstream source datasets corresponding to the images used in your experiments.

Suggested RS-MALC citation:

```text
RS-MALC: A Dataset for Long-Form Remote Sensing Image Captioning with Multi-Agent Refinement.
Zenodo. https://doi.org/10.5281/zenodo.21642384
```

Suggested LAE-DINO/LAE-1M citation route:

```text
LAE-DINO / LAE-1M.
GitHub: https://github.com/jaychempan/LAE-DINO
Hugging Face: https://huggingface.co/datasets/jaychempan/LAE-1M
DOI: https://doi.org/10.1609/aaai.v39i6.32672
```

For individual source datasets, users should follow the citation instructions provided by the original dataset maintainers or by the LAE-DINO/LAE-1M documentation.

## Licence compatibility

The RS-MALC annotations are released under CC BY 4.0. This licence applies to the generated long-form captions, quality-control metadata, revision logs, split identifiers, and documentation released by RS-MALC.

The original remote sensing images remain under their own upstream licences and are not redistributed in this repository or in the RS-MALC Zenodo release. Users are responsible for ensuring that their use of the original images complies with the relevant upstream terms.

