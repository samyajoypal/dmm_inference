# Data availability

The exact LUNG and COAD expression-input matrices used by this code are already public in the repository through Git Large File Storage (LFS):

| Dataset | File | Bytes | SHA-256 |
|---|---|---:|---|
| LUNG | `real_data/tcga_luad_filtered.csv` | 98,762,426 | `524677f50b7962a087d4abe550dc2a780a6fc0a2ba9332393d726d8ac388b164` |
| COAD | `real_data/tcga_coad_filtered.csv` | 84,070,547 | `c3cee8b9b038b70e65a2961077d267e61e0a56cf8197113b5b07005464e2423b` |

The [LUNG download](https://media.githubusercontent.com/media/samyajoypal/dmm_inference/main/real_data/tcga_luad_filtered.csv) and [COAD download](https://media.githubusercontent.com/media/samyajoypal/dmm_inference/main/real_data/tcga_coad_filtered.csv) returned HTTP 200 with the sizes above when checked on 28 November 2026. `download_data.py` pins the existing repository commit and verifies every byte by SHA-256. Alternatively, install Git LFS and run `git lfs pull` in a clone containing the original files. A three-line LFS pointer is not the data file.

These CSVs contain gene-expression measurements and Cancer/No Cancer labels. They are extracted expression matrices, not raw sequencing reads. Their rows do not include sample barcodes. The upstream public collection cited for the applications is [R Data Set: The Cancer Genome Atlas Gene Expression Data, Zenodo](https://zenodo.org/records/61982). The public `tcga.rds` collection contains RNA sequencing expression measurements for 60,483 genes and 11,093 samples (approximately 1.1 GB). Raw sequencing files are not included in this repository. The local acquisition script and exact sample-barcode mapping were not recovered, so the upstream collection alone is not presented as a verified reconstruction recipe for the exact CSVs. Use the hash-verified files to reproduce the analyses. The processed data and analysis code are also available from the authors upon request. For additional provenance, contact the authors.

The code removes every gene with an exact zero in any sample and normalises each remaining sample by its row sum. No zero replacement, scaling, feature selection using the class labels, or dimensionality reduction is performed before DMM fitting. `realdata-prepare` records the input hash, retained genes and resulting matrix hash. The supplied starting-value files contain only fitted model parameters and the corresponding gene order; they are not new observations.
