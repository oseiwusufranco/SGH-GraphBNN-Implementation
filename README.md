# SGH-GraphBNN

**Cached-Embedding Low-Rank Hamiltonian Bayesian Graph Learning for Scalable Uncertainty-Aware IoT Intrusion Detection**

Franco Osei-Wusu<sup>1,2,*</sup>, Obed Appiah<sup>2</sup>, Patrick K. Mensah<sup>2</sup>, Peter Nimbe<sup>2</sup>, and Elvis K. Donkoh<sup>3</sup>

1. Department of Information Technology Education, USTED, Kumasi, Ghana.
2. Department of Computer Science and Informatics, UENR, Sunyani, Ghana.
3. Department of Mathematics and Statistics, UENR, Sunyani, Ghana.

This repository contains the research implementation associated with the manuscript submitted to *PLOS ONE*. SGH-GraphBNN integrates dataset-specific graph construction, deterministic GraphSAGE representation learning, cached decision embeddings, and stochastic gradient Hamiltonian Monte Carlo (SGHMC) inference over a fixed low-rank Bayesian classifier. Its principal objectives are reliable probability calibration, uncertainty-guided misclassification detection, competitive intrusion classification, and computationally tractable posterior inference.

## 1. Repository contents

| File | Description |
| --- | --- |
| `SGH-GraphBNN.ipynb` | Self-contained Jupyter/Google Colab notebook containing the full implementation. |
| `SGH-GraphBNN.py` | Standalone Python implementation with the same computational functions and experimental schedule. |
| `requirements.txt` | Research-environment dependencies. |
| `README.md` | Dataset sources, configuration, execution, evaluation and citation information. |

The distribution contains source code only. No datasets, predictions, trained weights, posterior draws, cached embeddings, checkpoints or experimental output files are included.

## 2. Datasets

The study uses two independently available network-intrusion datasets. Both are processed as binary classification tasks (benign = 0, attack = 1), while original attack labels are retained for family-level analysis and the withheld-attack evaluation. Obtain the original feature-table releases from the respective providers; comply with their access and use conditions. Neither dataset is redistributed here.

### 2.1 NF-ToN-IoT-v3

**Provider:** The University of Queensland (UQ), Australia.

- Official download: [UQ Research Data Manager — NF-ToN-IoT-v3](https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4)
- Persistent dataset identifier: [https://doi.org/10.48610/44d7c5e](https://doi.org/10.48610/44d7c5e)
- Dataset catalogue and class descriptions: [UQ Machine Learning-Based NIDS Datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
- Dataset documentation: [Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems](https://arxiv.org/abs/2503.04404)

NF-ToN-IoT-v3 extends the ToN-IoT network traffic benchmark with flow-level NetFlow measurements, including temporal and inter-packet arrival statistics. The source contains 27,520,260 flows, including benign traffic and nine attack families: Backdoor, DoS, DDoS, Injection, MITM, Password, Ransomware, Scanning and XSS. Source and destination IPv4 addresses support directed communication-graph construction. Start timestamps support chronological evaluation. The `Label` and `Attack` fields supply the binary and family labels respectively.

The implementation retains numeric flow attributes and uses the 32 highest training-variance features, augmented by the standardized vector's Euclidean norm. Endpoint identifiers define graph structure rather than entering the numeric feature vector; timestamps are reserved for temporal partitioning. The source archive is expected to contain the original `NF-ToN-IoT-v3.csv` file, without reordering or rewriting its records. The canonical member used by the experiment is `02934b58528a226b_NFV3DATA-A11964_A11964/data/NF-ToN-IoT-v3.csv`; the loader recognizes the identical member under a different enclosing directory.

**Source snapshot:** the original traffic CSV has 5,302,886,266 uncompressed bytes and ZIP CRC32 `DEAFE3BF` (the code contains the exact integer CRC; the validation command reports it in hexadecimal if there is a mismatch). The feature-dictionary file is metadata, not traffic data.

### 2.2 CICIoT2023

**Provider:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick (UNB), Canada.

- Official dataset description and download link: [CIC IoT Dataset 2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
- Provider download portal: [CICIoT2023 download form](https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/), also linked as **Download the dataset** on the official page. Complete any required provider access or registration steps and select the merged CSV feature release (`MERGED_CSV`).
- Dataset publication: [CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment](https://doi.org/10.3390/s23135941)

CICIoT2023 contains IoT network traffic obtained from a large experimental topology involving 105 devices. Its 33 attack types fall into seven categories: DDoS, DoS, reconnaissance, web-based attacks, brute force, spoofing and Mirai. The merged feature release used for the study contains 45,019,243 source rows, of which 45,019,234 have usable labels. The implementation retains 37 permitted numerical behavioural features; the attack labels are mapped to binary targets and the original attack-family descriptions are preserved. It constructs an exact Euclidean eight-nearest-neighbour flow-similarity graph using training records as the reference set.

The required release consists of **63 CSV files, `Merged01.csv` through `Merged63.csv`**, with the original row order, headers and values. The canonical member names are `MERGED_CSV/Merged01.csv`, ..., `MERGED_CSV/Merged63.csv`. The loader matches each file by its basename, uncompressed size and CRC32, independently of the ZIP's surrounding folder or compression settings. Other reprocessed, balanced, merged-into-one-file or reduced versions are not interchangeable with this source snapshot because the experimental partition depends on original file membership and row order.

### 2.3 Preparing the source archives

Create a local directory such as:

```text
SGH-GraphBNN-Implementation/
├── README.md
├── SGH-GraphBNN.py
├── SGH-GraphBNN.ipynb
├── requirements.txt
└── data/
    ├── NF-ToN-IoT-v3.zip
    └── CICIoT2023.zip
```

If the provider supplies the NF CSV or CIC merged files separately, create a ZIP containing the unchanged traffic CSV(s). The required basenames must remain intact. ZIP archives must contain the CSV members directly rather than nested archives. Renaming the outer ZIP or changing its compression is permitted; renaming the original CSV files, altering line endings, re-exporting the CSV data, or changing their order is not. Custom archive paths can also be supplied through the command-line or notebook configuration. The program validates the source snapshot against per-member CRC32 and uncompressed length before running. Reading the complete members during sampling also checks their ZIP integrity.

A 150,000-flow evaluation cohort is generated for each dataset using deterministic priority sampling from designated source reserves. The NF reserve comprises four of five deterministic source-row buckets. The CIC reserve comprises 43 of the 63 original merged files. To avoid overlap with exclusion-reference traffic, the pipeline reconstructs two deterministic data-selection references (a priority reservoir with minimum family coverage and a 100,000-flow sample from the complementary source partition), excludes their identifiers and exact numeric-feature signatures, and samples the final cohort without family top-ups. These reconstruction operations use the public archives alone; they do not train additional models or require any pre-existing checkpoints or private files. Canonical source identifiers, study-cohort checksums and retained-split identifier hashes are incorporated as reproducibility metadata. A mismatch terminates the corresponding evaluation rather than silently substituting a different cohort.

### 2.4 Dataset references

1. Portmann, M., & Layeghy, S. (2025). *NF-ToN-IoT-v3* [Data set]. The University of Queensland. https://doi.org/10.48610/44d7c5e
2. Luay, M., Layeghy, S., Hosseininoorbin, S., Sarhan, M., Moustafa, N., & Portmann, M. (2025). *Temporal analysis of NetFlow datasets for network intrusion detection systems*. arXiv:2503.04404. https://arxiv.org/abs/2503.04404
3. Sarhan, M., Layeghy, S., & Portmann, M. (2022). Towards a standard feature set for network intrusion detection system datasets. *Mobile Networks and Applications, 27*, 357–370. https://doi.org/10.1007/s11036-021-01843-0
4. Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., & Ghorbani, A. A. (2023). CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment. *Sensors, 23*(13), 5941. https://doi.org/10.3390/s23135941

## 3. Computational environment

The reported experiments used Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0 and an NVIDIA Tesla T4 with approximately 14.56 GiB of available GPU memory and 12.67 GiB system RAM. Graph learning uses FP32 and the conditional Bayesian geometry and sampler use FP64. A compatible CUDA GPU is required for the complete evaluation. Sufficient disk space is required for the two source archives, reconstructed cohorts, graph caches, model checkpoints, posterior draws and generated evidence. Persistent local or mounted storage is recommended for resumable experiments; the full dataset scans and repeated fits are computationally demanding.

The recorded library versions are specified in `requirements.txt`. The PyTorch CUDA wheel must match the installed GPU driver and platform; where an identical wheel is already installed (for example, in the matching Colab runtime), retain it. Consult [PyTorch installation documentation](https://pytorch.org/get-started/locally/) for supported CUDA builds. Different hardware or dependency versions can alter numerical results, diagnostic stopping, timing, and exact data serialization. The checksum checks intentionally reject mismatched data reconstructions. The reported environment is the reference for exact reconstruction; availability of the historical wheel build depends on the package index.

## 4. Execution

### 4.1 Standalone Python

From the repository directory, create an isolated environment using the Python version above and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The activation command above is for Linux/macOS shells; the full experiment requires a CUDA-capable system. Verify the source archive metadata and run the mathematical checks:

```bash
python SGH-GraphBNN.py --data-dir data --check-inputs
python SGH-GraphBNN.py --self-test
```

Run all experiments:

```bash
python SGH-GraphBNN.py --data-dir data --output-dir results
```

Alternative archive paths:

```bash
python SGH-GraphBNN.py \
  --nf-archive /path/to/NF-ToN-IoT-v3.zip \
  --cic-archive /path/to/CICIoT2023.zip \
  --output-dir results
```

`--check-inputs` verifies archive member metadata without training; `--self-test` verifies the conditional gradient, whitening, stratified force and covariance, numerical posterior reference and checkpoint continuation. The default execution reconstructs the exclusion references and cohorts, runs the complete fixed experiment schedule, validates the prediction and posterior evidence, and computes paired statistical summaries. No additional arguments are required for the reported configuration. The output directory can be retained between executions; checkpoints and completed fits are verified against the source, configuration, environment and implementation identity before reuse. Only trusted, locally generated checkpoints should be loaded.

### 4.2 Google Colab / Jupyter

Open `SGH-GraphBNN.ipynb` in a compatible GPU-enabled Colab or Jupyter environment. Install the dependencies before executing the implementation. For Colab, mount Google Drive if persistent storage is used, then set `DATA_DIR` and `OUTPUT_DIR` in the configuration cell to the locations of the two source archives and results directory. The optional `NF_ARCHIVE` and `CIC_ARCHIVE` variables override the default names. Run the notebook cells in order. The notebook contains the full Python implementation and does not import the standalone script. It is distributed with all cell outputs and execution counts cleared.

## 5. Experimental design

### 5.1 Data partitioning and graph representation

| Protocol | Partition design | Graph representation |
| --- | --- | --- |
| NF primary | Group-disjoint numeric-feature signatures | Directed endpoint communication graph |
| NF temporal | Strict chronological ordering by flow-start timestamp | Frozen training-reference communication graph |
| CIC primary | Source-file-disjoint partitions | Training-reference exact Euclidean kNN graph |
| CIC unseen DDoS | Source-file-disjoint partitions; DDoS excluded from training and validation | Training-reference exact Euclidean kNN graph |

Primary partitions target approximately 80/8/12% for training, validation and testing before duplicate filtering. Feature selection, scaling and graph-reference construction use training data only. Exact feature signatures are disjoint across retained partitions; near-duplicate evaluation records are removed using a training-derived nearest-neighbour distance threshold. No evaluation records update the training graph. The chronological evaluation controls time separation rather than endpoint identity; known endpoints may occur across partitions. The withheld-DDoS protocol assesses attack-family generalization separately from misclassification detection.

### 5.2 Model and posterior configuration

| Component | Configuration |
| --- | --- |
| Encoder | Two GraphSAGE layers, width 128, ReLU; neighbour fanout 10 and 5; encoder dropout 0.10 |
| CIC neighbourhood | Exact Euclidean k = 8; FP64 blocked search |
| Deterministic head | 128 hidden units; dropout 0.25 |
| Optimization | AdamW; learning rate 0.002; weight decay 10^-5; batch 4,096; weighted cross-entropy with label smoothing 0.01; maximum 100 epochs; patience 5 |
| Model selection | Validation balanced accuracy |
| Conditional posterior | Fixed rank-16 training-derived basis; 16 coefficients plus intercept; unweighted Bernoulli likelihood and independent standard Gaussian priors |
| Bayesian training subset | 20,000 class-proportional training flows |
| Sampler | Two independent SGHMC chains; MAP-Hessian whitening; stratified residual control variates; covariance-aware diffusion compensation |
| Sampler search | Integration steps 0.15, 0.08, 0.04, 0.02, 0.01; stochastic batch candidates 2,048, 4,096, 8,192, 12,000, 16,000; friction 1.2 |
| Sampling reliability | 1,000 burn-in iterations; retain every second subsequent draw; rank-normalized split/folded R-hat <= 1.01; bulk and tail ESS >= 100; finite MCSE; covariance spectral ratio < 0.15 |
| Repeated evaluation | Fixed primary partitions; training seeds 42, 123, 2024, 3407, 777; supplementary comparisons and shifted protocols use the first repetition |

The first basis direction preserves the pretrained classifier contrast, while the remaining directions capture leading orthogonal residual variation. The dense SGHMC control samples all 128 hidden coefficients plus an intercept. Conditional posterior inference uses the fixed encoder and feature basis; it does not treat the entire graph network as a Bayesian model. The approximate finite-step transition is checked using coefficient, predictive-probability and log-likelihood diagnostics and an independent full-batch Hamiltonian reference for the designated NF primary comparison.

### 5.3 Comparators

The principal comparisons are deterministic GraphSAGE, temperature-scaled GraphSAGE, full MC Dropout and SGH-GraphBNN. Additional primary-partition controls include matched cached MAP, cached dense SGHMC, cached head-only MC Dropout, random forest and multilayer perceptron. All comparators share the relevant retained partitions and training-derived feature transformation. The two MC Dropout variants use ten stochastic forward passes; the random forest uses 100 trees with maximum depth 12. Temperature and alternative operating thresholds are selected using validation data. The complete schedule comprises 12 dataset/protocol/training-repetition combinations, 58 test-model evaluations and 14 SGHMC fits.

### 5.4 Metrics and statistical analysis

- **Classification:** confusion counts, accuracy, balanced accuracy, attack precision, recall and F1, Matthews correlation coefficient, AUROC and average precision.
- **Calibration:** attack-probability ECE and MCE over ten equal-width probability bins, negative log-likelihood and empirical reliability diagrams.
- **Uncertainty and misclassification detection:** predictive binary entropy, error AUROC, error average precision and interpolated false-positive rate at 95% error-detection sensitivity. Incorrect classifications, rather than unfamiliar traffic, define the positive class for these error-detection metrics.
- **Computational evaluation:** training, graph preparation and posterior sampling timings, posterior dimensions and storage, cached and end-to-end prediction times and process-level memory. Inference is measured over the same 512 test flows with three timed repetitions following warm-up. Matched-draw posterior comparisons control the number of samples.
- **Robustness:** five-training-repetition means and sample standard deviations, paired favorable-direction differences, exploratory pointwise 95% Student-t confidence intervals, relative changes and win/tie/loss counts across the fixed primary partitions. The intervals describe training variation, not independent deployment populations.
- **Generalization:** chronological NF-ToN-IoT-v3 and withheld DDoS CICIoT2023 evaluations, including class-specific and attack-family performance.

## 6. Generated research artifacts

Each full execution creates a configuration- and source-identified directory under the configured output root. The program saves split membership and exclusion records, graph metadata, training histories, selected posterior draws and diagnostic probes, predictions with original record identifiers, calibration-bin statistics, empirical ROC/precision–recall curves, resource profiles and statistical summaries. Main generated summary files include `test_metrics_all_seeds.csv`, `five_seed_descriptive_statistics.csv`, `sampler_diagnostics_summary.csv`, `split_audit.csv`, `generalization_metrics.csv`, and the `statistics/paired_effects.csv` and `statistics/paired_seed_differences.csv` tables. A complete run must satisfy the prescribed posterior and prediction-consistency checks before the final evidence archive is produced. The archive is named `SGH-GraphBNN-reproduction-evidence.zip`; `validation_summary.json` records completeness and `evidence_manifest.json` lists the included files and SHA-256 checksums. These files are generated during execution and are not part of this source-code distribution. The empirical curves and metrics are the basis for the manuscript's formatted tables and illustrations.

## 7. Citation

**Preliminary citation — manuscript submitted to PLOS ONE; bibliographic publication details pending:**

Osei-Wusu, F., Appiah, O., Mensah, P. K., Nimbe, P., & Donkoh, E. K. (2026). *Cached-Embedding Low-Rank Hamiltonian Bayesian Graph Learning for Scalable Uncertainty-Aware IoT Intrusion Detection* [Research implementation accompanying a manuscript submitted to PLOS ONE]. GitHub. https://github.com/oseiwusufranco/SGH-GraphBNN-Implementation

```bibtex
@misc{oseiwusu2026sghgraphbnn,
  author = {Osei-Wusu, Franco and Appiah, Obed and Mensah, Patrick K. and Nimbe, Peter and Donkoh, Elvis K.},
  title = {Cached-Embedding Low-Rank Hamiltonian Bayesian Graph Learning for Scalable Uncertainty-Aware IoT Intrusion Detection},
  year = {2026},
  howpublished = {GitHub research implementation},
  note = {Accompanying manuscript submitted to PLOS ONE; publication details pending},
  url = {https://github.com/oseiwusufranco/SGH-GraphBNN-Implementation}
}
```

Please cite the original dataset publications and source records when using either benchmark. The preliminary article citation does not represent an accepted or published journal article.

## 8. Correspondence

Franco Osei-Wusu (ORCID: [0000-0001-8997-7077](https://orcid.org/0000-0001-8997-7077)), Department of Information Technology Education, USTED, Kumasi, Ghana; Department of Computer Science and Informatics, University of Energy and Natural Resources, Sunyani, Ghana. Corresponding author: `fosei-wusu@aamusted.edu.gh`.
