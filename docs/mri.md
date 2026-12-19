# MRI: brain tumour segmentation on MSD Task01 / BraTS

Segments gliomas in multi-modal brain MRI into the three nested regions the BraTS
challenge evaluates: whole tumour (WT), tumour core (TC) and enhancing tumour (ET). A
2D U-Net takes the four MRI sequences of an axial slice as input channels; predictions
are stacked back into a 3D volume and scored at the original resolution.

Results are in [`reports/mri/RESULTS.md`](../reports/mri/RESULTS.md). This page covers
the data, every pipeline step and the model.

## Why this dataset (and not the Kaggle LGG set)

The project idea this repository started from used the Kaggle "LGG MRI segmentation"
dataset (Buda et al., 110 lower-grade glioma patients, FLAIR only, 2D slices with a
single tumour mask). This project uses Task01 of the Medical Segmentation Decathlon
instead:

- Kaggle downloads need an account and API token, and Kaggle was not reachable from the
  environment this was built in. MSD is served from a public bucket with a fixed MD5, so
  `medml mri download` works unattended.
- It is bigger and harder: 484 labelled scans, four sequences per scan, both high- and
  low-grade gliomas, and three nested tumour regions instead of one mask.
- It is the standard benchmark: the labels are the BraTS 2016/2017 expert segmentations,
  so results can be placed next to published BraTS numbers.

The pipeline (download, cleaning, 2D U-Net, Dice loss) is the same idea; only the data
source changed.

## Data card

| | |
|---|---|
| Dataset | Medical Segmentation Decathlon, Task01_BrainTumour (Antonelli et al., 2022; Simpson et al., 2019) |
| Origin | BraTS 2016 and 2017 training data (Menze et al., 2015; Bakas et al., 2017) |
| Source | `msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar` (the mirror MONAI uses) |
| Licence | Creative Commons Attribution-ShareAlike 4.0 |
| Archive | 7.6 GB, MD5 `240a19d752f0d9e9101544901065d872` |
| Scans | 484 labelled (the 266 unlabelled MSD test scans are not used) |
| Image | 240 × 240 × 155 voxels, 1 mm isotropic, skull-stripped, co-registered |
| Channels | FLAIR, T1-weighted, T1 with gadolinium contrast (T1gd), T2-weighted |
| Labels | 0 background, 1 oedema, 2 non-enhancing tumour, 3 enhancing tumour |

The evaluated regions are nested:

| Region | Labels | What it is | Median volume |
|---|---|---|---|
| WT, whole tumour | 1 + 2 + 3 | everything abnormal, including oedema | 94.2 ml |
| TC, tumour core | 2 + 3 | the tumour without surrounding oedema | 32.0 ml |
| ET, enhancing tumour | 3 | the part that takes up contrast | 14.9 ml |

## Pipeline

```
medml mri download -> clean -> preprocess -> eda -> baseline -> train -> evaluate -> report
```

### 1. Collect (`medml mri download`)

- The 7.6 GB archive is fetched with 12 parallel HTTP range requests. Progress is written
  to a chunk journal, so an interrupted download resumes where it stopped instead of
  starting over.
- The archive is checked against its pinned size and MD5 before anything is unpacked.
- Unpacking uses `tarfile`'s `data` filter, which refuses absolute paths, `..` components,
  links out of the target and device files. A marker file records a complete unpack, and
  the archive is then deleted to save disk (`--set data.keep_archive=true` keeps it).

### 2. Validate and clean (`medml mri clean`)

Checks per scan, and what they found
([`data_quality.json`](../reports/mri/data_quality.json)):

| Check | Result |
|---|---|
| Image and label listed in `dataset.json` exist | 484 / 484 |
| macOS `._*` resource-fork files in the archive (not NIfTI, would crash a naive loader) | 35, ignored |
| Image is X × Y × Z × 4, label X × Y × Z, identical affines, 1 mm spacing | pass |
| Intensities finite and non-negative, no empty modality | pass |
| Label values within {0, 1, 2, 3} | pass |
| Scans with no tumour at all | 0 |
| Scans with no enhancing tumour (label 3) | 12 |
| Scans with tumour label outside the skull-stripped brain | 14, at most 32 voxels each (kept, recorded) |

All 484 scans are usable. The 12 scans without enhancing tumour matter for evaluation:
for them the ET Dice is 1 if the model also predicts no ET and 0 otherwise, which is the
BraTS convention.

### 3. Preprocess and split (`medml mri preprocess`)

1. **Brain mask**: voxels where any sequence is non-zero (the data are skull-stripped).
2. **Normalise** each sequence to zero mean and unit variance over brain voxels only,
   clip to ±5, and set the background to 0.
3. **Crop** to the brain's in-plane bounding box (over all slices), pad to a square and
   resize to 128 × 128. Images use bilinear interpolation with anti-aliasing. For labels,
   each nested region is area-averaged and thresholded at 0.5, which keeps thin
   structures better than nearest-neighbour resizing.
4. **Select slices**: axial slices whose brain covers less than 2% of the crop are
   dropped. They are nearly empty and would only dilute training.
5. **Store** float16 images (`<case>_img.npy`, S × 4 × 128 × 128), uint8 labels, and the
   crop geometry, so predictions can be mapped back exactly onto the original
   240 × 240 × 155 grid.

64,096 slices are kept, 52% of them containing tumour.

**Split by scan** (one scan per patient in this dataset), stratified on whether the
scan has enhancing tumour so that both kinds are in every partition:

| Split | Scans | Slices | Slices with tumour |
|---|---|---|---|
| train | 338 | 44,830 | 23,468 |
| validation | 49 | 6,447 | 3,352 |
| test | 97 | 12,819 | 6,526 |

The case lists are saved in [`reports/mri/splits.json`](../reports/mri/splits.json).

### 4. Exploratory analysis (`medml mri eda`)

Figures in [`reports/mri/figures`](../reports/mri/figures):

- `eda_example_scan.png`: the four sequences of one scan with the expert label outlined.
  Oedema is bright on FLAIR and T2; enhancing tumour is bright on T1gd. No single
  sequence shows all three regions, which is why all four are inputs.
- `eda_tumour_volumes.png`: volumes range from 7 to 318 ml (WT). The loss has to work for
  small and large tumours alike, which is what Dice does.
- `eda_intensity_normalisation.png`: raw intensities have no physical unit. The FLAIR
  99th percentile ranges from 65 to 1,905 between scans. After z-scoring inside the
  brain, the distributions line up.
- `eda_tumour_frequency.png`: where tumours occur across training scans.

### 5. Baseline (`medml mri baseline`)

The simplest segmenter there is: "z-scored FLAIR above a threshold", keeping only the
largest connected component. The threshold (1.0 to 3.0 SD in steps of 0.25) and whether to keep
only the largest component are tuned on the validation scans, then applied once to the test scans
at full resolution. It only addresses the whole tumour; the core and enhancing regions
need the other sequences. It shows how much of the problem is plain intensity and gives
the U-Net a floor to beat.

### 6. Train (`medml mri train`)

**Model**: a 2D U-Net (Ronneberger et al., 2015) with 4 down-sampling steps and
16-32-64-128-256 channels, two 3 × 3 convolutions with batch norm and leaky ReLU per
level, transposed-convolution up-sampling, skip connections and dropout 0.1 in the
bottleneck. 4 input channels (the sequences), 3 sigmoid outputs (WT, TC, ET).
1,942,755 parameters. Predicting the nested regions directly optimises what is
evaluated, rather than the four mutually exclusive raw labels.

**Loss**: soft Dice per region over the whole batch, plus binary cross-entropy. Dice
copes with tumour being a few percent of a slice; BCE keeps gradients stable early on
and on tumour-free slices.

**Sampling**: each training pass draws a fresh random set of 4,000 slices, 60% of them
with tumour, so the model sees enough tumour without forgetting what healthy tissue
looks like.

**Augmentation**, applied per sample on the fly: left-right flip, rotation up to ±15°,
scaling ±10% (labels resampled with the same transform), and a per-sequence intensity
gain and shift of ±10% inside the brain (scanner variation).

**Optimiser**: AdamW, lr 2e-3, weight decay 1e-4, warm-up then cosine decay, gradient
clipping at 1.0, batch size 16.

**Model selection**: mean Dice of the three regions on 16 validation scans after every
pass, computed on the stacked slices; early stopping with patience 10; best checkpoint
kept.

### 7. Evaluate (`medml mri evaluate`)

- Every kept slice of each test scan is predicted and averaged with the prediction for
  the left-right flipped slice (test-time augmentation). The slices are stacked into a
  volume and mapped back to the original 240 × 240 × 155 grid; the near-empty slices
  dropped in preprocessing count as background.
- The regions are made consistent (ET inside TC inside WT) and scored against the
  **original** labels, not the resized ones.
- Metrics per scan and region: Dice, and the 95th-percentile Hausdorff distance (HD95,
  in mm) between the predicted and true surfaces. HD95 is undefined when exactly one of
  the two masks is empty; those scans are counted and left out of the HD95 median.
- 95% confidence intervals: 1,000 bootstrap resamples of test scans.
- **Resolution ceiling**: the ground truth itself is sent through the same 128 px
  down- and up-sampling and scored. That is the best Dice any model working at 128 px
  could reach, so the cost of the resolution choice is visible next to the results.

### 8. Report (`medml mri report`)

Writes `reports/mri/RESULTS.md`, `metrics.json` and figures: training curves, the Dice
distribution per region over test scans, predicted against true tumour volume, and
example test slices with the prediction and the expert label side by side.

### Inference

```bash
medml mri predict path/to/BRATS_001.nii.gz --out segmentation.nii.gz
```

Writes a label NIfTI on the input grid (1 oedema, 2 non-enhancing tumour, 3 enhancing
tumour) and prints the region volumes in ml. The input must be a 4D NIfTI with the
sequences in MSD order (FLAIR, T1w, T1gd, T2w), skull-stripped and co-registered, as in
BraTS.

### Running on a GPU

The committed configuration is sized to train on a CPU in about three and a half hours.
With a GPU, the obvious changes are larger crops and more training:

```bash
medml mri preprocess --set data.image_size=192
medml mri train --set train.device=cuda --set train.max_minutes=null \
    --set sampling.slices_per_epoch=20000 --set model.base_channels=32 --set train.epochs=100
```

A 3D U-Net on patches would be the next step after that.

## Model card

- **Intended use**: research and education. It is not a medical device and must not be
  used for diagnosis, surgical planning or treatment.
- **Training data**: pre-operative scans of adult glioma patients from the BraTS 2016/2017
  cohorts (several institutions and scanners), already skull-stripped, co-registered and
  resampled to 1 mm.
- **Inputs**: the four sequences, pre-processed the same way. Raw clinical scans need
  skull stripping and registration first. Other tumour types, post-operative scans and
  paediatric patients are outside the training data.
- **Known limitations**: 2D slices lose 3D context; 128 px in-plane resolution costs some
  Dice on small structures (see the ceiling); a single train/validation/test split.

## References

- Antonelli M. et al. *The Medical Segmentation Decathlon.* Nature Communications 13, 4128
  (2022).
- Simpson A. et al. *A large annotated medical image dataset for the development and
  evaluation of segmentation algorithms.* arXiv:1902.09063 (2019).
- Menze B. et al. *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).*
  IEEE TMI 34(10), 2015.
- Bakas S. et al. *Advancing The Cancer Genome Atlas glioma MRI collections with expert
  segmentation labels and radiomic features.* Scientific Data 4, 170117 (2017).
- Ronneberger O., Fischer P., Brox T. *U-Net: Convolutional Networks for Biomedical Image
  Segmentation.* MICCAI 2015.
- Wang G., Li W., Ourselin S., Vercauteren T. *Automatic Brain Tumor Segmentation using
  Cascaded Anisotropic Convolutional Neural Networks.* BrainLes 2017.
  [arXiv:1709.00382](https://arxiv.org/abs/1709.00382)
- Buda M., Saha A., Mazurowski M. *Association of genomic subtypes of lower-grade gliomas
  with shape features automatically extracted by a deep learning algorithm.* Computers in
  Biology and Medicine 109, 2019. (The Kaggle LGG dataset.)
