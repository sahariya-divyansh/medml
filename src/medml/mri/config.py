"""Configuration for the brain tumour segmentation pipeline (MSD Task01 / BraTS)."""

from __future__ import annotations

from pydantic import Field

from medml.core.config import StrictModel, TrainConfig

# Medical Segmentation Decathlon, Task01_BrainTumour: 484 labelled multi-parametric MRI
# volumes from the BraTS 2016/2017 challenges. MONAI hosts the official archive on S3.
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
MSD_MD5 = "240a19d752f0d9e9101544901065d872"
MSD_SIZE = 7_608_266_240

MODALITIES = ("FLAIR", "T1w", "T1gd", "T2w")
# Nested evaluation regions used by BraTS, built from the label map
# (1 = oedema, 2 = non-enhancing tumour core, 3 = enhancing tumour).
REGIONS = ("WT", "TC", "ET")


class MRIDataConfig(StrictModel):
    url: str = MSD_URL
    md5: str | None = MSD_MD5
    size: int | None = MSD_SIZE
    keep_archive: bool = False
    image_size: int = Field(128, ge=32, description="in-plane size after crop-to-brain + resize")
    # Axial slices with less brain than this fraction of the cropped area are discarded.
    min_brain_fraction: float = Field(0.02, ge=0, lt=1)
    val_fraction: float = Field(0.1, gt=0, lt=0.5)
    test_fraction: float = Field(0.2, gt=0, lt=0.5)
    split_seed: int = 7


class MRIModelConfig(StrictModel):
    base_channels: int = Field(16, ge=4)
    depth: int = Field(4, ge=2, le=6, description="number of down-sampling steps")
    dropout: float = Field(0.1, ge=0, lt=1)


class MRISamplingConfig(StrictModel):
    # CPU training cannot visit ~50k slices per epoch, so each epoch draws a fresh random
    # sample, over-representing slices that contain tumour.
    slices_per_epoch: int = Field(4000, ge=16)
    tumour_fraction: float = Field(0.6, ge=0, le=1)
    augment: bool = True


class MRIConfig(StrictModel):
    data: MRIDataConfig = Field(default_factory=MRIDataConfig)
    model: MRIModelConfig = Field(default_factory=MRIModelConfig)
    sampling: MRISamplingConfig = Field(default_factory=MRISamplingConfig)
    train: TrainConfig = Field(
        default_factory=lambda: TrainConfig(epochs=30, batch_size=16, lr=2e-3, patience=8)
    )
