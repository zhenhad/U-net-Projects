# BraTS 2020 brain tumor segmentation

**UT Arlington · AI in Medicine**

This exploratory project stacks FLAIR, T1, contrast-enhanced T1, and T2 as input channels and combines tumor labels into a binary whole-tumor mask. The original notebook preprocesses NIfTI volumes and trains a 2D Keras U-Net on tumor-containing slices.

- [Original repository](https://github.com/zhenhad/BraTS2020-Brain-Tumor-Segmentation)
- [Main notebook](https://github.com/zhenhad/BraTS2020-Brain-Tumor-Segmentation/blob/343d6709d55dd3bcf8c9897e695d49280c218504/BraTS_u_net.ipynb)
- [Training outline](https://github.com/zhenhad/BraTS2020-Brain-Tumor-Segmentation/blob/343d6709d55dd3bcf8c9897e695d49280c218504/02_unet_training.ipynb)

The training notebook splits pooled slices, not patients. Its validation results should not be interpreted as performance on unseen patients. The original notebooks remain in their own repository.


## Related thesis notebook (BraTS 2018)

[Open the BraTS 2018 thesis U-Net notebook](https://github.com/zhenhad/BraTS2020-Brain-Tumor-Segmentation/blob/main/BraTS2018_Thesis_UNet.ipynb). This notebook uses the BraTS 2018 dataset and is separate from the BraTS 2020 course project above.
