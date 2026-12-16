# 3D Seismic Fault Segmentation

Fault detection in 3D seismic volumes. A classical attribute-based classifier is compared with a 3D U-Net trained on synthetic data, and the U-Net is then applied to real data (F3, Netherlands).

## Data

Kaggle dataset `malik9/synth-seis-data` (not included in this repository).

| Split | Cubes (128 x 128 x 128) | Use |
|---|---|---|
| Training | 200 | model fitting |
| Validation | 10 | threshold and checkpoint selection |
| Test | 10 | final evaluation |

Faults make up about 3% of the training voxels, so the classes are heavily imbalanced.

A check against the 20 validation cubes published with FaultSeg3D found no match for validation cube 0 of this dataset in any axis order (highest correlation 0.06; flipped axes were not tested). The dataset should therefore not be assumed to be a copy of the original FaultSeg3D data.

## Method

- **Baseline:** 11 seismic attributes per voxel and a histogram gradient-boosting classifier, trained on a balanced voxel sample from 40 cubes.
- **3D U-Net:** 64 x 64 x 64 random crops, batch size 4, binary cross-entropy plus Dice loss, 4000 steps, trained on 200 cubes.
- **Augmentation experiment:** the same U-Net with horizontal rotations, flips and amplitude gain.
- **Real data:** tiled prediction on the F3 volume, then connected-component analysis of the predicted faults.

## Results

| Model | Validation IoU | Test IoU | Test precision | Test recall |
|---|---|---|---|---|
| Gradient boosting (baseline) | 0.185 | 0.198 | 0.233 | 0.554 |
| 3D U-Net | 0.586 | 0.599 | 0.736 | 0.763 |
| 3D U-Net with augmentation | 0.586 | not evaluated | not evaluated | not evaluated |

With a 1-voxel tolerance, test F1 is 0.949 for the U-Net and 0.603 for the baseline. Augmentation gave no measurable validation gain in a single-seed run.

![Test cube: seismic, true faults, baseline and U-Net probability](figures/test_comparison.png)

### Real data (F3)

The U-Net was applied without retraining. It picks up many steep faults, but its predictions are more broken than the `fpx` reference. There is no ground truth.

![F3 sections: seismic, U-Net probability and fpx reference](figures/f3_prediction.png)

## Limitations

- Training and test data are synthetic.
- The F3 result has no ground truth, so it is a visual check only.
- The baseline is trained on 40 cubes and the U-Net on 200, so the comparison is not like-for-like.
- Fault dip and strike are in voxel units because the voxel spacing is unknown.

## How to run

The notebook, `fault_segmentation.ipynb`, was written for Kaggle.

1. Import the notebook and add the dataset `malik9/synth-seis-data`.
2. Turn on a GPU. Turn on Internet (needed for the Step 2 check).
3. Run all cells.

Main libraries: NumPy, PyTorch, scikit-learn, SciPy, scikit-image, Matplotlib.

## Reference

Wu, X., Liang, L., Shi, Y. and Fomel, S. (2019). FaultSeg3D: Using synthetic data sets to train an end-to-end convolutional neural network for 3D seismic fault segmentation. *Geophysics*, 84(3), IM35-IM45. Code and data: https://github.com/xinwucwp/faultSeg
