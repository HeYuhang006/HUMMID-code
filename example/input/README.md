# Input for HCP subject `100307`

The official S1200 download contains the preprocessed 3T diffusion measurements and gradients under `100307/T1w/Diffusion/`. Select one b = 0 image and six diffusion directions. Prepare the tensor eigenvalue maps, mean DWI, and brain mask from these inputs in diffusion space before running inference. [HCP S1200 file layout](https://www.humanconnectome.org/storage/app/media/documentation/s1200/HCP_S1200_Release_Appendix_III%2B7T%2BDiffBed.pdf) · [HUMMID input definitions](../../README.md#input-files)

Store the prepared volumes locally as shown below. Put the b = 0 image first in the 4D input, followed by the six DWIs. The NIfTI volumes must share spatial dimensions and affine. The preprocessing module uses the diffusion brain mask to extract 64³ patches and mask both outputs.

```text
example/input/
├── subjects.txt
└── 100307/
    ├── bmask_clean.nii.gz
    ├── 100307_dti_set1_L1.nii.gz
    ├── 100307_dti_set1_L2.nii.gz
    ├── 100307_dti_set1_L3.nii.gz
    ├── 100307_diff_meandwi_corrected.nii.gz
    └── 100307_dwi6_set1.nii.gz
```
