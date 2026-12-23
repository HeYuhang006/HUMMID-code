# Example output

This directory is reserved for local inference results. The synthesized T1-weighted volume and all seven enhanced diffusion channels retain their normalized prediction values inside the diffusion brain mask. Voxels outside the mask are zero. Both files use the input voxel grid.

```text
example/output/100307/
├── t1w/100307_pred_shared_t1w.nii.gz
└── dwi/100307_pred_shared_dwi.nii.gz
```
