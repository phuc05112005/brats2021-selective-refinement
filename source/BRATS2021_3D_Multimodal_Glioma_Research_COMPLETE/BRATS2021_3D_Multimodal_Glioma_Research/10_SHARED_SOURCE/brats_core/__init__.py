"""brats_core - shared source for the BraTS 2021 3D multimodal glioma segmentation research pipeline.

Heavy dependencies (torch, nibabel, monai) are imported lazily inside the modules that need them,
so that audit / split / label notebooks can run on CPU with only numpy/pandas/sklearn.
"""
__version__ = "0.1.0"
