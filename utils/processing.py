import numpy as np
import scipy.ndimage as ndi
from skimage import measure, morphology
from skimage.filters import gaussian

class SegmentationPostProcessing:
    def __init__(self):
        pass

    @staticmethod
    def morphological_operations(mask, operation, kernel_size=3):
        """
        Apply morphological operations to a segmentation mask.

        Parameters:
        mask (ndarray): Binary segmentation mask.
        operation (str): 'erosion', 'dilation', 'opening', or 'closing'.
        kernel_size (int): Size of the structuring element.

        Returns:
        ndarray: Processed segmentation mask.
        """
        struct_elem = ndi.generate_binary_structure(2, 2) if mask.ndim == 2 else ndi.generate_binary_structure(3, 3)
        struct_elem = morphology.ball(kernel_size) if mask.ndim == 3 else struct_elem

        if operation == 'erosion':
            return ndi.binary_erosion(mask, structure=struct_elem).astype(mask.dtype)
        elif operation == 'dilation':
            return ndi.binary_dilation(mask, structure=struct_elem).astype(mask.dtype)
        elif operation == 'opening':
            return ndi.binary_opening(mask, structure=struct_elem).astype(mask.dtype)
        elif operation == 'closing':
            return ndi.binary_closing(mask, structure=struct_elem).astype(mask.dtype)
        else:
            raise ValueError("Invalid operation. Choose from 'erosion', 'dilation', 'opening', or 'closing'.")

    @staticmethod
    def connected_component_analysis(mask, min_size=10):
        """
        Remove small isolated regions using connected component analysis.

        Parameters:
        mask (ndarray): Binary segmentation mask.
        min_size (int): Minimum size of connected components to keep.

        Returns:
        ndarray: Processed segmentation mask.
        """
        labels = measure.label(mask, connectivity=mask.ndim)
        print("Labels before removing small objects: ", np.unique(labels))
        
        # Keep components with sufficient size
        processed_mask = morphology.remove_small_objects(labels, min_size=min_size)
        processed_mask = (processed_mask > 0).astype(mask.dtype)

        labels_processed = measure.label(processed_mask, connectivity=mask.ndim)
        print("Labels after removing small objects: ", np.unique(labels_processed))
        
        return processed_mask

    @staticmethod
    def intensity_thresholding(mask, threshold=0.5):
        """
        Refine the segmentation mask using intensity thresholding.

        Parameters:
        mask (ndarray): Segmentation mask with intensity values.
        threshold (float): Threshold value to binarize the mask.

        Returns:
        ndarray: Binary segmentation mask.
        """
        return (mask > threshold).astype(np.uint8)

    @staticmethod
    def spatial_filtering(mask, sigma=1):
        """
        Smooth the segmentation mask using Gaussian filtering.

        Parameters:
        mask (ndarray): Segmentation mask (binary or intensity).
        sigma (float): Standard deviation for Gaussian kernel.

        Returns:
        ndarray: Smoothed segmentation mask.
        """
        return gaussian(mask, sigma=sigma)
