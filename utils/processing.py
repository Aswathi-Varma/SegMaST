import torch
import numpy as np
from scipy.ndimage import label

def postprocessing(mask_np, min_volume=10):
    """
    Removes all connected components from the binary mask with volume (number of voxels) < min_volume.
    
    Args:
        mask (torch.Tensor): A 3D binary mask of shape (x, y, z).
        min_volume (int): The minimum volume (number of connected voxels) for a component to be retained.
        
    Returns:
        torch.Tensor: A binary mask with small connected components removed.
    """
    # Label the connected components
    labeled_mask, num_features = label(mask_np)

    # Iterate over all connected components and remove small ones
    for label_id in range(1, num_features + 1):
        # Get the component's volume
        component_volume = np.sum(labeled_mask == label_id)
        
        if component_volume < min_volume:
            # Set all voxels of this component to 0
            mask_np[labeled_mask == label_id] = 0
    
    # Convert back to tensor
    return mask_np