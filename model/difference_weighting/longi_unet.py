import pydoc
import warnings
from os.path import join
from torch import nn
import torch
import dynamic_network_architectures

from model.difference_weighting.utils import recursive_find_python_class


class LongiUNet(nn.Module):
    def __init__(self, input_channels, num_classes, backbone_class_name, dual_head=False, **architecture_kwargs):
        super().__init__()
        
        # Set dual_head FIRST to avoid recursion
        object.__setattr__(self, 'dual_head', dual_head)
        
        backbone_class = pydoc.locate(backbone_class_name)
        # sometimes things move around, this makes it so that we can at least recover some of that
        if backbone_class is None:
            warnings.warn(f'Network class {backbone_class_name} not found. Attempting to locate it within '
                        f'dynamic_network_architectures.architectures...')
            backbone_class = recursive_find_python_class(join(dynamic_network_architectures.__path__[0], "architectures"),
                                                backbone_class_name.split(".")[-1],
                                                'dynamic_network_architectures.architectures')
            if backbone_class is not None:
                print(f'FOUND IT: {backbone_class}')
            else:
                raise ImportError('Network class could not be found, please check/correct your plans file')

        # basic channel concatenation
        self.backbone = backbone_class(
            input_channels=2*input_channels,
            num_classes=num_classes,
            **architecture_kwargs
        )
        
        # Add second identical segmentation head if dual_head is True
        if self.dual_head:
            # Clone the seg_layers structure: 4 heads at different scales
            self.seg_layers_head2 = nn.ModuleList([
                architecture_kwargs['conv_op'](in_ch, num_classes, kernel_size=1)
                for in_ch in [256, 128, 64, 32]  # Match decoder stage output channels
            ])

    def forward(self, d_c, d_p=None):
        # allow for concatenation at different points in the code
        if d_p is None:
            x = d_c
        else:
            x = torch.cat([d_c, d_p], dim=1)
        
        if self.dual_head:
            # Get outputs from first head
            masks_head1 = self.backbone(x)
            
            # Temporarily swap seg_layers for second head
            original_seg_layers = self.backbone.decoder.seg_layers
            self.backbone.decoder.seg_layers = self.seg_layers_head2
            masks_head2 = self.backbone(x)
            
            # Restore original seg_layers
            self.backbone.decoder.seg_layers = original_seg_layers
            
            return masks_head1, masks_head2
        
        # Single head
        return self.backbone(x)
    
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Check if backbone exists to avoid recursion
            if '_modules' in self.__dict__ and 'backbone' in self.__dict__['_modules']:
                return getattr(self.backbone, name)
            raise

    def __setattr__(self, name, value):
        # Always set these attributes on this object
        if name in ('backbone', 'seg_layers_head2', 'dual_head'):
            super().__setattr__(name, value)
        # If backbone exists and has the attribute, set it there
        elif '_modules' in self.__dict__ and 'backbone' in self.__dict__['_modules'] and hasattr(self.backbone, name):
            setattr(self.backbone, name, value)
        else:
            super().__setattr__(name, value)
