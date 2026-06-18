"""
Public UrbanCDNet aliases for the released model family.

The final method reported in the benchmark corresponds to UrbanLightABNetV4,
which is exposed here as UrbanCDNet for a cleaner public interface.
"""

from models.urbanlight_abnet import (
    UrbanLightABNet as UrbanCDNetV1,
    UrbanLightABNetV2 as UrbanCDNetV2,
    UrbanLightABNetV3 as UrbanCDNetV3,
    UrbanLightABNetV4 as UrbanCDNet,
    UrbanLightABNetV4 as UrbanCDNetV4,
)

__all__ = [
    "UrbanCDNet",
    "UrbanCDNetV1",
    "UrbanCDNetV2",
    "UrbanCDNetV3",
    "UrbanCDNetV4",
]
