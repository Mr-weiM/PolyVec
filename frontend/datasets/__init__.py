"""Dataset classes for the Mask2Former building baseline."""

__all__ = ["CrowdAIDataset", "WHUMixVectorDataset"]


def __getattr__(name: str):
    if name == "CrowdAIDataset":
        from frontend.datasets.crowdai import CrowdAIDataset

        return CrowdAIDataset
    if name == "WHUMixVectorDataset":
        from frontend.datasets.whu_mix import WHUMixVectorDataset

        return WHUMixVectorDataset
    raise AttributeError(name)
