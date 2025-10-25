import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms



class H5Dataset(Dataset):
    def __init__(self, path_to_h5, channels_last=False, transform=None):
        super().__init__()
        self.transform = transform
        with h5py.File(path_to_h5, 'r') as f:
            self.images = f['images'][:]   # Adjust key if needed
            if 'labels' in f.keys():
                self.labels = f['labels'][:]
            else:
                self.labels = np.zeros(len(self.images))

        # Convert NHWC -> NCHW if needed
        if not channels_last and len(self.images.shape) == 4:
            if self.images.shape[-1] in [1, 3]:
                self.images = np.transpose(self.images, (0, 3, 1, 2))

        print(f"Loaded {len(self.images)} examples from {path_to_h5}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]

        # Convert numpy to torch
        img = torch.from_numpy(img).float()

        # If grayscale, expand to (1,H,W)
        if img.ndim == 2:
            img = img.unsqueeze(0)

        # Apply transform (normalize, resize, augment, etc.)
        if self.transform:
            # Transform expects PIL or torch.Tensor in CHW
            img = self.transform(img)

        return img, label
