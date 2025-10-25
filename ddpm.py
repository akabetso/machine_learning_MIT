### The goal here is to implement a simple denoisig diffusion probabilistic model

import math, os, time
import torch
from torch import nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, utils
import tqdm

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# import custom dataset
from dataset import H5Dataset

###########################
### Utilities: beta schedule
###########################

def linear_beta_schedule(timesteps, beta_start = 1e-4, beta_end = 0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.999)

##############################
### Time embedding
##############################

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb
    
################################################
### Unet model (small version implementation)
################################################

"""
U-Net is a convolutional neural network that was developed for image segmentation. 
The network is based on a fully convolutional neural network whose architecture was 
modified and extended to work with fewer training images and to yield more precise segmentation.
"""

class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.act = nn.SiLU()
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.norm2 = nn.BatchNorm2d(out_ch)
    def forward(self, x, t):
        h = self.act(self.norm1(self.conv1(x)))
        time_emb = self.act(self.time_mlp(t))[:, :, None, None]
        h = h + time_emb
        h = self.act(self.norm2(self.conv2(h)))
        return h

class SimpleUNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=64, time_emb_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim), nn.SiLU())
        # down
        self.b1 = Block(in_ch, base_ch, time_emb_dim)
        self.b2 = Block(base_ch, base_ch*2, time_emb_dim)
        self.b3 = Block(base_ch*2, base_ch*4, time_emb_dim)
        # up
        self.up1 = Block(base_ch*4, base_ch*2, time_emb_dim)
        self.up2 = Block(base_ch*2, base_ch, time_emb_dim)
        self.final = nn.Conv2d(base_ch, in_ch, 1)
        self.pool = nn.AvgPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
    def forward(self, x, t):
        t = self.time_mlp(t)
        h1 = self.b1(x, t)
        h2 = self.b2(self.pool(h1), t)
        h3 = self.b3(self.pool(h2), t)
        u = self.up1(self.upsample(h3), t)
        u = u + h2
        u = self.up2(self.upsample(u), t)
        u = u + h1
        return self.final(u)

model = SimpleUNet()
model.state_dict()

#############################################
### Forward diffusion q(x_t | x_0) sample
#############################################

def q_sample(x0, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    # t is (B,) index array, but we need indexing vectors shape (B,1,1,1)
    return sqrt_alphas_cumprod[t][:, None, None, None] * x0 + sqrt_one_minus_alphas_cumprod[t][:, None, None, None] * noise


# -----------------------
# Loss for training (predict noise)
# -----------------------
def p_losses(denoise_model, x0, t, noise, betas, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, device):
    x_noisy = q_sample(x0=x0, t=t, sqrt_alphas_cumprod=sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod, noise=noise)
    pred = denoise_model(x_noisy, t.float() / betas.shape[0])  # normalize t to [0,1] for time embedding
    return F.mse_loss(pred, noise)


# -----------------------
# Sampling (reverse) one step
# -----------------------
@torch.no_grad()
def p_sample(model, x, t, betas, sqrt_recip_alphas, sqrt_one_minus_alphas_cumprod, posterior_variance):
    # predict noise
    batch_size = x.shape[0]
    labels = torch.full((batch_size,), t, device=x.device, dtype=torch.long)
    eps = model(x, labels.float() / betas.shape[0])
    # formula from DDPM
    mean = sqrt_recip_alphas[t][:, None, None, None] * (x - betas[t][:, None, None, None] * eps / sqrt_one_minus_alphas_cumprod[t][:, None, None, None])
    if t == 0:
        return mean
    var = posterior_variance[t][:, None, None, None]
    noise = torch.randn_like(x)
    return mean + torch.sqrt(var) * noise


@torch.no_grad()
def sample_loop(model, image_size, device, betas, sqrt_recip_alphas, sqrt_one_minus_alphas_cumprod, posterior_variance, n_samples=8):
    x = torch.randn(n_samples, 3, image_size, image_size, device=device)
    T = betas.shape[0]-1
    for t in tqdm.tqdm(reversed(range(0, T+1)), desc='sampling'):
        x = p_sample(model, x, torch.full((n_samples,), t, device=device, dtype=torch.long), betas, sqrt_recip_alphas, sqrt_one_minus_alphas_cumprod, posterior_variance)
    return x



# -----------------------
# Training loop
# -----------------------
def train(
    dataloader,
    model,
    device,
    epochs=10,
    timesteps=1000,
    lr=2e-4,
    save_every=1,
    out_dir="./checkpoints"
):
    betas = linear_beta_schedule(timesteps=timesteps).to(device)  # or cosine_beta_schedule(timesteps)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1. / alphas)

    posterior_variance = betas * (1. - alphas_cumprod) / (1. - torch.cat([torch.tensor([1.], device=device), alphas_cumprod[:-1]]))
    # pad for indexing convenience
    posterior_variance = torch.cat([posterior_variance, torch.tensor([1e-8], device=device)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    os.makedirs(out_dir, exist_ok=True)
    for epoch in range(epochs):
        pbar = tqdm.tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch in pbar:
            x0 = batch[0].to(device)  # (B,3,H,W) in [-1,1]
            batch_size = x0.shape[0]
            t = torch.randint(0, timesteps, (batch_size,), device=device).long()
            noise = torch.randn_like(x0)
            loss = p_losses(model, x0, t, noise, betas, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=float(loss.item()))
        # simple checkpoint
        torch.save(model.state_dict(), os.path.join(out_dir, f"model_epoch{epoch}.pt"))
        # optionally generate samples
        model.eval()
        with torch.no_grad():
            x_gen = sample_loop(model, image_size=x0.shape[-1], device=device, betas=betas, sqrt_recip_alphas=sqrt_recip_alphas, sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod, posterior_variance=posterior_variance, n_samples=4)
            x_gen = (x_gen.clamp(-1,1) + 1) / 2.0
            utils.save_image(x_gen, os.path.join(out_dir, f"sample_epoch{epoch}.png"), nrow=2)
        model.train()




# Example: setup dataset + dataloader
transform = transforms.Compose([
    transforms.Resize(64),   # resize to 64x64 for diffusion model
    transforms.CenterCrop(64),
    transforms.Normalize((0.5,), (0.5,)) if img.shape[0]==1 else transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

dataset = H5Dataset("train_face.h5", channels_last=False, transform=None)
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)



# # -----------------------
# # H5 dataset loader
# # -----------------------
# def get_h5_loader(h5_path="train_face.h5", image_size=64, batch_size=32, num_workers=4):
#     transform = transforms.Compose([
#         transforms.Resize(image_size),
#         transforms.CenterCrop(image_size),
#         transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))  # adjust if grayscale
#     ])

#     dataset = H5Dataset(h5_path, channels_last=False, transform=None)  
#     loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
#     return loader


# -----------------------
# Run
# -----------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h5_path = "train_face.h5"   # 👈 point to your dataset
    image_size = 64
    batch_size = 32

    #loader = get_h5_loader(h5_path, image_size=image_size, batch_size=batch_size)
    model = SimpleUNet(in_ch=3, base_ch=64, time_emb_dim=256).to(device)

    train(loader, model, device, epochs=10, timesteps=1000, lr=2e-4, save_every=1, out_dir="./checkpoints")


# Load trained model
model = SimpleUNet(in_ch=3, base_ch=64, time_emb_dim=256).to(device)
model.load_state_dict(torch.load("./checkpoints/model_epoch9.pt", map_location=device))
model.eval()

# Generate samples
with torch.no_grad():
    samples = sample_loop(
        model,
        image_size=64,
        device=device,
        betas=betas,   # use same betas schedule as training
        sqrt_recip_alphas=sqrt_recip_alphas,
        sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod,
        posterior_variance=posterior_variance,
        n_samples=16
    )

# Convert from [-1,1] → [0,1] and save
samples = (samples.clamp(-1,1) + 1) / 2.0
utils.save_image(samples, "generated.png", nrow=4)