# Build a facial unbiased model

# visualize the video below from youtube on human and machine learing biases
### so latent biased is coming from human biased. basically the data we perceived and passed 
### the machine learns this biases to provided what we perceived
import webbrowser

video_id = "59bMh59JQDo"
url = f"https://www.youtube.com/watch?v={video_id}"
webbrowser.open(url)

# get libraries
import os
import torch
import torch.nn as nn
import random
import functools
import matplotlib.pyplot as plt
import numpy as np


# device agnostic code
if torch.backends.mps.is_available():
    device = "mps"
else: device = "cpu"

# Dataset
### three datasets are needed in this experiment
### 1. positive dataset (faces)
### 2. negative datasets (not faces)
### 3. test datasets of face images
### to avoid bias, we will used equal representations accross 
### demographics. we're considering skin tone and gender.

### celeba dataset (200k + images of celebrity faces)
### imagenet
### fitzpatrick scale labels images skin type as darker/ligther

def download_train_face(link, path):
    torch.hub.download_url_to_file(link, path)   

path = "train_face.h5"
url = "https://www.dropbox.com/s/hlz8atheyozp1yx/train_face.h5?dl=1"
download_train_face(url, path)

# Istantiate a trainingdatasetloader using the downloaded dataset
### Read from the h5 file
channels_last = False
import h5py

class TrainingDatasetLoader:
    def __init__(self, path_to_training_data, channels_last=False):
        self.path = path_to_training_data
        self.channels_last = channels_last
        
        # Load the HDF5 file
        with h5py.File(path_to_training_data, 'r') as f:
            # Assuming standard keys - adjust if different
            self.images = f['images'][:]  # or f['data'][:]
            if 'labels' in f.keys():
                self.labels = f['labels'][:]
            # else:
            #     # No labels, create dummy ones
            #     self.labels = np.zeros(len(self.images))
        
        print(f"Loaded {len(self.images)} training examples")
        
        # Handle channel format
        if not channels_last and len(self.images.shape) == 4:
            # Convert from NHWC to NCHW if needed
            if self.images.shape[-1] == 3 or self.images.shape[-1] == 1:
                self.images = np.transpose(self.images, (0, 3, 1, 2))
    
    def get_train_size(self):
        return len(self.images)
    
    def get_batch(self, batch_size, p_pos = None):
        # Random sampling
        if p_pos is not None:
            # Use p_pos as sampling probabilities
            indices = np.random.choice(len(self.images), batch_size, replace=False, p=p_pos)
        else:
            indices = np.random.choice(len(self.images), batch_size, replace=False), # random sampling
            batch_images = self.images[indices]
            batch_labels = self.labels[indices]
            return batch_images, batch_labels
        

# Usage - exactly like the original:
loader = TrainingDatasetLoader(path, channels_last=False)

number_of_training_examples = loader.get_train_size()
(test_images, test_labels) = loader.get_batch(100)

B, C, H, W = test_images.shape
print(f"Batch shape: {B}, {C}, {H}, {W}")

### Examining the CelebA training dataset ###

# @title Change the sliders to look at positive and negative training examples! { run: "auto" }

face_images = test_images[np.where(test_labels == 1)[0]].transpose(0, 2, 3, 1)
not_face_images = test_images[np.where(test_labels == 0)[0]].transpose(0, 2, 3, 1)

idx_face = 23  # @param {type:"slider", min:0, max:50, step:1}
idx_not_face = 47  # @param {type:"slider", min:0, max:50, step:1}

plt.figure(figsize=(5, 5))
plt.subplot(1, 2, 1)
plt.imshow(face_images[idx_face])
plt.title("Face")
plt.grid(False)

plt.subplot(1, 2, 2)
plt.imshow(not_face_images[idx_not_face])
plt.title("Not Face")
plt.grid(False)
plt.show()

# Start by first defining a convolutional block
in_channels = test_images.shape[1]
n_filters = 12 # base number of convolutinal filter (hidden_units)
n_outputs = 1

def make_standard_classifier(n_outputs):
    """ Make a standard CNN classifier"""

    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
            self.relu = nn.ReLU(inplace=True)
            self.bn = nn.BatchNorm2d(out_channels)

        def forward(self, x):
            x = self.conv(x)
            x = self.relu(x)
            x = self.bn(x)
            return x

# now use the block to define the classifier
    model = nn.Sequential(
        ConvBlock(in_channels, n_filters, kernel_size=5, stride=2, padding=2),
        ConvBlock(n_filters, 2*n_filters, kernel_size=5, stride=2, padding=2),
        ConvBlock(2*n_filters, 4*n_filters, kernel_size=3, stride=2, padding=1),
        ConvBlock(4*n_filters, 6*n_filters, kernel_size=3, stride=2, padding=1),
        nn.Flatten(),
        nn.Linear(H // 16 * W // 16 * 6 * n_filters, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, n_outputs),
    )

    return model.to(device)

model = make_standard_classifier(n_outputs)

# test model
from torch.utils.data import DataLoader, TensorDataset

images_tensor = torch.tensor(test_images, dtype=torch.float32)
labels_tensor = torch.tensor(test_labels, dtype=torch.float32)
test_dataset = TensorDataset(images_tensor, labels_tensor)
# get 100 samples to test the model
test_dataloader = DataLoader(test_dataset, batch_size=100, shuffle=True) 

test_images.shape # (100, 3, 64, 64)
model.eval()
with torch.inference_mode():
    for x, y in test_dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = torch.round(torch.sigmoid(logits))
        (y - pred)**2 # quickly test similarity matrix between pred/true values

print(pred.squeeze())
print(y.squeeze())

pred.shape # Now we have predictable output so we can proceed with trainning!

# Define loss functions and optimizer
loss_func = nn.BCEWithLogitsLoss() # output is a binary classifier
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

############################################### Train By my own method

# Get all data and pass into dataloader
data_size = loader.get_train_size()
(images, labels) = loader.get_batch(data_size)
images.shape # (109914, 3, 64, 64) now break the samples into batches in the dataset/dataloader
images_tensor = torch.tensor(images, dtype=torch.float32)
labels_tensor = torch.tensor(labels, dtype=torch.float32)
dataset = TensorDataset(images_tensor, labels_tensor)
# get 100 samples to test the model
dataloader = DataLoader(dataset, batch_size=32, shuffle=True) 
len(dataloader.dataset)

#get helper functin for acc
from helper_function import accuracy_func

# get timer lib
from timeit import default_timer as timer

from tqdm import tqdm 

epochs = 3
model.train()
for epoch in tqdm(range(epochs), desc = "Training the model"):
    print(f"epoch : {epoch} ---------")
    start_timer = timer()

    train_loss, train_acc = 0, 0
    # get the datalaoders and pass each to the model
    for batch, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        batch_loss, batch_acc = 0, 0

        logits = model(x)
        pred = torch.round(torch.sigmoid(logits))

        loss = loss_func(logits, y)
        train_loss += loss

        acc = accuracy_func(y, pred)
        #acc = (y.squeeze() == pred.squeeze()).float().mean()
        train_acc += acc

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 400 == 0:
            print(f"Locked at {batch * len(x)}/{len(dataloader.dataset)} samples")
    
    train_loss /= len(dataloader)
    train_acc /= len(dataloader)
    stop_timer = timer()
    runtime = stop_timer - start_timer

    print(f"epoch : {epoch} | loss : {train_loss:.4f} | accuracy : {train_acc:.2f}% | runtime = {runtime}")

model.state_dict()

# Got 99.9% accuracy with this method. test with the above code when testing model
#### got a very nice predictions, look at it!
#     >>> print(pred.squeeze())
# tensor([1., 1., 0., 0., 0., 0., 1., 0., 1., 1., 1., 1., 0., 1., 0., 1., 0., 0.,
#         1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 0., 1., 0., 0., 0.,
#         1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 0., 1., 1.,
#         1., 1., 1., 0., 0., 1., 1., 1., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0.,
#         0., 0., 0., 1., 1., 0., 1., 0., 1., 1., 0., 1., 0., 1., 0., 0., 0., 0.,
#         0., 0., 1., 1., 0., 1., 1., 1., 1., 0.], device='mps:0')
# >>> print(y.squeeze())
# tensor([1., 1., 0., 0., 0., 0., 1., 0., 1., 1., 1., 1., 0., 1., 0., 1., 0., 0.,
#         1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 0., 1., 0., 0., 0.,
#         1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 0., 1., 1.,
#         1., 1., 1., 0., 0., 1., 1., 1., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0.,
#         0., 0., 0., 1., 1., 0., 1., 0., 1., 1., 0., 1., 0., 1., 0., 0., 0., 0.,
#         0., 0., 1., 1., 0., 1., 1., 1., 1., 0.], device='mps:0')

# Now apply the training method from MIT

#################################################### Train with MIT
# Train the standard CNN
loss_fn = nn.BCEWithLogitsLoss()

# training hyperparamaters
params = dict(
    batch_size = 32,
    num_epochs = 2,
    learning_rate = 5e-4
)

# Get the adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr = params["learning_rate"])

if hasattr(tqdm, "_instances"):
    tqdm._instances.clear()

# Define a loss tracker and plotter

import matplotlib.pyplot as plt
class lossHistory:
    """Keeps track of training loss"""
    def __init__(self):
        self.losses = [] # make an empty list of loss values

    def add_loss(self, loss):
        """Add a new loss values"""
        self.losses.append(loss)
        #print(f"Loss: {loss:.4f}")  #print eah loss

    def plot(self):
        """Show a graph of all losses"""
        if self.losses:
            plt.figure(figsize=(8, 4))
            plt.plot(self.losses)
            plt.title("Training losses over time")
            plt.xlabel("Training step")
            plt.ylabel("Loss value")
            plt.show()
# isntantiate the class
loss_tracker = lossHistory()

model.train()

def standard_train_step(x, y):
    x = torch.from_numpy(x).float().to(device)
    y = torch.from_numpy(y).float().to(device)

    # clear the gradients
    optimizer.zero_grad()

    # feed the images into the model
    logits = model(x) 
    loss = loss_fn(logits, y)

    # backpropagation
    loss.backward()
    optimizer.step()

    return loss

# the training loop
step = 0
for epoch in range(params["num_epochs"]):
    for idx in tqdm(range(loader.get_train_size() // params["batch_size"])):
        # grap a barch of training data and propagate through the network
        x, y = loader.get_batch(params["batch_size"])
        loss = standard_train_step(x, y)
        loss_value = loss.detach().cpu().numpy()

        # record and plot the loss evo
        loss_tracker.add_loss(loss_value)

        if step % 200 == 0:
            print(f" loss : {loss_value:.4f} | step : {step}")
        step += 1

loss_tracker.plot()

# Evaluate the training perfomance
model.eval()
(batch_x, batch_y) = loader.get_batch(5000)
batch_x = torch.from_numpy(batch_x).float().to(device)
batch_y = torch.from_numpy(batch_y).float().to(device)

with torch.inference_mode():
    logits = model(batch_x)
    y_pred = torch.round(torch.sigmoid(logits))
    y_acc = (batch_y.squeeze() == y_pred.squeeze()).float().mean()

print(
    "Standard CNN acc on (potentially biased) training set: {:.4f}%".format(y_acc.item()*100)
)

# similar training results as the method I applied above so all good!

# Let's get from kaggle the Fitzpatrick ethny classification
### https://www.kaggle.com/datasets/vinitasilaparasetty/fitzpatrick-classification-by-ethnicity?select=fitz_undersampled_test_final.csv

import kagglehub

path = kagglehub.dataset_download("vinitasilaparasetty/fitzpatrick-classification-by-ethnicity")
print(path)

import os
import pandas as pd
print(os.listdir(path))
fairface_path = os.path.join(path, "fairface")
print(os.listdir(fairface_path))
ff = os.path.join(fairface_path, "fairface")
print(os.listdir(ff))
fff = os.path.join(ff, "train")
print(os.listdir(fff))
img_random = os.path.join(fff, "23080.jpg")

from PIL import Image
img = Image.open(img_random)
plt.imshow(img)
plt.show()

### Ok, we see the fairface images, but now in a vector form, so we need to make a custom dataset for this! Let's go!!!

# We need pil and torch transforms libs for this work!

import torchvision.transforms as transforms

# load the labels csv files too
train_df = pd.read_csv(os.path.join(path, "fitz_undersampled_train_final.csv"))

# load the image dir 
image_dir = os.path.join(path, "fairface/fairface/train")
print(os.listdir(image_dir))

# # Define a transform to resize ###and convert to tensor float
# transforms = transforms.Compose([
#     transforms.Resize((64, 64)), 
#     # transforms.ToTensor(), # convert to float tensor in [0, 1]
#     # transforms.Lambda(lambda x: x * 255) # Scale back to 255
# ])

# Loop through first 10 images above to test

def test_face(label, batch):
    img_size = (64, 64)
    img_list = []
    labels = []
    for _, row in train_df.head(batch).iterrows():
        #print(row)
        # get the path of the img from the label
        img_path = os.path.join(image_dir, row["file"]) 
        
        if not os.path.exists(img_path): # check for erros (missing images define in label but not exist)
            print(f"Missing file: {img_path}")
            continue # skip
            # found about 6 missin images
        # open and resize
        image = Image.open(img_path).convert("RGB").resize(img_size)

        # Convert to numpy array, keep values 0 - 255
        arr = np.array(image, dtype = np.uint8) # shape is (64, 64, 3)

        arr_chw = np.transpose(arr, (2, 0, 1)) # shape now is (3, 64, 64)

        img_list.append(arr_chw)
        labels.append(row[label])
    return img_list, labels

img_list, labels = test_face("race", 1000)
# convert list to vector or numpy array
img_vectors = np.array(img_list)
labels = np.array(labels)
img_vectors.shape
labels.shape

# load test dataset and plot examples
keys = ["Black", "White", "East Asian", "Latino_Hispanic", "Indian", "Southeast Asian",  "Middle Eastern"]
keys = ["Male", "Female"]

fig, axs = plt.subplots(1, len(keys), figsize=(18, 5))

for i, key in enumerate(keys):
    print(key)
    # Find the first image with this race
    idx = np.where(labels == key)[0]
    print(idx)
    if len(idx) > 0:
        img = img_vectors[idx[0]].transpose(1, 2, 0)  # back to (H,W,C) for plotting
        axs[i].imshow(img)
        axs[i].set_title(key, fontsize=12)
    axs[i].axis("off")
plt.show()

# See their occurencies
counts = [np.sum(labels == key) for key in keys]
# Plot bar chart
plt.figure(figsize=(10,6))
plt.bar(keys, counts, color='skyblue')
plt.xlabel('Labels')
plt.ylabel('Count')
plt.title('Count of elements in each label')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# PROCeed with evaluating this fairfaces
standard_classifier_prob_list = []

model.eval
with torch.inference_mode():
    for x in img_vectors:
        x = torch.from_numpy(np.array(x, dtype = np.float32)).to(device)
        x = x.unsqueeze(0)
        logits = model(x)
        probs = torch.sigmoid(logits)
        probs = torch.squeeze(probs, dim = -1)
        standard_classifier_prob_list.append(probs.cpu().numpy())

standard_classifier_prob = np.stack(standard_classifier_prob_list, axis = 0) # stacl to an array
standard_classifier_prob.shape
# yy = standard_classifier_prob.mean(axis=1)
# yy.shape
# xx = range(len(keys))
# plt.bar(xx, yy)
# plt.xticks(xx, keys)
# plt.ylim(max(0, yy.min() - np.ptp(yy) / 2.0), yy.max() + np.ptp(yy) / 2.0)
# plt.title("Standard classifier predictions")
# plt.show()
# # plot the prediction accuracies per demographic 
# # compare both raw and pred output

avg_probs = []
raw_counts = []
raw_counts_prob = []
for key in keys:
    indices = np.where(labels == key)[0] # get an array of key in labels dataset
    raw_counts.append(len(indices)) # count the occurence of each key in the label dataset
    indices_prob = len(indices)/1000
    raw_counts_prob.append(indices_prob)
    if len(indices) > 0: # if found in label
        avg_prob = np.mean(standard_classifier_prob[indices])
    else:
        avg_prob = 0
    avg_probs.append(avg_prob)
# Plotting
x = np.arange(len(keys))
width = 0.35
fig, ax1 = plt.subplots(figsize=(12,6))
# Bar plot for raw counts
rects1 = ax1.bar(x - width/2, raw_counts_prob, color='skyblue')
ax1.set_ylabel('Count')
ax1.set_xticks(x)
ax1.set_xticklabels(keys, rotation=45)
# Create a second y-axis for average probabilities
#ax2 = ax1.twinx()
rects2 = ax1.bar(x + width/2, avg_probs, width, color='salmon')
#ax1.set_ylabel('Average Predicted Probability')
# Title and legend
fig.suptitle('Raw Label Counts and Average Predicted Probabilities per Label')
fig.legend(loc='upper right')
plt.tight_layout()
plt.show()

### What happens here is that we take tha true labels positions in the label dataset called indices
### this position is infered in the predicted positions and the mean of the values are calculated for each positions of each label
### So we can see the probability of the predicted faces per ethnicity


################################### VARIATIONAL AUTOENCODER (VAE) for leaning laten structrue
#### The prediction is biased becasue most of the images provided for the training are biased too like mostly white
#### reson while the model predicts mostly white ethnicity
#### We can mitigate this my letting the model learn deeply all the features in an unbiased on supervised manner.
#### So the prediction will be by the learn features not according to the majority labeled whites for example
### If certain features, such as dark skin or hats, are rare in CelebA, the model may end up biased 
### against these as a result of training with a biased dataset.
### That is to say, its classification accuracy will be worse on faces that have under-represented features.


### Our goal is to train a debiased version of this classifier 
### one that accounts for potential disparities in feature representation within the training data
### Specifically, to build a debiased facial classifier, we'll train a model that learns a
### representation of the underlying latent space to the face training data
### The model then uses this information to mitigate unwanted biases by 
### sampling faces with rare features, like dark skin or hats, more frequently during training
### model can learn an encoding of the latent features in the face data in an entirely unsupervised way


######## Model System ###################################################################
#
#           encoder   mean vector 
#                   /             \                           Decoder
#  input -> netwoek                 sampled latent vector ->  Network  -> Output image
#                   \             /                           (deconv)
#                     std vector 
#            (conv)
#
###########################################################################################

## loss function: means and standard deviation are constrain to approximately follow a unit gausian.
## These are learned params
## the decoder uses this params to output a reconstruction to closely match the input
## both are factored into the loss computation :
### latent loss: measures how closely the learned latent variables match a unit gaussian & def by KL divergence
### reconstruction loss: measures how accurately the reconstructured outputs match the input 

### Defining the VAE loss function ###

""" Function to calculate VAE loss given:
      an input x,
      reconstructed output x_recon,
      encoded means mu,
      encoded log of standard deviation logsigma,
      weight parameter for the latent loss kl_weight
"""
def vae_loss_function(x, x_recon, mu, logsigma, kl_weight=0.0005):
    # TODO: Define the latent loss. Note this is given in the equation for L_{KL}
    # in the text block directly above
    #latent_loss = 0.5 * np.sum(logsigma + mu**2 - 1 - np.log(logsigma, dim = 1))
    latent_loss = 0.5 * torch.sum(torch.exp(logsigma) + mu**2 - 1 - logsigma)
    #latent_loss = torch.mean(latent_loss)  #sum over laten dim=1 only and average over batch
    ### mu is the mean vector and sigma the log variance vector

    # TODO: Define the reconstruction loss as the mean absolute pixel-wise
    # difference between the input and reconstruction. Hint: you'll need to
    # use torch.mean, and specify the dimensions to reduce over.
    # For example, reconstruction loss needs to average
    # over the height, width, and channel image dimensions.
    # https://pytorch.org/docs/stable/generated/torch.mean.html
    #reconstruction_loss = F.l1_loss(x_recon, x, reduction="mean")
    reconstruction_loss = torch.mean(torch.abs(x - x_recon))

    # TODO: Define the VAE loss. Note this is given in the equation for L_{VAE}
    # in the text block directly above
    vae_loss = kl_weight*latent_loss + reconstruction_loss

    return vae_loss

### VAE Reparameterization ###

"""Reparameterization trick by sampling from an isotropic unit Gaussian.
# Arguments
    z_mean, z_logsigma (tensor): mean and log of standard deviation of latent distribution (Q(z|X))
# Returns
    z (tensor): sampled latent vector
"""
def sampling(z_mean, z_logsigma):
    # Generate random noise with the same shape as z_mean, sampled from a standard normal distribution (mean=0, std=1)
    eps = torch.randn_like(z_mean)

    # # TODO: Define the reparameterization computation!
    # # Note the equation is given in the text block immediately above.
    z_std = torch.exp(0.5 * z_logsigma)
    z = z_mean + z_std * eps

    return z

######## Debiasing variational autoencoder (DB-VAE)
import torch
import torch.nn.functional as F

def debiasing_loss_function(x, x_pred, y, y_logit, mu, logsigma, kl_weight=0.0005):
    """
    Loss function for DB-VAE.
    
    Parameters:
        x (torch.Tensor): Original input
        x_pred (torch.Tensor): Reconstructed input
        y (torch.Tensor): True labels (0 = not face, 1 = face)
        y_logit (torch.Tensor): Predicted logits for face classification
        mu (torch.Tensor): Latent mean
        logsigma (torch.Tensor): Latent log variance
        kl_weight (float): Weight for KL divergence term

    Returns:
        total_loss (torch.Tensor): DB-VAE total loss
        classification_loss (torch.Tensor): Classification loss
    """
    # VAE loss
    vae_loss = vae_loss_function(x, x_pred, mu, logsigma, kl_weight=kl_weight)

    # Classification loss (binary cross-entropy with logits)
    classification_loss = F.binary_cross_entropy_with_logits(y_logit, y.float(), reduction="none")

    # Indicator for face samples
    face_indicator = (y == 1.0).float()

    # Apply classification loss only on face samples
    classification_loss = classification_loss * face_indicator

    # Total DB-VAE loss (mean over batch)
    total_loss = torch.mean(vae_loss + classification_loss)

    # Mean classification loss (just for monitoring)
    classification_loss = torch.mean(classification_loss)

    return total_loss, classification_loss

### Define the decoder portion of the DB-VAE ###

n_filters = 12  # base number of convolutional filters, same as standard CNN
latent_dim = 100  # number of latent variables


def make_face_decoder_network(latent_dim=100, n_filters=12):
    """
    Function builds a face-decoder network.

    Args:
        latent_dim (int): the dimension of the latent representation
        n_filters (int): base number of convolutional filters

    Returns:
        decoder_model (nn.Module): the decoder network
    """

    class FaceDecoder(nn.Module):
        def __init__(self, latent_dim, n_filters):
            super(FaceDecoder, self).__init__()

            self.latent_dim = latent_dim
            self.n_filters = n_filters

            # Linear (fully connected) layer to project from latent space
            # to a 4 x 4 feature map with (6*n_filters) channels
            self.linear = nn.Sequential(
                nn.Linear(latent_dim, 4 * 4 * 6 * n_filters), nn.ReLU()
            )

            # Convolutional upsampling (inverse of an encoder)
            self.deconv = nn.Sequential(
                # [B, 6n_filters, 4, 4] -> [B, 4n_filters, 8, 8]
                nn.ConvTranspose2d(
                    in_channels=6 * n_filters,
                    out_channels=4 * n_filters,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                ),
                nn.ReLU(),
                # [B, 4n_filters, 8, 8] -> [B, 2n_filters, 16, 16]
                nn.ConvTranspose2d(
                    in_channels=4 * n_filters,
                    out_channels=2 * n_filters,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                ),
                nn.ReLU(),
                # [B, 2n_filters, 16, 16] -> [B, n_filters, 32, 32]
                nn.ConvTranspose2d(
                    in_channels=2 * n_filters,
                    out_channels=n_filters,
                    kernel_size=5,
                    stride=2,
                    padding=2,
                    output_padding=1,
                ),
                nn.ReLU(),
                # [B, n_filters, 32, 32] -> [B, 3, 64, 64]
                nn.ConvTranspose2d(
                    in_channels=n_filters,
                    out_channels=3,
                    kernel_size=5,
                    stride=2,
                    padding=2,
                    output_padding=1,
                ),
            )

        def forward(self, z):
            """
            Forward pass of the decoder.

            Args:
                z (Tensor): Latent codes of shape [batch_size, latent_dim].

            Returns:
                Tensor of shape [batch_size, 3, 64, 64], representing
                the reconstructed images.
            """
            x = self.linear(z)  # [B, 4*4*6*n_filters]
            x = x.view(-1, 6 * self.n_filters, 4, 4)  # [B, 6n_filters, 4, 4]

            # Upsample through transposed convolutions
            x = self.deconv(x)  # [B, 3, 64, 64]
            return x

    return FaceDecoder(latent_dim, n_filters)

class DB_VAE(nn.Module):
    def __init__(self, latent_dim=100):
        super(DB_VAE, self).__init__()
        self.latent_dim = latent_dim

        # Define the number of outputs for encode and decoder
        self.encoder = make_standard_classifier(n_outputs=2 * latent_dim + 1)
        self.decoder = make_face_decoder_network()

    # Encode input into classifier logit, mean, log variance
    def encode(self, x):
        #print(f"dbae.encoder stage: {x.shape}")
        encoder_output = self.encoder(x)

        # First output: classification prediction
        y_logit = encoder_output[:, 0].unsqueeze(-1)

        # Next latent_dim outputs: mean
        z_mean = encoder_output[:, 1 : self.latent_dim + 1]

        # Remaining latent_dim outputs: log variance
        z_logsigma = encoder_output[:, self.latent_dim + 1 :]

        return y_logit, z_mean, z_logsigma

    # VAE reparameterization trick
    def reparameterize(self, z_mean, z_logsigma):
        z = sampling(z_mean, z_logsigma)
        return z

    # Decode latent vector into reconstruction
    def decode(self, z):
        reconstruction = self.decoder(z)
        return reconstruction

    # Forward pass: x → encode → reparameterize → decode
    def forward(self, x):
        y_logit, z_mean, z_logsigma = self.encode(x)

        # Sample latent vector
        z = self.reparameterize(z_mean, z_logsigma)

        # Reconstruct input
        recon = self.decode(z)

        return y_logit, z_mean, z_logsigma, recon

    # Classifier head only
    def predict(self, x):
        y_logit, _, _ = self.encode(x)
        return y_logit


# Instantiate DB-VAE
dbvae = DB_VAE(latent_dim=latent_dim)
# dummy_input = torch.randn(1, 3, 64, 64)
# dbvae(dummy_input)  # run on CPU to initialize parameters
dbvae = dbvae.to(device)


# Let's define a funciton to return the means for an input image batch

def get_latent_mu(images, dbvae, batch_size=64):
    dbvae.eval()
    all_z_mean = []

    # If images is NumPy, convert once outside the loop
    #images_t = torch.from_numpy(images).float()
    images_t = images

    with torch.inference_mode():
        for start in range(0, len(images_t), batch_size):
            end = start + batch_size
            batch = images_t[start:end]
            #batch.shape
            batch = batch.to(device).float()#.permute(0, 3, 1, 2)
            #batch.dtype
            # Forward pass on this chunk only
            _, z_mean, _, _ = dbvae(batch)
            all_z_mean.append(z_mean.cpu())

    # Concatenate all partial z_mean
    z_mean_full = torch.cat(all_z_mean, dim=0)  # shape [N, latent_dim]
    mu = z_mean_full.numpy()  # convert to NumPy if needed
    return mu




# # Define the resampling algorithm that db-vae uses to balance the training set 
# # by upweighting the underpresented regions of the latent space

# def get_latent_mu(images, dbvae):
#     """
#     Helper function: pass images through DB-VAE encoder and return latent means.
#     """
#     images = torch.HalfTensor(images).to(device)
#     dbvae.eval()
#     with torch.no_grad():
#         _, mu, _ = dbvae.encode(images)
#     return mu.cpu().numpy()


def get_training_sample_probabilities(images, dbvae, bins=10, smoothing_fac=0.001):
    """
    Recomputes sampling probabilities for images in a batch
    based on latent space distribution.

    Args:
        images (torch.Tensor): batch of images [B, C, H, W]
        dbvae (DB_VAE): trained DB-VAE model
        bins (int): number of histogram bins per latent dim
        smoothing_fac (float): smoothing factor for histogram densities

    Returns:
        np.ndarray: normalized sampling probabilities [B]
    """
    print("Recomputing the sampling probabilities")

    # Get latent means for the batch
    mu = get_latent_mu(images, dbvae)

    # Initialize probabilities
    training_sample_p = np.zeros(mu.shape[0], dtype=np.float64)

    # Loop over each latent dimension
    for i in range(mu.shape[1]):
        latent_distribution = mu[:, i]

        # Histogram density estimation
        hist_density, bin_edges = np.histogram(
            latent_distribution, density=True, bins=bins
        )

        # Expand edges for digitization
        bin_edges[0] = -float("inf")
        bin_edges[-1] = float("inf")

        # Assign each sample to a histogram bin
        bin_idx = np.digitize(latent_distribution, bin_edges)

        # Smooth density function
        hist_smoothed_density = hist_density + smoothing_fac
        hist_smoothed_density /= np.sum(hist_smoothed_density)

        # Invert density → rare regions get higher probability
        p = 1.0 / (hist_smoothed_density[bin_idx - 1])

        # Normalize probabilities for this latent dim
        p /= np.sum(p)

        # Update final sampling probabilities by taking the max
        training_sample_p = np.maximum(training_sample_p, p)

    # Final normalization across samples
    training_sample_p /= np.sum(training_sample_p)

    return training_sample_p



# define a function to plot original vs reconstructed image

def plot_sample(x, reconstructions):
    """
    Plot original and reconstructed images side by side.
    
    Args:
        x (torch.Tensor): Input batch [B, C, H, W]
        y (torch.Tensor): Labels (not used here, but could be shown)
        model (nn.Module): DB-VAE model
        num_samples (int): Number of samples to display
    """
  
    img_recon = reconstructions.detach().to('cpu')

    img_recon = img_recon.cpu().numpy()
    
    _, axs = plt.subplots(4, 16, figsize=(24, 6))
    axs = axs.flatten()
    n = len(x)
    for i in range(n):
        orig_img = x[i].transpose(1, 2, 0)
        axs[i].imshow(orig_img)
        axs[i].axis('off')
        if i == 0:
            axs[i].set_title('Originals')
        im_recon = img_recon[i].transpose(1, 2, 0)
        im_recon = np.clip(im_recon, 0, 255).astype("uint8")
        axs[i + n].imshow(im_recon)
        axs[i + n].axis('off')
        if i == 0:
            axs[i + n].set_title('Reconstructed')
    # Hide any unused subplots if total > 64
    for idx in range(2 * n, len(axs)):
        axs[idx].axis('off')
    plt.tight_layout()
    plt.show()

    # ff.shape
    # ff = ff.detach().to("cpu")
    # ff = ff.cpu().numpy()
    # # ff = np.array(ff)
    # plt.figure(figsize=(4,4))
    # plt.imshow(ff[14].transpose(1, 2, 0))
    # plt.show()




# Training the DB-VAE

# Hyperparameters
params = dict(
    batch_size=32,
    learning_rate=5e-4,
    latent_dim=100,
    num_epochs=5,  # DB-VAE needs slightly more epochs to train
)


# Instantiate DB-VAE and optimizer
dbvae = DB_VAE(params["latent_dim"]).to(device)
optimizer = torch.optim.Adam(dbvae.parameters(), lr=params["learning_rate"])



def debiasing_train_step(x, y):
    optimizer.zero_grad()

    # Forward pass
    y_logit, z_mean, z_logsigma, x_recon = dbvae(x)

    # DB-VAE loss (reconstruction + KL + classification)
    loss, class_loss = debiasing_loss_function(
        x, x_recon, y, y_logit, z_mean, z_logsigma
    )

    # Backprop
    loss.backward()
    optimizer.step()

    return loss, x_recon



# Get all training faces (dataset utility)
all_train_faces = loader.get_train_size()
#(test_images, test_labels) = loader.get_batch(all_train_faces)
#all_faces = loader.get_all_train_faces()
all_faces = loader.get_batch(all_train_faces)
all_faces = all_faces[0]
all_faces = torch.from_numpy(all_faces).float()
all_faces.dtype


# Rewrite a probability sampling dataloader

path = "train_face.h5"
class TrainingDatasetLoaderVAE:
    def __init__(self, path_to_training_data, channels_last = False):
        self.path = path_to_training_data
        self.channels_last = channels_last

        # load data
        with h5py.File(path_to_training_data, "r") as f: 
            self.images = f["images"][:]
            if "labels" in f.keys():
                self.labels = f["labels"][:]
            else:
                print("labels not present")
        
        print(f"Locked {len(self.images)} training examples")

        # handle channel format
        if not channels_last and len(self.images.shape) == 4:
            # If format is NHWC → convert to NCHW
            if self.images.shape[-1] in (1, 3):  # channels at the end
                self.images = np.transpose(self.images, (0, 3, 1, 2))

    # sample data
    def get_train_size(self):
        return len(self.images)
    
    def get_batch(self, batch_size, p_pos = None):
        """
        Returns a batch of images and labels.
        If p_pos is provided, sampling is done following p_pos(probability)
        """
        
        if p_pos is not None:
            # Ensures prob sums to 1
            p_pos = p_pos / np.sum(p_pos)
            indices = np.random.choice(len(self.images), batch_size, replace = False, p = p_pos)
        else:
            indices = np.random.choice(len(self.images), batch_size, replace = False)

        batch_images = self.images[indices]
        batch_labels = self.labels[indices]
        return batch_images, batch_labels

loader_vae = TrainingDatasetLoaderVAE(path, channels_last=False)
val = loader_vae.get_train_size()




# Training loop
step = 0
for i in tqdm(range(params["num_epochs"]), desc = "Training models (pobability)"):
    #IPython.display.clear_output(wait=True)
    print("Starting epoch {}/{}".format(i + 1, params["num_epochs"]))

    # Recompute sampling probabilities (debiasing)
    p_faces = get_training_sample_probabilities(all_faces, dbvae)

    # Mini-batch loop
    for j in tqdm(range(loader.get_train_size() // params["batch_size"]), desc = "loading data in batches"):
        # Load a batch of training data
        # p_pos is weigthet sampling 
        # without it we have uniform random sampling, with it is probability sampling
        (x, y) = loader_vae.get_batch(params["batch_size"], p_pos=p_faces)
        img_to_plot = x # send to plot without moving to gpu
        x = torch.from_numpy(x).float().to(device)
        y = torch.from_numpy(y).float().to(device)

        # Optimize
        loss, x_recon = debiasing_train_step(x, y)
        loss_value = loss.detach().cpu().numpy()
        print("loss", loss_value, step)
        
        # Visualize progress
        if j % 4000 == 0:
             # Forward pass to get reconstructions
            plot_sample(img_to_plot, x_recon)


        step += 1

# x.dtype
# x_recon.dtype
# ff = x_recon
# plt.subplots(1, 1, figsize=(8, 8))
# img = ff[28].permute(1, 2, 0).detach().cpu().numpy()
# img = np.clip(img, 0, 255).astype("uint8")
# plt.imshow(img)
# plt.show()

