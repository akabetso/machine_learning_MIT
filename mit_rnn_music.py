## Here we introduce pytorch with music generation using RNN

# get libraries and dependencies (no get them when needed so you know who is doing what)

import torch
import torch.nn as nn
import torch.optim as optim

# Get the dataset. 
### Dataset is embeded in the mitdeeplearning library, so install the package
import mitdeeplearning as mdl
import requests
import time # this is needed for the mitdeeplearning

from datasets import load_dataset

dataset = load_dataset("sander-wood/irishman", split="train")
dataset.shape
print("Total train songs:", len(dataset))
# Inspect one example
print("Example tune:\n", dataset[0])
print(dataset.column_names)

## The dataset has been downloaded from hugging face, but we need only the tuens or notations
songs = dataset["abc notation"]
len(songs)
songs[0]

# Convert and play one song
import subprocess
from music21 import converter

def play_song(abc_notation: str, soundfont: str, midi_file="temp.mid", wav_file="temp.wav"):
    # Convert ABC to MIDI
    stream = converter.parse(abc_notation, format="abc")
    stream.write("midi", fp=midi_file)
    
    # Use fluidsynth to convert MIDI → WAV
    subprocess.run(["fluidsynth", "-ni", soundfont, midi_file, "-F", wav_file, "-r", "44100"])
    print(f"WAV file saved to {wav_file}")

### sound fonts downloaded from here: https://musical-artifacts.com/artifacts/3001
soundfont = "MS_Basic.sf2"
play_song(songs[0], soundfont, "temp.mid", "temp.wav")

### Sound converted now listen to it with mac afplay
import os
def play_audio_macos(file_path):
    if os.path.exists(file_path):
        subprocess.run(["afplay", file_path])
        print(f"Playing {file_path}")
    else:
        print(f"File not found: {file_path}")

# Usage
play_audio_macos("temp.wav")

### All gooodddd!!!
#Now join all the songs to a single str that contains all the songs
songs_joined = "\n\n".join(songs)
len(songs_joined)
len(songs)
songs_joined[0] # Ok! I see, each character becomes a note

# Find all unique characters in the songs
vocab = sorted(set(songs_joined))
print(f"unique characters are of length : {len(vocab)}")

# Now let us process the dataset for the learning task

### The goal here is to train rnn to learn patterns in abc music. 
### Then use ths model to predict a new piece of music based on learn information

### What we're really doing here is giving this model a piece of character or a sequence of characters.
### what is the most probable next character? will trian the model to perform this task

### So to achieve this, we will input a sequence of characters ot the model, train the model to predict the output
### or following character at each time step. rnn maintains an internal state that depends on previous seen elements.
### So all seen elements will be taking into acc.

# First, Vectorize the text: numerical representation of our text-based dataset.
### We will generate tow look up tables to do this: one that maps characters to numbers and the second that maps the reverse.
### take into account that we just identified the unique character present in the text. make it simpler

# Define a numerical representation of text
char2idx = {u : i for i, u in enumerate(vocab)}

# Now the reverse from indices to characters
import numpy as np
idx2char = np.array(vocab)
idx2char[93]

for char, _ in zip(char2idx, range(20)):
    print('{:4s}: {:3d},'.format(repr(char), char2idx[char]))
print('  ...\n}')

def vectorized_string(string):
    string_list = []
    for _, u in enumerate(string):
        if u in char2idx:
            string_list.append(char2idx[u])
    return string_list

vectorized_songs= np.array(vectorized_string(songs_joined))
len(vectorized_songs)

songs_joined[0:10]
vectorized_songs[0:10]
tt = sorted(set(vectorized_songs))
len(tt)
len(vocab)
### all good the unique length of both vocab and numerical are same 95

# See the mappings of the first characters
print ('{} ---- characters mapped to int ----> {}'.format(repr(songs_joined[:10]), vectorized_songs[:10]))
# check that vectorized_songs is a numpy array
assert isinstance(vectorized_songs, np.ndarray), "returned result should be a numpy array"

### all good, create training examples and targets
### So here, we need to devide into examples sequences to be used durint trainping
### predicting next character from the previous. 
### input sequence takes the form seq_len same for target
### text will be broken into seq_len+1
### if seq_len is 4, then text is hello, input is hell and target is ello.

# make batch def to create training examples
def get_batch(vectorized_songs, seq_len, batch_size):
    n = vectorized_songs.shape[0] -1
    idx = np.random.choice(n - seq_len, batch_size) # randomly choose the starting indices

    input_batch = [vectorized_songs[i : i + seq_len] for i in idx]
    output_batch = [vectorized_songs[i + 1 : i + seq_len + 1] for i in idx]

    # convert the inputs/outputs batches to tensors
    x_batch = torch.tensor(input_batch, dtype=torch.long)
    y_batch = torch.tensor(output_batch, dtype=torch.long)

    return x_batch, y_batch

# test function is working well
test_args = (vectorized_songs, 10, 2)
x_batch, y_batch = get_batch(*test_args)
assert x_batch.shape == (2, 10), "x_batch shape is incorrect"
assert y_batch.shape == (2, 10), "y_batch shape is incorrect"
print("Batch function works correctly!")
x_batch
y_batch

# Now the recurrent neural network
### lets build an rnn for this job. train on input, predict output

### the model will be based on lstm long short term memory
### state vector to maintain information on temp relationship b/w consercutive characters
### output fed to linear layer, softmax over each character to get/pred the next character

# RNN model
if torch.backends.mps.is_available():
    device = "mps"
else: devide = "cpu"
class lstmModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super(lstmModel, self).__init__()
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first = True)

        self.fc = nn.Linear(hidden_size, vocab_size)

    def init_hidden(self, batch_size, device):
        # Initialize hidden state and cell state with zeros
        return (torch.zeros(1, batch_size, self.hidden_size).to(device),
                torch.zeros(1, batch_size, self.hidden_size).to(device))

    def forward(self, x, state=None, return_state=False):
        x = self.embedding(x)

        if state is None:
            state = self.init_hidden(x.size(0), x.device)
        out, state = self.lstm(x, state)

        out = self.fc(out)
        return out if not return_state else (out, state)

# isntantiate the model
vocab_size = len(vocab)
embedding_dim = 256
hidden_size = 1024
batch_size = 8

model = lstmModel(vocab_size, embedding_dim, hidden_size).to(device)
print(model)

# Test the rnn model
### run a few simple checks on model to see if it works
x, y = get_batch(vectorized_songs, seq_len = 100, batch_size = 32)
x.shape
x, y = x.to(device), y.to(device)

pred = model(x)
# we have a predictable output, all goood!

# argmax is not the best yet because it can be stuck in repitive loop
sampled_indices = torch.multinomial(torch.softmax(pred[0], dim=-1), num_samples=1)
sampled_indices = sampled_indices.squeeze(-1).cpu().numpy()
sampled_indices

# let's decdoe this to see the text predicted
print("Input: \n", repr("".join(idx2char[x[0].cpu()])))
print("Next Char Predictions: \n", repr("".join(idx2char[sampled_indices])))


# Training the model
cross_entropy = nn.CrossEntropyLoss()  # instantiate the loss function
def compute_loss(labels, logits):
    """
    Inputs:
      labels: (batch_size, sequence_length)
      logits: (batch_size, sequence_length, vocab_size)
    Output:
      loss: scalar cross entropy loss over the batch and sequence length
    """
    # Flatten labels to shape (B * L,)
    batched_labels = labels.view(-1)
    # Flatten logits to shape (B * L, V)
    batched_logits = logits.view(-1, logits.size(2))
    # Compute cross-entropy loss
    loss = cross_entropy(batched_logits, batched_labels)
    return loss

### compute the loss on the predictions from the untrained model from earlier. ###
y.shape  # (batch_size, sequence_length)
pred.shape  # (batch_size, sequence_length, vocab_size)

# Compute the loss using the true next characters from the example batch and the predictions from the untrained model
example_batch_loss = compute_loss(y, pred)

print(f"Prediction shape: {pred.shape} # (batch_size, sequence_length, vocab_size)")
print(f"scalar_loss:      {example_batch_loss.mean().item()}")

### Hyperparameter setting and optimization ###

vocab_size = len(vocab)

# Model parameters:
params = dict(
  num_training_iterations = 3000,  # Increase this to train longer
  batch_size = 8,  # Experiment between 1 and 64
  seq_length = 100,  # Experiment between 50 and 500
  learning_rate = 5e-3,  # Experiment between 1e-5 and 1e-1
  embedding_dim = 256,
  hidden_size = 1024,  # Experiment between 1 and 2048
)

# Checkpoint location:
checkpoint_dir = './training_checkpoints'
checkpoint_prefix = os.path.join(checkpoint_dir, "my_ckpt")
os.makedirs(checkpoint_dir, exist_ok=True)

import comet_ml
### Create a Comet experiment to track our training run ###

COMET_API_KEY = "Woi6qQq5QXK64eA7dKjuATnQE"
def create_experiment():
  # end any prior experiments
  if 'experiment' in locals():
    experiment.end()

  # initiate the comet experiment for tracking
  experiment = comet_ml.Experiment(
                  api_key=COMET_API_KEY,
                  project_name="6S191_Lab1_Part2")
  # log our hyperparameters, defined above, to the experiment
  for param, value in params.items():
      experiment.log_parameter(param, value)
  experiment.flush()

  return experiment

### Define optimizer and training operation ###

'''Instantiate a new lstmModel model for training using the hyperparameters created above.'''
model = lstmModel(
    vocab_size,
    params["embedding_dim"],
    params["hidden_size"]
)

# Move the model to the GPU
model.to(device)

'''Instantiate an optimizer with its learning rate. Try using the Adam optimizer to start.'''
optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])

def train_step(x, y):
    # Set the model's mode to train
    model.train()

    # Zero gradients for every step
    optimizer.zero_grad()

    # Forward pass: feed the current input into the model and generate predictions
    y_hat = model(x)

    # Compute the loss
    loss = compute_loss(y, y_hat)

    # Backward pass: compute gradients and update parameters
    loss.backward()
    optimizer.step()
    return loss

##################
# Begin training!#
##################

history = []
experiment = create_experiment()


# ...existing code...

import matplotlib.pyplot as plt

##################
# Begin training!#
##################

from tqdm import tqdm

if hasattr(globals(), 'tqdm'):
    progress = tqdm(range(params["num_training_iterations"]))
else:
    progress = range(params["num_training_iterations"])

for iter in progress:
    # Grab a batch and propagate it through the network
    x_batch, y_batch = get_batch(vectorized_songs, params["seq_length"], params["batch_size"])

    # Convert numpy arrays to PyTorch tensors
    x_batch = torch.tensor(x_batch, dtype=torch.long).to(device)
    y_batch = torch.tensor(y_batch, dtype=torch.long).to(device)

    # Take a train step
    loss = train_step(x_batch, y_batch)

    # Log the loss to the Comet interface
    experiment.log_metric("loss", loss.item(), step=iter)

    # Update the progress bar and visualize within notebook
    history.append(loss.item())
    if iter % 50 == 0:
        print(f"Iteration {iter}, Loss: {loss.item()}")

    # Save model checkpoint
    if iter % 100 == 0:
        torch.save(model.state_dict(), checkpoint_prefix)

# Save the final trained model
torch.save(model.state_dict(), checkpoint_prefix)
experiment.flush()

# Plot the loss history after training
plt.plot(history)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Training Loss History')
plt.show()
# ...existing code...

# Generate music using the RNN model

### Prediction of a generated song ###

def generate_text(model, start_string, generation_length=1000):
    # Evaluation step (generating ABC text using the learned RNN model)

    # Convert the start string to numbers (vectorize)
    input_idx = [char2idx[s] for s in start_string]
    input_idx = torch.tensor([input_idx], dtype=torch.long).to(device)

    # Initialize the hidden state
    state = model.init_hidden(input_idx.size(0), device)

    # Empty string to store our results
    text_generated = []
    if hasattr(tqdm, '_instances'):
        tqdm._instances.clear()

    for i in tqdm(range(generation_length)):
        # Evaluate the inputs and generate the next character predictions
        predictions, state = model(input_idx, state, return_state=True)

        # Remove the batch dimension
        predictions = predictions[:, -1, :]  # (batch, vocab_size)

        # Use a multinomial distribution to sample over the probabilities
        probs = torch.softmax(predictions, dim=-1)
        input_idx = torch.multinomial(probs, num_samples=1)

        # Add the predicted character to the generated text!
        next_char = idx2char[input_idx.item()]
        text_generated.append(next_char)

        # Prepare input for next iteration
        input_idx = input_idx.view(1, 1)

    return start_string + ''.join(text_generated)

# Use the model and the function defined above to generate ABC format text of length 1000!
# As you may notice, ABC files start with "X" - this may be a good start string.
generated_text = generate_text(model, start_string="X", generation_length=1000)
print(generated_text)


# ...existing code...

from scipy.io.wavfile import write

# Split the generated text into individual songs using the "X:" marker (start of each ABC song)
def extract_song_snippet(generated_text):
    # Each song in ABC notation starts with "X:"
    songs = generated_text.split('\nX:')
    # Add back the "X:" to each except the first (if it starts with X: already)
    songs = [s if i == 0 and s.startswith('X:') else 'X:' + s for i, s in enumerate(songs) if s.strip()]
    return songs

generated_songs = extract_song_snippet(generated_text)

for i, song in enumerate(generated_songs):
    try:
        # Synthesize the waveform from a song
        play_song(song, soundfont, midi_file=f"gen_{i}.mid", wav_file=f"gen_{i}.wav")

        # Play the generated song (optional)
        play_audio_macos(f"gen_{i}.wav")

        # Save your song to the Comet interface
        experiment.log_asset(f"gen_{i}.wav")
        print(f"Generated and logged song {i}: gen_{i}.wav")
    except Exception as e:
        print(f"Could not generate or play song {i}: {e}")

experiment.end()