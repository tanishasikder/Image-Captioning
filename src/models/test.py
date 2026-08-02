import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader, random_split
import os
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Subset, DataLoader
import numpy as np
#hugging face
from transformers import AutoTokenizer
import random
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from subtitle_generator import tester

train_losses, val_losses, train_accuracies, val_accuracies = tester()

plt.figure(figsize=(12, 5))


# Error below ValueError: x and y must have same first dimension, but have shapes (1,) and (88,)
# Plot Loss Curves
plt.subplot(1, 2, 1)
plt.plot(np.array(train_accuracies), 'b-', label='Train Loss')
plt.plot(np.array(val_accuracies), 'r-', label='Val Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot Accuracy Curves
plt.subplot(1, 2, 2)
plt.plot(torch.stack(train_losses).detach().numpy(), 'b-', label='Train Acc')
plt.plot(torch.stack(val_losses).detach().numpy(), 'r-', label='Val Acc')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()
