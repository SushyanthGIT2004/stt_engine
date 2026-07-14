# plot_training.py
import torch
import matplotlib.pyplot as plt

ckpt = torch.load('stt_best_model.pt', map_location='cpu')
history = ckpt['history']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history['train_loss'], label='Train Loss')
ax1.plot(history['val_loss'], label='Val Loss')
ax1.set_title('Training Loss')
ax1.set_xlabel('Epoch')
ax1.legend()

ax2.plot([c*100 for c in history['val_cer']])
ax2.set_title('Character Error Rate (%)')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('CER %')

plt.tight_layout()
plt.savefig('training_curve.png', dpi=150)
print("Saved → training_curve.png")