# test_demo.py
import torch
import sys
sys.path.append('.')
from stt_train import Vocabulary, AudioPreprocessor, STTModel, greedy_decode

vocab = Vocabulary()
preprocessor = AudioPreprocessor()

# Load model
ckpt = torch.load('stt_best_model.pt', map_location='cpu')
model = STTModel(vocab_size=len(vocab))
model.load_state_dict(ckpt['model_state'])
model.eval()

# Synthetic audio matching training distribution
waveform = torch.randn(1, int(16000 * 3.0)) * 0.1
mel = preprocessor.process(waveform).unsqueeze(0)
length = torch.tensor([mel.size(1)])

with torch.no_grad():
    log_probs, out_lens = model(mel, length)

pred = greedy_decode(log_probs, out_lens, vocab)
print(f"Prediction: '{pred[0]}'")
print(f"Expected style: 'the quick brown fox...'")