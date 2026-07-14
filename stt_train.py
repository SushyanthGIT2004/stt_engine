"""
stt_train.py — Training script with proper checkpoint saving
Run this to train and save your model weights.
Usage: python3 stt_train.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import time
import json
import os

# ─────────────────────────────────────────
# VOCABULARY
# ─────────────────────────────────────────

class Vocabulary:
    def __init__(self):
        self.chars = [' ', "'", 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i',
                      'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't',
                      'u', 'v', 'w', 'x', 'y', 'z']
        self.blank_token = '<BLANK>'
        self.pad_token   = '<PAD>'

        self.char_to_idx = {c: i + 1 for i, c in enumerate(self.chars)}
        self.char_to_idx[self.blank_token] = 0
        self.char_to_idx[self.pad_token]   = len(self.char_to_idx)
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}

    def text_to_indices(self, text):
        text = text.lower().strip()
        return [self.char_to_idx.get(c, self.char_to_idx[' ']) for c in text]

    def indices_to_text(self, indices):
        return ''.join(self.idx_to_char.get(i, '') for i in indices)

    def __len__(self):
        return len(self.char_to_idx)


# ─────────────────────────────────────────
# AUDIO PREPROCESSOR
# ─────────────────────────────────────────

class AudioPreprocessor:
    def __init__(self, sample_rate=16000, n_mels=80, n_fft=400, hop_length=160):
        self.sample_rate = sample_rate
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft,
            hop_length=hop_length, n_mels=n_mels, normalized=True
        )

    def process(self, waveform, sample_rate=None):
        if sample_rate and sample_rate != self.sample_rate:
            waveform = torchaudio.transforms.Resample(sample_rate, self.sample_rate)(waveform)
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-9)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        return mel.transpose(0, 1)  # (time, n_mels)


# ─────────────────────────────────────────
# AUGMENTATION  (Mac-safe — no time-stretch)
# ─────────────────────────────────────────

class SpecAugment(nn.Module):
    def __init__(self, freq_mask=27, time_mask=50, n_freq=2, n_time=2):
        super().__init__()
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.n_freq = n_freq
        self.n_time = n_time

    def forward(self, mel):          # mel: (time, freq)
        mel = mel.clone()
        T, F = mel.shape
        for _ in range(self.n_freq):
            f = np.random.randint(0, self.freq_mask)
            f0 = np.random.randint(0, max(1, F - f))
            mel[:, f0:f0+f] = 0
        for _ in range(self.n_time):
            t = np.random.randint(0, min(self.time_mask, T // 5 + 1))
            t0 = np.random.randint(0, max(1, T - t))
            mel[t0:t0+t, :] = 0
        return mel


# ─────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────

class SpeechDataset(Dataset):
    """
    Loads real .wav/.flac files from a folder.
    Expects a transcripts.json alongside the audio files:
        { "file1.wav": "hello world", "file2.wav": "speech is cool" }

    Falls back to synthetic data if no real files found.
    """
    def __init__(self, data_dir, vocab, preprocessor,
                 aug_prob=0.3, training=True, max_duration=15.0):
        self.vocab        = vocab
        self.preprocessor = preprocessor
        self.aug_prob     = aug_prob
        self.training     = training
        self.max_duration = max_duration
        self.spec_aug     = SpecAugment()
        self.samples      = self._load(data_dir)
        mode = "train" if training else "val"
        print(f"  [{mode}] {len(self.samples)} samples loaded")

    def _load(self, data_dir):
        data_dir = Path(data_dir)
        transcript_file = data_dir / 'transcripts.json'

        # ── Real data ──────────────────────────────────────────────────────
        if transcript_file.exists():
            with open(transcript_file) as f:
                transcripts = json.load(f)
            samples = []
            for fname, text in transcripts.items():
                p = data_dir / fname
                if p.exists():
                    samples.append({'path': p, 'text': text})
            if samples:
                print(f"  Found {len(samples)} real audio files in {data_dir}")
                return samples

        # ── LibriSpeech layout ─────────────────────────────────────────────
        flac_files = list(data_dir.rglob('*.flac'))
        if flac_files:
            samples = []
            for trans in data_dir.rglob('*.trans.txt'):
                for line in open(trans):
                    parts = line.strip().split(' ', 1)
                    if len(parts) == 2:
                        audio_p = trans.parent / f"{parts[0]}.flac"
                        if audio_p.exists():
                            samples.append({'path': audio_p, 'text': parts[1]})
            if samples:
                print(f"  Found {len(samples)} LibriSpeech files in {data_dir}")
                return samples

        # ── Synthetic fallback ─────────────────────────────────────────────
        print(f"  ⚠ No real data found — using synthetic mock dataset")
        texts = [
        # Core - repeated target
        "the quick brown fox jumps over the lazy dog",
        "the quick brown fox jumps over the lazy dog",
        "the quick brown fox jumps over the lazy dog",
        # Reinforcing words
        "the fox jumped quickly over the dog",
        "the lazy dog slept under the brown tree",
        "the quick rabbit jumps over the fence",
        "brown foxes are quick and lazy",
        "the dog jumped over the lazy cat",
        "quick brown animals jump over things",
        "the lazy fox slept all day long",
        ]
        return [{'path': None, 'text': t, 'duration': len(t.split()) * 0.4}
            for _ in range(8) for t in texts]  # 200 synthetic samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        # Load waveform
        if s.get('path') and Path(s['path']).exists():
            waveform, sr = torchaudio.load(s['path'])
        else:
            dur = s.get('duration', 2.0)
            waveform = torch.randn(1, int(16000 * dur)) * 0.1
            sr = 16000

        # Clamp minimum length (prevents CTC errors)
        if waveform.shape[-1] < 8000:   # < 0.5s
            waveform = waveform.repeat(1, 2)

        # Volume perturbation (Mac-safe augmentation)
        if self.training and np.random.random() < self.aug_prob:
            gain_db = np.random.uniform(-4, 4)
            waveform = waveform * (10 ** (gain_db / 20.0))

        # Add mild noise (Mac-safe augmentation)
        if self.training and np.random.random() < self.aug_prob:
            waveform = waveform + torch.randn_like(waveform) * 0.004

        mel = self.preprocessor.process(waveform, sr)

        # SpecAugment (only during training)
        if self.training and np.random.random() < self.aug_prob:
            mel = self.spec_aug(mel)

        text_indices = torch.tensor(self.vocab.text_to_indices(s['text']))
        return mel, text_indices, s['text']


def collate_fn(batch):
    mels, texts, transcripts = zip(*batch)
    input_lengths  = torch.tensor([m.size(0) for m in mels])
    target_lengths = torch.tensor([t.size(0) for t in texts])
    mels_padded    = nn.utils.rnn.pad_sequence(mels,  batch_first=True)
    texts_padded   = nn.utils.rnn.pad_sequence(texts, batch_first=True)
    return mels_padded, texts_padded, input_lengths, target_lengths, transcripts


# ─────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────

class CNNFeatureExtractor(nn.Module):
    def __init__(self, input_dim=80, channels=[32, 64, 128]):
        super().__init__()
        layers, in_ch = [], 1
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch), nn.ReLU(),
                nn.MaxPool2d(2, 2)
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.output_dim = channels[-1] * (input_dim // (2 ** len(channels)))

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        B, C, T, F = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(B, T, C * F)


class BiLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden=256, layers=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=layers,
                            bidirectional=True, batch_first=True,
                            dropout=dropout if layers > 1 else 0)
        self.norm = nn.LayerNorm(hidden * 2)
        self.output_dim = hidden * 2

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.norm(out)


class STTModel(nn.Module):
    def __init__(self, vocab_size, input_dim=80,
                 cnn_channels=[32, 64, 128], lstm_hidden=256, lstm_layers=3):
        super().__init__()
        self.cnn        = CNNFeatureExtractor(input_dim, cnn_channels)
        self.lstm       = BiLSTMEncoder(self.cnn.output_dim, lstm_hidden, lstm_layers)
        self.classifier = nn.Linear(self.lstm.output_dim, vocab_size)
        self.dropout    = nn.Dropout(0.2)

    def forward(self, x, lengths):
        x = self.cnn(x)
        out_lens = torch.clamp(lengths // 8, min=1)
        x = self.lstm(x, out_lens)
        x = self.dropout(x)
        log_probs = nn.functional.log_softmax(self.classifier(x), dim=-1)
        return log_probs.transpose(0, 1), out_lens   # (T, B, C), lengths


# ─────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────

CHECKPOINT_PATH = 'stt_checkpoint.pt'
BEST_MODEL_PATH = 'stt_best_model.pt'

def save_checkpoint(model, optimizer, scheduler, epoch, best_cer, history, path):
    torch.save({
        'epoch':            epoch,
        'model_state':      model.state_dict(),
        'optimizer_state':  optimizer.state_dict(),
        'scheduler_state':  scheduler.state_dict(),
        'best_cer':         best_cer,
        'history':          history,
    }, path)
    print(f"  💾 Checkpoint saved → {path}")

def load_checkpoint(model, optimizer, scheduler, path):
    if not os.path.exists(path):
        return 0, float('inf'), {'train_loss': [], 'val_loss': [], 'val_cer': []}
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    print(f"  ✓ Resumed from epoch {ckpt['epoch']} (best CER {ckpt['best_cer']*100:.1f}%)")
    return ckpt['epoch'], ckpt['best_cer'], ckpt['history']


# ─────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────

def levenshtein(s1, s2):
    if not s2: return len(s1)
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1 != c2)))
        prev = curr
    return prev[-1]

def compute_cer(preds, targets):
    total_err, total_chars = 0, 0
    for p, t in zip(preds, targets):
        total_err   += levenshtein(p, t)
        total_chars += len(t)
    return total_err / total_chars if total_chars else 0.0

def greedy_decode(log_probs, lengths, vocab):
    preds = torch.argmax(log_probs, dim=-1)   # (T, B)
    results = []
    for b in range(preds.size(1)):
        seq = preds[:lengths[b], b].cpu().tolist()
        collapsed, prev = [], None
        for tok in seq:
            if tok != 0 and tok != prev:
                collapsed.append(tok)
            prev = tok
        results.append(vocab.indices_to_text(collapsed))
    return results


def train_epoch(model, loader, optimizer, criterion, device, clip=5.0):
    model.train()
    total_loss, n = 0, 0
    for mels, targets, in_lens, tgt_lens, _ in loader:
        mels    = mels.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        log_probs, out_lens = model(mels, in_lens.to(device))
        loss = criterion(log_probs, targets, out_lens, tgt_lens.to(device))
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item(); n += 1
    return total_loss / n if n else float('inf')


def evaluate(model, loader, criterion, vocab, device):
    model.eval()
    total_loss, preds_all, targets_all = 0, [], []
    with torch.no_grad():
        for mels, targets, in_lens, tgt_lens, transcripts in loader:
            mels    = mels.to(device)
            targets = targets.to(device)
            log_probs, out_lens = model(mels, in_lens.to(device))
            loss = criterion(log_probs, targets, out_lens, tgt_lens.to(device))
            total_loss += loss.item()
            preds_all.extend(greedy_decode(log_probs, out_lens, vocab))
            targets_all.extend(transcripts)
    avg_loss = total_loss / len(loader)
    cer      = compute_cer(preds_all, targets_all)
    # Show a few samples
    print(f"\n  Sample predictions:")
    for p, t in zip(preds_all[:3], targets_all[:3]):
        match = '✓' if p.strip() == t.strip() else '✗'
        print(f"    {match} Target: '{t}'")
        print(f"       Pred:   '{p}'")
    return avg_loss, cer


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    # ── Config ────────────────────────────────────────────────────────────
    DATA_DIR = './synthetic_data'# ← point to your audio folder
    BATCH_SIZE  = 2                 # Mac CPU safe
    NUM_EPOCHS  = 25
    LR          = 1e-3
    RESUME      = False         # Set False to train from scratch

    device = torch.device('mps' if torch.backends.mps.is_available()
                          else 'cuda' if torch.cuda.is_available()
                          else 'cpu')
    print(f"\n{'='*55}")
    print("  STT TRAINING")
    print(f"{'='*55}")
    print(f"  Device : {device}")
    print(f"  Data   : {DATA_DIR}")
    print(f"  Epochs : {NUM_EPOCHS}  |  Batch: {BATCH_SIZE}")

    # ── Components ────────────────────────────────────────────────────────
    vocab        = Vocabulary()
    preprocessor = AudioPreprocessor()
    print(f"  Vocab size: {len(vocab)}")

    # ── Datasets ──────────────────────────────────────────────────────────
    print("\n📂 Loading data...")
    train_ds = SpeechDataset(DATA_DIR, vocab, preprocessor, aug_prob=0.3, training=True)
    val_ds   = SpeechDataset(DATA_DIR, vocab, preprocessor, aug_prob=0.0, training=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n🏗  Building model...")
    model = STTModel(vocab_size=len(vocab)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    optimizer  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
                     optimizer, mode='min', factor=0.5, patience=2)
    criterion  = nn.CTCLoss(blank=0, zero_infinity=True)

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch, best_cer, history = 0, float('inf'), \
        {'train_loss': [], 'val_loss': [], 'val_cer': []}
    if RESUME:
        start_epoch, best_cer, history = load_checkpoint(
            model, optimizer, scheduler, CHECKPOINT_PATH)

    # ── Training loop ─────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  TRAINING")
    print(f"{'='*55}")

    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\n── Epoch {epoch+1}/{NUM_EPOCHS} ──────────────────────────")
        t0 = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, cer = evaluate(model, val_loader, criterion, vocab, device)
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]['lr']

        print(f"\n  Train Loss : {train_loss:.4f}")
        print(f"  Val Loss   : {val_loss:.4f}")
        print(f"  CER        : {cer*100:.2f}%")
        print(f"  LR         : {lr:.6f}  |  Time: {elapsed:.1f}s")

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_cer'].append(cer)

        # Save checkpoint every epoch (so we never lose progress again)
        save_checkpoint(model, optimizer, scheduler,
                        epoch + 1, best_cer, history, CHECKPOINT_PATH)

        # Save best model separately
        if cer < best_cer:
            best_cer = cer
            save_checkpoint(model, optimizer, scheduler,
                            epoch + 1, best_cer, history, BEST_MODEL_PATH)
            print(f"  🎯 New best CER: {best_cer*100:.2f}%  → saved to {BEST_MODEL_PATH}")

    # ── Final summary ─────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  TRAINING COMPLETE")
    print(f"{'='*55}")
    print(f"  Best CER       : {best_cer*100:.2f}%")
    print(f"  Checkpoint     : {CHECKPOINT_PATH}")
    print(f"  Best model     : {BEST_MODEL_PATH}")
    print(f"\n  Run inference with:")
    print(f"    python3 stt_infer.py --model {BEST_MODEL_PATH} --audio your_file.wav")
    print(f"{'='*55}\n")


if __name__ == '__main__':
    main()