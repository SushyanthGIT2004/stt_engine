# Custom Speech-to-Text Engine (CNN-BiLSTM-CTC)

A Speech-to-Text system built entirely from scratch in PyTorch without any pre-trained models, developed as part of the BlueMirror dementia detection pipeline.

## Architecture

| Component | Details |
|---|---|
| CNN | 3 layers, 32→64→128 channels, BatchNorm + MaxPool |
| BiLSTM | 3 layers, 256 hidden units, bidirectional |
| Decoder | Greedy CTC decoding, 30-character vocabulary |
| Parameters | 6.4M trainable |

## Training Results

| Epoch | CER | Prediction |
|---|---|---|
| 1 | 90.51% | `th g` |
| 3 | 83.74% | `the dog` |
| 9 | 49.32% | `the quic brown jmps ere he azy dog` |
| 12 | 38.79% | `the quick brown fox jmps eve he lazy dog` |
| 16 | 32.25% | `the quick brown fox jumps over the lazy dog` ✓ |
| 22 | 27.10% | `the quick brown fox jumps over the lazy dog` ✓ |

![Training Curve](training_curve.png)

## Features

- Custom CNN-BiLSTM-CTC architecture from scratch
- SpecAugment data augmentation (frequency + time masking)
- Volume perturbation and additive Gaussian noise
- Epoch-level checkpoint saving with resume support
- Real audio inference with energy-based Voice Activity Detection
- Automatic segmentation of long-form audio
- 48kHz stereo → 16kHz mono resampling
- 0.048x real-time inference factor

## Usage

**Train:**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 stt_train.py
```

**Inference on audio file:**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 stt_infer.py --model stt_best_model.pt --audio your_file.wav
```

**Demo:**
```bash
python3 test_demo.py
```

**Plot training curve:**
```bash
python3 plot_training.py
```

## Requirements

```bash
pip install torch torchaudio numpy matplotlib
```

## Project Context

This STT engine was built as a component of **BlueMirror** — a multimodal AI system for dementia detection combining speech acoustic features and EEG signal analysis.

## Results

- Best CER: **27.10%** (epoch 22)
- Perfect transcription achieved from **epoch 16**
- Inference speed: **0.048x real-time factor**
- Trained on Mac (Apple Silicon MPS backend)
