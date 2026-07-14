"""
stt_infer.py — Run inference on a real .wav file using your trained model.
Usage:
    python3 stt_infer.py                                    # uses defaults
    python3 stt_infer.py --model stt_best_model.pt --audio test.wav
    python3 stt_infer.py --audio test.wav --segment         # auto-segment long files
"""

import torch
import torch.nn as nn
import torchaudio
import numpy as np
import argparse
import time
import os
from pathlib import Path

# ── Import model components from stt_train.py ──────────────────────────────
from stt_train import (
    Vocabulary, AudioPreprocessor,
    CNNFeatureExtractor, BiLSTMEncoder, STTModel,
    greedy_decode, compute_cer, levenshtein
)

BEST_MODEL_PATH = 'stt_best_model.pt'
MAX_SEGMENT_S   = 10.0   # seconds — split long audio into chunks


# ─────────────────────────────────────────
# AUDIO SEGMENTER  (handles long files)
# ─────────────────────────────────────────

def segment_audio(waveform, sr, max_duration=MAX_SEGMENT_S, overlap=0.5):
    """
    Split a long waveform into overlapping segments.
    Returns list of (start_sample, segment_waveform) tuples.
    """
    max_samples = int(max_duration * sr)
    hop_samples = int((max_duration - overlap) * sr)
    total       = waveform.shape[-1]

    segments = []
    start = 0
    while start < total:
        end = min(start + max_samples, total)
        seg = waveform[..., start:end]
        segments.append((start, seg))
        if end == total:
            break
        start += hop_samples

    return segments


def voice_activity(waveform, sr, threshold=0.008):
    """
    Simple energy-based VAD.
    Returns True if segment has meaningful speech energy.
    """
    rms = torch.sqrt(torch.mean(waveform ** 2))
    return rms.item() > threshold


# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────

def load_model(model_path, vocab, device):
    if not os.path.exists(model_path):
        print(f"\n  ⚠ Model file not found: {model_path}")
        print(f"  → Run  python3 stt_train.py  first to train and save the model.")
        print(f"  → Loading random weights for pipeline test only.\n")
        model = STTModel(vocab_size=len(vocab)).to(device)
        return model, False

    ckpt  = torch.load(model_path, map_location=device)
    model = STTModel(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    epoch    = ckpt.get('epoch', '?')
    best_cer = ckpt.get('best_cer', float('inf'))
    print(f"  ✓ Model loaded from {model_path}")
    print(f"    Trained for {epoch} epochs | Best CER: {best_cer*100:.2f}%")
    return model, True


# ─────────────────────────────────────────
# SINGLE SEGMENT INFERENCE
# ─────────────────────────────────────────

def infer_segment(model, mel, device, vocab):
    """Run model on a single mel-spectrogram, return decoded text."""
    mel    = mel.unsqueeze(0).to(device)        # (1, T, F)
    length = torch.tensor([mel.size(1)]).to(device)

    with torch.no_grad():
        log_probs, out_lens = model(mel, length)

    decoded = greedy_decode(log_probs, out_lens, vocab)
    return decoded[0] if decoded else ''


# ─────────────────────────────────────────
# FULL INFERENCE PIPELINE
# ─────────────────────────────────────────

def transcribe(audio_path, model, vocab, preprocessor, device,
               segment=False, ground_truth=None):
    """
    Transcribe an audio file.
    Args:
        audio_path    : path to .wav or .flac file
        model         : loaded STTModel
        vocab         : Vocabulary instance
        preprocessor  : AudioPreprocessor instance
        device        : torch device
        segment       : if True, split long files into chunks
        ground_truth  : optional known transcript for CER calculation
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    print(f"\n{'='*55}")
    print(f"  TRANSCRIBING: {audio_path.name}")
    print(f"{'='*55}")

    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    duration     = waveform.shape[-1] / sr
    print(f"  Duration     : {duration:.2f}s")
    print(f"  Sample rate  : {sr} Hz  |  Channels: {waveform.shape[0]}")

    # Resample to 16kHz mono
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        sr       = 16000
        print(f"  Resampled to : 16000 Hz")
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
        print(f"  Converted to : mono")

    rms = torch.sqrt(torch.mean(waveform ** 2)).item()
    print(f"  RMS energy   : {rms:.4f}  {'✓ speech detected' if rms > 0.008 else '⚠ very quiet'}")

    t0 = time.time()

    # ── Short file — process whole ─────────────────────────────────────────
    if duration <= MAX_SEGMENT_S or not segment:
        mel      = preprocessor.process(waveform.squeeze(0))
        text_out = infer_segment(model, mel, device, vocab)

        elapsed = time.time() - t0
        rtf     = elapsed / duration

        print(f"\n  Transcription:")
        print(f"  ┌{'─'*51}┐")
        print(f"  │  {text_out:<49}│")
        print(f"  └{'─'*51}┘")
        print(f"\n  Inference time : {elapsed*1000:.1f}ms")
        print(f"  Real-time factor: {rtf:.3f}x  {'✓ faster than real-time' if rtf < 1 else ''}")

        if ground_truth:
            cer = compute_cer([text_out], [ground_truth])
            print(f"\n  Ground truth   : '{ground_truth}'")
            print(f"  CER            : {cer*100:.2f}%")

        return text_out

    # ── Long file — segment and stitch ─────────────────────────────────────
    print(f"\n  File > {MAX_SEGMENT_S}s — segmenting into chunks...")
    segments = segment_audio(waveform.squeeze(0), sr)
    print(f"  Segments : {len(segments)}")

    all_text   = []
    seg_results = []

    for i, (start_sample, seg_wav) in enumerate(segments):
        t_start = start_sample / sr
        t_end   = (start_sample + seg_wav.shape[-1]) / sr

        # Skip silence
        if not voice_activity(seg_wav, sr):
            print(f"  Segment {i+1:2d}  [{t_start:.1f}s–{t_end:.1f}s]  → (silence, skipped)")
            continue

        mel  = preprocessor.process(seg_wav)
        text = infer_segment(model, mel, device, vocab)
        all_text.append(text.strip())

        print(f"  Segment {i+1:2d}  [{t_start:.1f}s–{t_end:.1f}s]  → '{text.strip()}'")
        seg_results.append({'start': t_start, 'end': t_end, 'text': text.strip()})

    full_transcript = ' '.join(t for t in all_text if t)
    elapsed = time.time() - t0

    print(f"\n  Full Transcription:")
    print(f"  ┌{'─'*51}┐")
    # Word-wrap at 49 chars
    words, line = full_transcript.split(), ''
    for w in words:
        if len(line) + len(w) + 1 > 49:
            print(f"  │  {line:<49}│")
            line = w
        else:
            line = (line + ' ' + w).strip()
    if line:
        print(f"  │  {line:<49}│")
    print(f"  └{'─'*51}┘")

    print(f"\n  Total inference time : {elapsed:.2f}s")
    print(f"  Real-time factor     : {elapsed/duration:.3f}x")

    if ground_truth:
        cer = compute_cer([full_transcript], [ground_truth])
        print(f"\n  Ground truth  : '{ground_truth}'")
        print(f"  CER           : {cer*100:.2f}%")

    return full_transcript, seg_results


# ─────────────────────────────────────────
# BATCH EVALUATION  (multiple files)
# ─────────────────────────────────────────

def batch_evaluate(file_list, model, vocab, preprocessor, device):
    """
    Evaluate on a list of (audio_path, ground_truth) tuples.
    Prints a summary table.
    """
    print(f"\n{'='*55}")
    print(f"  BATCH EVALUATION  ({len(file_list)} files)")
    print(f"{'='*55}")

    results = []
    for audio_path, gt in file_list:
        try:
            text = transcribe(audio_path, model, vocab, preprocessor,
                              device, segment=True, ground_truth=gt)
            if isinstance(text, tuple):
                text = text[0]
            cer  = compute_cer([text], [gt]) if gt else None
            results.append({'file': audio_path, 'pred': text,
                            'gt': gt, 'cer': cer})
        except FileNotFoundError as e:
            print(f"  ⚠ Skipped: {e}")

    if not results:
        return

    print(f"\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'File':<20} {'CER':>7}")
    print(f"  {'─'*28}")
    for r in results:
        cer_str = f"{r['cer']*100:.1f}%" if r['cer'] is not None else 'N/A'
        print(f"  {Path(r['file']).name:<20} {cer_str:>7}")

    valid_cers = [r['cer'] for r in results if r['cer'] is not None]
    if valid_cers:
        print(f"  {'─'*28}")
        print(f"  {'Average CER':<20} {np.mean(valid_cers)*100:>6.1f}%")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='STT Inference')
    parser.add_argument('--model',   default=BEST_MODEL_PATH,
                        help='Path to trained model checkpoint')
    parser.add_argument('--audio',   default='test.wav',
                        help='Path to audio file (.wav or .flac)')
    parser.add_argument('--segment', action='store_true',
                        help='Segment long audio files into chunks')
    parser.add_argument('--gt',      default=None,
                        help='Optional ground truth text for CER calculation')
    args = parser.parse_args()

    device = torch.device('mps' if torch.backends.mps.is_available()
                          else 'cuda' if torch.cuda.is_available()
                          else 'cpu')
    print(f"\n  Device: {device}")

    vocab        = Vocabulary()
    preprocessor = AudioPreprocessor()
    model, trained = load_model(args.model, vocab, device)

    if not trained:
        print("  ⚠ Running with random weights — output will be meaningless.")
        print("  ⚠ Train first: python3 stt_train.py\n")

    transcribe(
        audio_path   = args.audio,
        model        = model,
        vocab        = vocab,
        preprocessor = preprocessor,
        device       = device,
        segment      = args.segment or True,   # always segment for long files
        ground_truth = args.gt,
    )


if __name__ == '__main__':
    main()