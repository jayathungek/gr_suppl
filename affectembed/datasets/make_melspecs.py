from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torchaudio
from torchaudio import transforms as atrans
from torchvision import transforms as vtrans


def get_audio_transformer(config):
    dataset = config["training"]["dataset"]
    size = config["audio"]["size"]
    sample_rate = config["datasets"][dataset]["audio_sr"]
    num_mels = config["datasets"][dataset]["audio_n_mels"]
    hoplen_ms = config["datasets"][dataset]["audio_hoplen_ms"]
    window_sz_ms = config["datasets"][dataset]["audio_window_sz_ms"]
    hop_len = int(sample_rate * hoplen_ms / 1000)
    win_len = int(sample_rate * window_sz_ms / 1000)
    audio_transform = nn.Sequential(
        atrans.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            n_mels=num_mels,
            win_length=win_len,
            hop_length=hop_len,
            normalized=True
        ),
        atrans.AmplitudeToDB(),
        vtrans.Resize((size, size), antialias=True)
    )
    return audio_transform

def make_melspectrograms(config: dict, spec_transformer: nn.Module):
    dataset = config["training"]["dataset"]
    manifest_path = Path(f"{config['datasets'][dataset]['root']}") / f"{config['datasets'][dataset]['manifest']}"
    failed = []
    with open(manifest_path, "r") as fh:
        lines = fh.readlines()[1:]
        filenames = [l.split(',')[0] for l in lines]
    for audio_filepath in tqdm(filenames):
        audio_filepath = Path(audio_filepath)
        samples, _ = torchaudio.load(audio_filepath)
        # use 1 channel only
        samples = samples.squeeze()
        if samples.shape[0] == 2:
            samples = samples[0].unsqueeze(0)
        else:
            samples = samples.unsqueeze(0)
        
        if samples.min() == samples.max():
            # corrupted/lost audio 
            failed.append(str(audio_filepath))
        else:
            melspec = spec_transformer(samples).squeeze()
            torch.save(melspec, f"{audio_filepath.with_suffix('')}.pt")

    print(failed)
    print(f"{len(failed)=}")