from pathlib import Path

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.transforms import Resize

from affectembed.utils import safe_split, normalize, make_speaker_id_contiguous


# Collate function
class CollateFn:
    def __init__(self, num_frames, spatial_size):
        self.num_frames = num_frames
        self.resize = Resize((spatial_size, spatial_size))

    def __call__(self, batch):
        video_features_list = []
        audio_features_list = []
        emo_labels_list = []
        other_labels_list = []
        uid_list = []
        for items in batch:
            vid_obj_path = items["video_filepath"]
            audio_obj_path = items["audio_filepath"]
            emo_label = items["emo_label"]
            uid = items["uid"]
            other_labels = items["other_labels"]


            uid_list.append(uid)
            emo_labels_list.append(torch.tensor([int(emo_label)]).unsqueeze(0))

            if len(other_labels.keys()) > 0:
                other_labels_list.append(other_labels)

            # loading video
            vid_obj = np.load(vid_obj_path)
            select_indices = list(range(0, vid_obj.shape[0], vid_obj.shape[0] // self.num_frames))[:self.num_frames]
            selected_frames = vid_obj[select_indices]
            features = torch.from_numpy(selected_frames)  # F, H, W, C
            features = features.permute(3, 0, 1, 2) # B, C, F, H, W
            features = self.resize(features)
            video_features_list.append(features.unsqueeze(0))

            # loading audio
            if audio_obj_path is not None:
                audio_obj = torch.load(audio_obj_path)
                audio_features_list.append(audio_obj.unsqueeze(0).unsqueeze(0))


        video_features = torch.cat(video_features_list).to(torch.float16)
        emo_labels = torch.cat(emo_labels_list)
        
        if len(audio_features_list) > 0:
            audio_features = torch.cat(audio_features_list)
            audio_features = normalize(audio_features).to(torch.float16)
        else: 
            audio_features = None
        return {
            "video_features": video_features,
            "audio_features": audio_features,
            "emo_labels": emo_labels,
            "uid": uid_list,
            "other_labels": other_labels_list
        }

            
class EmoDataset(Dataset):
    def __init__(
        self,
        config,
        manifest_filepath,
        nlines=None
    ):
        super().__init__()
        self.config = config
        dataset = pd.read_csv(manifest_filepath, header=0, nrows=nlines)
        self.dataset = make_speaker_id_contiguous(dataset)

        ds_name = self.config["training"]["dataset"]
        data_root = self.config["datasets"][ds_name]["root"]
        self.full_path_in_manifest = self.config['datasets'][ds_name]['full_filepath_in_manifest']

        self.video_dir = f"{data_root}/{self.config['datasets'][ds_name]['video_dir']}"
        self.audio_dir = f"{data_root}/{self.config['datasets'][ds_name]['audio_dir']}"

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        def _access_field(field_name, headers):
            try:
                field_value = self.dataset.iloc[item][field_name]
                headers.remove(field_name)
            except KeyError:
                field_value = None
            finally:
                return field_value


        header_names = self.dataset.columns.tolist()
        if self.full_path_in_manifest:
            uid = _access_field("uid", header_names)
            filepath = Path(_access_field("filename", header_names))
            video_filepath = f"{filepath.with_suffix('')}.npy"
            audio_filepath = f"{filepath.with_suffix('')}.pt"
            emo_label = _access_field("label", header_names)
        else:
            uid =  _access_field("filename", header_names)
            video_filepath = f"{self.video_dir}/{uid}.npy"
            audio_filepath = f"{self.audio_dir}/{uid}.pt"
            emo_label = _access_field("emotion", header_names)

        other_labels = {}
        for label in header_names:
            other_labels[label] = _access_field(label, header_names)


        return {
            "video_filepath": video_filepath,
            "audio_filepath": audio_filepath,
            "emo_label": emo_label,
            "uid": uid, 
            "other_labels": other_labels
        }


# load_data function returning train and val dataloaders
def load_data(
    config,
    batch_sz=None,
    data_split=None,
    nlines=None,
    use_vis_manifest=False
):
    num_frames = config["video"]["frames"]
    if batch_sz is None:
        batch_sz = config["training"]["batch_size"]
    if data_split is None:
        data_split = config["training"]["data_split"]
    ds_to_use = config["training"]["dataset"]
    if use_vis_manifest:
        manifest_filepath = Path(config["datasets"][ds_to_use]["root"]) / config["datasets"][ds_to_use]["vis_manifest"]
    else:
        manifest_filepath = Path(config["datasets"][ds_to_use]["root"]) / config["datasets"][ds_to_use]["manifest"]

    NUM_DATA_WORKERS = 0
    dataset = EmoDataset(config, manifest_filepath, nlines) 
    split = safe_split(len(dataset), data_split)
    train_split, test_split = random_split(dataset, split)
    collate_fn = CollateFn(num_frames, config["video"]["size"])
    if len(train_split) > 0:
        train_dl = DataLoader(
            train_split, 
            batch_size=batch_sz, 
            shuffle=True, 
            pin_memory=True,
            num_workers=NUM_DATA_WORKERS,
            collate_fn=collate_fn)            
    else:
        train_dl = None

    if len(test_split) > 0:
        test_dl = DataLoader(
            test_split, 
            batch_size=batch_sz, 
            shuffle=False, 
            pin_memory=True,
            num_workers=NUM_DATA_WORKERS,
            collate_fn=collate_fn)
    else:
        test_dl = None

    return train_dl, test_dl

