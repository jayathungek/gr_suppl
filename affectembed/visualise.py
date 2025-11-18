from pathlib import Path
from typing import Dict, List, Tuple, Collection
from collections import OrderedDict
import pprint

import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm
import plotly.graph_objects as go
from ipywidgets import HBox
from IPython.display import display
import matplotlib.pyplot as plt

from affectembed import get_default_config
from affectembed.data.dataloading import load_data
from affectembed.stats import get_scores
from affectembed.utils import (
    reduce_dimensions,
    assign_colors_to_labels,
    clean_nans,
    get_sorted_checkpoints,
    get_vis_pkl,
    get_backbone    
)


def visualise_batch(batch, centres, labels_1=None, labels_2=None, msize=3, figsize=5, visualise_only_label_centres=False, save_to_file=None, reduce_method="umap"):
    if torch.is_tensor(batch):
        batch = batch.detach().cpu().numpy()
    if torch.is_tensor(labels_2):
        labels_2 = labels_2.detach().flatten().cpu().numpy()
    if torch.is_tensor(labels_1):
        labels_1 = labels_1.detach().flatten().cpu().numpy()
    # labels_readable = [label_mappings[i] for i in labels.flatten().tolist()]


    # reduce batch and centres dims via umap. append centres to batch
    # and seperate after umap to avoid scaling issues
    to_reduce = batch
    num_centres = 0
    if centres is not None:
        num_centres = centres.shape[0]
        centres = centres.detach().cpu().numpy()
        to_reduce = np.concatenate((centres, batch))
    if batch.shape[1] > 2:
        reduced_2d = reduce_dimensions(to_reduce, method=reduce_method)
    else:
        reduced_2d = to_reduce
    reduced_samples, reduced_centres = reduced_2d[num_centres:], reduced_2d[:num_centres]

    # display via matplotlib
    if not isinstance(figsize, Collection):
        figsize = (figsize, figsize)

    if visualise_only_label_centres:
        means = []
        colors = []
        for l1 in np.unique(labels_1):
            for l2 in np.unique(labels_2):
                select = (labels_1 == l1) & (labels_2 == l2)
                tensor = np.expand_dims(reduced_samples[select].mean(axis=0), axis=0)
                means.append(tensor)
                num_elems = tensor.shape[0]
                colors += num_elems * [l1]
            
        reduced_samples = np.concatenate(means)
        cmap, label_colors, label_mappings = assign_colors_to_labels(colors)
    else:
        cmap, label_colors, label_mappings = assign_colors_to_labels(labels_1)

    fig = plt.figure(figsize=figsize)
    if reduced_samples.shape[1] == 3:
        ax = fig.add_subplot(projection='3d')
        zs = reduced_samples[:, 2]
        zs_centres = reduced_centres[:, 2]
        ax.scatter(reduced_samples[:, 0], reduced_samples[:, 1], zs, c=cmap, label='embeddings_cleaned Points', s=msize)
        if reduced_centres.shape[0] > 0:
            ax.scatter(reduced_centres[:, 0], reduced_centres[:, 1], zs_centres,  c='red', marker='x', s=msize*10, label='Centroids')
    else:
        ax = fig.add_subplot()
        ax.scatter(reduced_samples[:, 0], reduced_samples[:, 1], c=cmap, label='embeddings_cleaned Points', s=msize)
        if reduced_centres.shape[0] > 0:
            ax.scatter(reduced_centres[:, 0], reduced_centres[:, 1],  c='red', marker='x', s=msize*10, label='Centroids')

    if save_to_file is not None:
        fig.savefig(save_to_file, format="png")
    else:
        fig.show()
        pass
    return reduced_samples, reduced_centres


def points2dataframe(points, labels, uids, other_labels):
    columns = ["x", "y"]
    points_df = pd.DataFrame(points, columns=columns)
    labels = [str(l) for l in labels]
    points_df["labels"] = labels
    points_df["uid"] = uids
    if other_labels is not None:
        sample = other_labels[0]
        for k in sample.keys():
            points_df[k] = 0
        for i, l in enumerate(other_labels):
            for k in l.keys():
                points_df.loc[i, k] = l[k]

    return points_df
    

def normalize(a):
    norm = np.linalg.norm(a, axis=0, keepdims=True)
    return a / norm


def get_embeddings_plot(embeddings_cleaned, model_name, apply_sif, label_of_interest, marker_sz, reduce_method, unwanted_labels):
    if len(embeddings_cleaned["embeddings"].shape) == 3:
        embeddings = embeddings_cleaned["embeddings"].mean(axis=1)
    else:
        embeddings = embeddings_cleaned["embeddings"]
    
    points2d = reduce_dimensions(embeddings, method=reduce_method)
    if apply_sif:
        points2d = normalize(points2d)
        points2d_avg = points2d.mean(axis=0)
        points2d = points2d - points2d_avg

    if label_of_interest is None:
        embeddings_df = points2dataframe(points2d, embeddings_cleaned["labels"], embeddings_cleaned["uids"], None)
        cmap, label_colors, label_mappings = assign_colors_to_labels(embeddings_df["labels"])
        labels = embeddings_df["labels"]
    else:
        embeddings_df = points2dataframe(points2d, embeddings_cleaned["labels"], embeddings_cleaned["uids"], embeddings_cleaned["other_labels"])
        cmap, label_colors, label_mappings = assign_colors_to_labels(embeddings_df[label_of_interest])
        labels = embeddings_df[label_of_interest]
    uid_labels = embeddings_df["uid"]
    hovertext_labels = pd.Series([f"{l}|{s}" for l, s in zip(labels, uid_labels)])

    unk_mask = []
    wanted_mask = []
    for l in labels:
        unk_mask.append(l == "unknown")
        wanted_mask.append(l not in unwanted_labels)
    unk_mask = np.array(unk_mask)
    wanted_mask = np.array(wanted_mask)
    known_mask = ~unk_mask
    known_mask &= wanted_mask
    cmap_np = np.array(cmap)
    known_cmap = cmap_np[known_mask]
    unk_cmap = cmap_np[unk_mask]

    figw = go.FigureWidget()
    knownfig = go.Scatter(
        y=embeddings_df["y"][known_mask], 
        x=embeddings_df["x"][known_mask],
        hovertext=hovertext_labels[known_mask],
        mode="markers",
        marker=dict(
            size=marker_sz
        ),
        marker_color=known_cmap
    )
    unkfig = go.Scatter(
        y=embeddings_df["y"][unk_mask], 
        x=embeddings_df["x"][unk_mask],
        hovertext=hovertext_labels[unk_mask],
        mode="markers",
        marker=dict(
            size=marker_sz
        ),
        marker_color=unk_cmap,
        opacity=0.2

    )
    figw.add_trace(unkfig)
    figw.add_trace(knownfig)
    figw.update_layout(
        autosize=False,
        width=800,
        height=800,
        template='seaborn',
        title=model_name
    )
    return figw, points2d, label_colors, label_mappings


def get_hyperparam_text(hparam_dict):
    hparam_text = ""
    for key in hparam_dict.keys():
        line = f"{key}: <b>{hparam_dict[key]}</b><br>"
        hparam_text += line
    return hparam_text


def get_hyperparam_display(hparam_dict):
    fig = go.Figure()
    fig.add_annotation(
        showarrow=False,
        text=get_hyperparam_text(hparam_dict)
    )
    fig.update_layout(template='simple_white')
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    figw = go.FigureWidget(fig)
    figw.update_layout(
        showlegend=False,
        autosize=False,
        width=800,
        height=800,
    )
    return figw

    
def tally_labels(labels_list, label_mappings):
    labels_list = [e.split("|")[0] for e in labels_list]
    counts = OrderedDict()
    for key in label_mappings:
        counts[key] = 0
    
    for label in labels_list:
        counts[label] += 1
    labels = []
    values = []
    for k in counts.keys():
        labels.append(k)
        values.append(counts[k])
        
    return labels, values


def display_interactive(
    embeddings_cleaned,
    checkpoint_name,
    label_of_interest,
    reduce_method,
    should_display=True,
    apply_sif=False,
    marker_sz=1,
    unwanted_labels=[]
):
    # plot = get_hyperparam_display(hparam_dict=hparams)
    plot, embeddings2d, label_colors, label_mappings = get_embeddings_plot(embeddings_cleaned, checkpoint_name, apply_sif, label_of_interest, marker_sz, reduce_method, unwanted_labels)
    # Live updating bar chart for emotions within the selection
    if label_colors is not None:
        barchartw = go.FigureWidget([go.Bar(
            marker={
                "color": label_colors
            }
        )])

        def selection_fn(trace, points, selector):
            labels = trace.hovertext[points.point_inds]
            loi_labels, loi_counts = tally_labels(labels, label_mappings)
            barchartw.plotly_restyle({"x": [loi_labels], "y": [loi_counts]}, 0)
            bar_title = label_of_interest if label_of_interest is not None else "Emotion"
            barchartw.update_layout(title=f"{bar_title} breakdown in selection ({len(labels)} total)")


        
        
        graph = HBox((plot, barchartw))
        for scatterplot in plot.data:
            scatterplot.on_selection(selection_fn)
    else:
        graph = HBox((plot,))
        

    if should_display:
        display(graph)
    return embeddings2d

def display3d(
    embeddings_cleaned,
    graph_title,
    label_of_interest,
    reduce_method,
    az,
    el,
    marker_sz=1,
    unwanted_labels=[]
):
    embeddings = embeddings_cleaned["embeddings"]
    if label_of_interest is None:
        labels = embeddings_cleaned["labels"]
    else:
        labels = embeddings_cleaned[label_of_interest]
    embeds_3d = reduce_dimensions(embeddings, out_dims=3, method=reduce_method)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d", title=graph_title)
    # ax.set_xlim([-4, 1])  # x-axis from 0 to 5
    # ax.set_ylim([8, 13]) # y-axis from 0 to 10
    # ax.set_zlim([8, 13]) # z-axis from 0 to 15
    ax.view_init(elev=el, azim=az)
    cmap, _,  _ = assign_colors_to_labels(labels)

    unk_mask = []
    wanted_mask = []
    for l in labels:
        unk_mask.append(l == "unknown")
        wanted_mask.append(l not in unwanted_labels)
    unk_mask = np.array(unk_mask)
    wanted_mask = np.array(wanted_mask)
    known_mask = ~unk_mask
    known_mask &= wanted_mask
    cmap_np = np.array(cmap)
    known_cmap = cmap_np[known_mask]
    unk_cmap = cmap_np[unk_mask]

    ax.scatter(
        xs=embeds_3d[unk_mask, 0],
        ys=embeds_3d[unk_mask, 1],
        zs=embeds_3d[unk_mask, 2],
        c=unk_cmap,
        s=marker_sz,
        alpha=0.2
        
    )
    ax.scatter(
        xs=embeds_3d[known_mask, 0],
        ys=embeds_3d[known_mask, 1],
        zs=embeds_3d[known_mask, 2],
        c=known_cmap,
        s=marker_sz
    )
    
    return embeds_3d

def load_and_display(
    model_name=None,
    emb_obj=None,
    label_of_interest=None,
    display=True,
    graph_title=None,
    apply_sif=False,
    marker_sz=1,
    select_n=0,
    threedim=False,
    az=90,
    el=0,
    reduce_method="umap",
    unwanted_labels=[],
    do_stats=True
):
    
    assert (model_name or emb_obj), "Need either model name or emb_obj to continue"
    assert not (model_name is None and emb_obj is None), "Only one of (model name, emb_obj) can be set at a time."
        
    graph_title = graph_title if graph_title else "FROM EMB_OBJ"
    config = get_default_config()
    if model_name:
        graph_title = model_name
        save_dir = f"{config['project_root']}/saved_models/{model_name}"
        pkl_file = get_vis_pkl(save_dir)
        print(f"Using file: {pkl_file.stem}")
        with open(pkl_file, "rb") as fh:
            embeddings_obj = pickle.load(fh)
    
    if emb_obj:
        embeddings_obj = emb_obj
    
    embeddings_cleaned = clean_nans(embeddings_obj, select_n=select_n)
    print(embeddings_cleaned["embeddings"].shape)
    if do_stats:
        stats = get_scores(
            save_dir,
            embeddings_cleaned["embeddings"],
            embeddings_cleaned["labels"]
        )
        print(f"Stats for {model_name}:")
        pprint.pp(stats)
    if threedim:
        embeddings = display3d(
            embeddings_cleaned,
            graph_title,
            label_of_interest,
            reduce_method,
            marker_sz=marker_sz,
            az=az,
            el=el,
            unwanted_labels=unwanted_labels
        )
    else:
        embeddings = display_interactive(
            embeddings_cleaned,
            graph_title,
            label_of_interest,
            reduce_method,
            display,
            apply_sif=apply_sif,
            marker_sz=marker_sz,
            unwanted_labels=unwanted_labels
        )
    return embeddings_obj, embeddings


class Visualiser:
    def __init__(self, config: Dict) -> None:
        self.config = config
        self.ds_to_use = self.config["training"]["dataset"]

    def label_to_human_readable(self, label) -> List[str]:
        label_mappings = self.config["datasets"][self.ds_to_use]["label_mapping"]
        label_mappings[-1] = "unknown"
        label_readable = label_mappings[label] 
        return label_readable

    def load_model(self, best_checkpoint):
        save_items = torch.load(best_checkpoint)
        model_state_dict = save_items["model_state_dict"]
        backbone = get_backbone(self.config)
        model = backbone(self.config)
        model = nn.DataParallel(model).to(self.config["training"]["device"])
        model.load_state_dict(model_state_dict)
        return model

    def get_embeddings_and_labels(self, dataloader: DataLoader, model: nn.Module) -> Tuple[np.ndarray, List[List[str]]]:
        model.eval()
        outputs = []
        labels = []
        uids = []
        other_labels = []
        for batch in tqdm(dataloader):
            frames = batch["video_features"].to(self.config["training"]["device"])
            spec = batch["audio_features"].to(self.config["training"]["device"])
            labels_batch = batch["emo_labels"].to(self.config["training"]["device"])
            uid_list = batch["uid"]
            other_labels_batch = batch["other_labels"]

            with torch.autocast(device_type=self.config["training"]["device"], dtype=torch.float16, enabled=True), torch.backends.cuda.sdp_kernel(enable_flash=False), torch.no_grad():
                model_outputs = model(0, frames, spec)
                video_embeds = model_outputs["video"]["embeddings"]
                audio_embeds = model_outputs["audio"]["embeddings"]
                
                if (video_embeds is not None) and (audio_embeds is not None):
                    embeds = torch.cat((video_embeds, audio_embeds), dim=1)
                else:
                    embeds = next(item for item in [video_embeds, audio_embeds] if item is not None)
                outputs.append(embeds)
            
            if labels_batch is not None:
                for label in labels_batch:
                    readable_label = self.label_to_human_readable(label.item())
                    labels.append(readable_label)
            
            if other_labels_batch is not None:
                other_labels += other_labels_batch
            
            uids += uid_list

        sample_output = outputs[0][0]
        output_tensor = torch.FloatTensor(len(dataloader), *sample_output.shape).to(self.config["training"]["device"])
        outputs = torch.cat(outputs, out=output_tensor)
        outputs = outputs.detach().cpu().numpy()
        return outputs, labels, uids, other_labels

    def do_inference_and_save_embeddings(self, model_path: str, prefix: str=None):
        chkpt_path = Path(model_path)
        if prefix is not None:
            prefix = f"{prefix}_"
        else:
            prefix = ""
        
        pkl_path = Path(f"{chkpt_path.parent}/{prefix}{chkpt_path.stem}.pkl")
        print(f"Will save to: {pkl_path}")
        if pkl_path.is_file() and pkl_path.exists():
            assert False, f"File {pkl_path} already exists!"

        dataloader, _ = load_data(
            self.config,
            use_vis_manifest=True
        )

        model = self.load_model(model_path)
        embeddings, labels, uids, other_labels = self.get_embeddings_and_labels(dataloader, model)
        struct = {"embeddings": embeddings, "labels": labels, "uids": uids, "other_labels": other_labels}
        with open(pkl_path, "wb") as fh:
            pickle.dump(struct, fh)
            
def save_visualisation(config, model_name, name_prefix, epoch):
    all_checkpoints = get_sorted_checkpoints(f"saved_models/{model_name}", epoch=epoch)
    if len(all_checkpoints) > 0:
        vis = Visualiser(config)
        best_chkpt = all_checkpoints[0]
        vis.do_inference_and_save_embeddings(best_chkpt, name_prefix)
    else:
        assert False, f"No model checkpoints found for {model_name}"
