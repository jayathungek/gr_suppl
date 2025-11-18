import numpy as np
from sklearn.cluster import Birch, KMeans
from sklearn.metrics import (
    normalized_mutual_info_score as nmi,
    adjusted_rand_score as ari,
    calinski_harabasz_score as chs,
    silhouette_score as sil
)

from affectembed.utils import is_jupyter


def birch_labels(embeds, num_labels):
    birch = Birch(
        threshold=0.1,
        n_clusters=num_labels
    )
    birch.fit(embeds)
    labels = birch.predict(embeds)
    return labels


def kmeans_labels(embeds, num_labels):
    km = KMeans(n_clusters=num_labels)
    km.fit(embeds)
    labels = km.predict(embeds)
    return labels


def get_scores(save_dir, embeds, gt_labels):
    gt_labels = np.array(gt_labels).squeeze()
    n_labels = np.unique(gt_labels).shape[0]

    # birch
    pred_labels  = birch_labels(embeds, n_labels)
    birch_nmi = nmi(gt_labels, pred_labels)
    birch_ari = ari(gt_labels, pred_labels)
    birch_chs = chs(embeds, pred_labels)
    birch_sil = sil(embeds, pred_labels)

    # kmeans
    pred_labels  = kmeans_labels(embeds, n_labels)
    kmeans_nmi = nmi(gt_labels, pred_labels)
    kmeans_ari = ari(gt_labels, pred_labels)
    kmeans_chs = chs(embeds, pred_labels)
    kmeans_sil = sil(embeds, pred_labels)
    
    return {
        "birch": {
            "normalised_mutual_info": birch_nmi,
            "adjusted_rand_index": birch_ari,
            "calinski_harabasz_score": birch_chs,
            "sillhouette_score": birch_sil
        },
        "kmeans": {
            "normalised_mutual_info": kmeans_nmi,
            "adjusted_rand_index": kmeans_ari,
            "calinski_harabasz_score": kmeans_chs,
            "sillhouette_score": kmeans_sil
        },
    }