# Setup instructions

## Environment setup
Build container and enter it:
```bash
docker build -f Dockerfile.affectembed -t affectembed .
docker run                                  \
    --runtime=nvidia                        \
    --memory=25gb                           \
    --detach                                \
    --restart unless-stopped                \
    -v $PROJ_ROOT:/root/affectembed         \
    -v $DATASET_ROOT:/root/datasets         \
    --name affectembed                      \
    --shm-size=25gb                         \
    affectembed
docker exec -it affectembed sh
cd /root/affectembed
```
where $PROJ_ROOT is the root directory of this project, and $DATASET_ROOT is the path to the directory that contains all the downloaded datasets.

Create a conda environment in the container, and create a directory for model checkpoints:
```bash
conda env create -f environment.yml
conda activate affectembed
mkdir saved_models
```

## Data 

### Accessing data
The following are direct links to websites that host the datasets used in the paper:
1. [RAVDESS - (RES in the paper)](https://zenodo.org/records/1188976)
2. [CAVES - (CVS in the paper)](https://www.kaggle.com/datasets/nguyenthanhlim/cantonese-audio-visual-emotional-speech-caves)
3. [eNTERFACE'05 - (e'05 in the paper)](https://enterface.net/enterface05/emotion.html)
4. [CREMA-D - (CED in the paper)](https://gitlab.com/cs-cooper-lab/crema-d-mirror)


### Preprocessing 
Video features are extracted using Openface 2.0. It is easiest to use the official image, as in `Dockerfile.openface` to create a new container, while mounting the same volumes as before so the other one also has access to the files generated:
```bash
docker build -f Dockerfile.openface -t openface .
docker run                                  \
    --runtime=nvidia                        \
    --memory=25gb                           \
    --detach                                \
    --restart unless-stopped                \
    -v $PROJ_ROOT:/root/affectembed         \
    -v $DATASET_ROOT:/root/datasets         \
    --name affectembed                      \
    --shm-size=25gb                         \
    affectembed
```

For each dataset:
1. Change dataset root in the `configs/config_pretrain.yml` and `configs/config_visualise.yml` to point to your data root for this dataset. Select the dataset you wish to preprocess by changing the  `training->dataset` field.

2. Generate audio features:
   ```bash
   python -m affectembed.datasets process_audio
   ```

3. To generate video features, enter the openface container:
   ```bash
   docker exec -it openface sh
   cd /root/affectembed
   python affectembed/datasets/preprocess_videos.py $ds_root $ext
   ```
   where `$ds_root` is the root of the dataset currently being processed, and `$ext` is the video extension, such as `mp4`, `mpeg`  etc.

4. Generate manifest for the data:
   ```bash
   python -m affectembed.datasets generate_manifest --ext $ext
   ```
   where `$ext` is the extention of the video files for this dataset.


## Clustering visualisation
For each dataset:
1. Run pretraining, and note the name of the run:
   ```bash
   python -m affectembed.train pretrain  \
       --name test                       \
       --config affectembed/configs/config_pretrain
   ```

2. Run visualisation for lowest-loss checkpoints before and after application of GRL. Typically epochs 1500 and 2499, respectively.

   ```bash
   python -m affectembed.train visualise \
       --pretrained-name $name           \
       --config affectembed/configs/config_visualise
   ```
   where $name is the output directory of the model's checkpoints

3. Open the `affectembed/notebooks/visualise_embeddings.ipynb` notebook and replace the `model_name` var in the last cell with your `$name`. This will automatically show the clustering metrics and visualisations for the lowest-loss `*.pkl` file in the model checkpoint directory.
