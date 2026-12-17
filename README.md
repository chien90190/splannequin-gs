# Splannequin: Freezing Monocular Mannequin-Challenge Footage with Dual-Detection Splatting
## WACV 2026
### [Project Page](https://chien90190.github.io/splannequin/) | [arXiv Paper](https://arxiv.org/abs/2512.05113) | [Dataset](https://huggingface.co/datasets/chien90190/Splannequin)

![block](assets/teaser.jpg)

(Top) A monocular Mannequin-Challenge video is intended to resemble large-scale frozen frames, yet real-world recordings inevitably contain slight body movements. The red crops across successive frames (Ii) highlight these noticeable movements. (Bottom) After our processing, every crop (green boxes) of successive frames remains perfectly static. Splannequin analyzes the entire video and resynthesizes a temporally consistent sequence of views at t* while preserving overall visual fidelity.

## Environmental Setups

Please follow the [3D-GS](https://github.com/graphdeco-inria/gaussian-splatting) to install the relative packages.

```shell
git clone https://github.com/chien90190/splannequin-gs.git
cd splannequin-gs
mkdir models
git submodule update --init --recursive
conda create -n splannequin python=3.8 -y
conda activate splannequin

# the CUDA submodules build with CUDA 11.7 and gcc-10
module load cuda/11.7
export CC=/usr/bin/gcc-10
export CXX=/usr/bin/g++-10

pip install -r requirements.txt
pip install -e submodules/depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn
```


## Before Training

### Pre-trained Models
Download `EvaluationNet.pth.tar` following the instructions at [ViewEvaluationNet](https://github.com/zijunwei/ViewEvaluationNet) and place it in the `./models/` directory. This model is used for `aesthetic` evaluation mode.

### Splannequin Dataset
The [Hugging Face dataset](https://huggingface.co/datasets/chien90190/Splannequin) lists the 10 scenes in `dataset.csv` (YouTube link, time range, fps). Download the frames and run COLMAP on them:

```shell
# 1. Get the scene list
wget -P data https://huggingface.co/datasets/chien90190/Splannequin/resolve/main/dataset.csv

# 2. Download frames from YouTube into ./data/splannequin/<scene>/images (needs ffmpeg)
python scripts/download.py

# 3. Run COLMAP on every scene
python scripts/colmap.py ./data/splannequin --gpu
```
The Hugging Face dataset also has the COLMAP results of the paper (`<scene>/sparse`, `database.db`). Due to YouTube encoding changes, re-downloaded frames may differ slightly from the original ones, so we recommend running COLMAP on your own frames instead of using these. `colmap.py` skips a scene that already has a reconstruction.

Each scene folder then looks like:

```shell
video_folder/
├── images/       <-- Input
├── sparse/       <-- Output
├── database.db   <-- Output
```

### Prepare Your Own Data
To process your own videos, organize your data as follows:
```shell
my_video/
└── images/
    ├── 0001.png
    └── 0002.png
```

Then run the reconstruction script pointing to the parent folder:
```shell
python scripts/colmap.py path/to/my_video --gpu
```

## Training

To train a scene such as `1.1`, run

```shell
bash scripts/train.sh ./data/splannequin/1.1              # Splannequin, saved to ./exp/splannequin/1.1
bash scripts/train.sh ./data/splannequin/1.1 --baseline   # 4DGS baseline, saved to ./exp/baseline/1.1
```

## Rendering

`render.py` has these rendering modes:

- `normal`: renders the scene as a video with regular time running.
- `fixed-time-view`: fix the entire scene in a single timestamp. 
- `time-sweeping-view`: select a view and then run the timestamps.
- `fixed-time-smooth`: fix the entire scene in a single timestamp with an interpolated original trajectory.

`scripts/render.sh` renders `normal` and `fixed-time-view` into `<model>/eval/ours_<iteration>/<mode>/`; for the other modes, change `--render_modes` in the script.

```shell
# freeze at every 8th frame (one video per frozen time)
bash scripts/render.sh ./exp/splannequin/1.1

# freeze at selected ones only (index i is frame 8*i)
bash scripts/render.sh ./exp/splannequin/1.1 0,1,2,3,4
```

## Evaluation

The following script scores the `fixed-time-view` videos with `aesthetic` (ViewEvaluationNet), `musiq`, `topiq_nr`, `hyperiqa`, and `clipiqa`, and writes the results to `./results/<method>/<metric>/`.

```shell
bash scripts/eval.sh ./exp/splannequin/1.1
```

### Evaluation by COVER
Follow the instruction in [COVER](https://github.com/taco-group/COVER) to process the videos.

## Contributions

**This project is still under development. Please feel free to raise issues or submit pull requests to contribute to our codebase.**


Some source code of ours is borrowed from [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [K-planes](https://github.com/Giodiro/kplanes_nerfstudio), [HexPlane](https://github.com/Caoang327/HexPlane), [TiNeuVox](https://github.com/hustvl/TiNeuVox), [Depth-Rasterization](https://github.com/ingra14m/depth-diff-gaussian-rasterization), [4DGaussians](https://github.com/hustvl/4DGaussians). We sincerely appreciate the excellent works of these authors.

## Citation

```
@InProceedings{chien2026splannequin,
  author    = {Hao-Jen Chien and Yi-Chuan Huang and Chung-Ho Wu and Wei-Lun Chao and Yu-Lun Liu},
  title     = {Splannequin: Freezing Monocular Mannequin-Challenge Footage with Dual-Detection Splatting},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  month     = {March},
  year      = {2026},
}
```
