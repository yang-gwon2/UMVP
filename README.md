<div align="center">
<h1>U-MVP: Encode Locally, Decode Globally for Feed-Forward 3D Gaussian Splatting</h1>

<a href="https://arxiv.org/abs/2612.04098"><img src="https://img.shields.io/badge/arXiv-2612.04098-b31b1b" alt="arXiv"></a>
<a href="https://yang-gwon2.github.io/UMVP/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>

[Seungkwon Yang](https://github.com/yang-gwon2)<sup>*</sup>, [Gyeongjin Kang](https://gynjn.github.io/info/)<sup>*</sup>, [Hwasik Jeong](https://github.com/HwasikJeong), [Byeongjin Kang](https://namul2.github.io/), [Hyeongbhin Cho](https://github.com/Hyeongbhin-Cho), [Eunbyung Park](https://silverbottlep.github.io/index.html)

<sup>*</sup>Equal contribution
</div>

Official repo for the paper "**U-MVP: Encode Locally, Decode Globally for Feed-Forward 3D Gaussian Splatting**"

## Speed

| Views | MVP eager (s) | U-MVP eager (s) | Speedup | MVP compiled (s) | U-MVP compiled (s) | Speedup |
|------:|--------------:|----------------:|--------:|-----------------:|-------------------:|--------:|
|    16 |         0.054 |           0.062 |  0.86×  |            0.030 |              0.027 |  1.13×  |
|    32 |         0.106 |           0.119 |  0.89×  |            0.061 |              0.053 |  1.16×  |
|    64 |         0.217 |           0.233 |  0.93×  |            0.135 |              0.108 |  1.25×  |
|   128 |         0.455 |           0.477 |  0.95×  |            0.293 |              0.235 |  1.25×  |
|   192 |         0.740 |           0.741 |  1.00×  |            0.500 |              0.382 |  1.31×  |
|   256 |         1.128 |           1.026 |  1.10×  |            0.810 |              0.551 |  1.47×  |
|   384 |         1.935 |           1.661 |  1.17×  |            1.443 |              0.942 |  1.53×  |
|   512 |         2.901 |           2.371 |  1.22×  |            2.248 |              1.408 |  1.60×  |
|   640 |         4.023 |           3.148 |  1.28×  |            3.193 |              1.948 |  1.64×  |

*Reconstruction time (seconds) at 960x540 on one B200 (bf16, PyTorch SDPA attention, no FA4): network forward up to the Gaussians, excluding rendering. Compiled: the network up to the Gaussians is wrapped in `torch.compile(fullgraph=True, dynamic=False)` and rendering stays eager. U-MVP's numbers are what `--compile` gives. MVP's code has no such flag, so for its column we applied the same wrapper to MVP's network in our benchmark script.*

## Installation

```bash
# 1. Clone the repository
# If starting fresh (clone everything at once):
git clone --recurse-submodules https://github.com/yang-gwon2/UMVP.git

# If already cloned (initialize submodules):
git submodule update --init --recursive

# 2. Create and activate conda environment
conda create -n umvp python=3.11 -y
conda activate umvp

# 3. Install dependencies (adjust CUDA version in requirements.txt to match your system)
pip install -r requirements.txt

# 4. Install CUDA kernels
cd rendering_cuda
pip install . --no-build-isolation
cd ../sh_cuda
pip install . --no-build-isolation
```

## Checkpoints
The model checkpoint is hosted on [HuggingFace](https://huggingface.co/skyang0/UMVP) ([umvp_960x540](https://huggingface.co/skyang0/UMVP/resolve/main/umvp_960x540.pt?download=true)).
Place `umvp_960x540.pt` in the repository root; `configs/inference.yaml` points to `./umvp_960x540.pt`.

## Data

For training and evaluation, we used the DL3DV dataset after applying undistortion preprocessing with this [script](https://github.com/arthurhero/Long-LRM/blob/main/data/prosess_dl3dv.py), originally introduced in [Long-LRM](https://arthurhero.github.io/projects/llrm/index.html).

Download the DL3DV benchmark dataset from [here](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark/tree/main), and apply undistortion preprocessing.

For benchmark data, we provide preprocessed version originally sourced from the [RayZer](https://github.com/hwjiang1510/RayZer) repository. You can find the preprocessed data [here](https://huggingface.co/datasets/hwjiang/DL3DV-benchmark-preprocessed/resolve/main/dl3dv_benchmark.zip?download=true). Thanks to [Hanwen Jiang](https://hwjiang1510.github.io/) for sharing the preprocessed data.

The scene lists in `data/*.txt` are relative to `data/`. Place (or symlink) each dataset there:

```
data/
├── dl3dv_undistort_hr/       # DL3DV training scenes     (data/dl3dv_train.txt)
├── dl3dv_undistort_hr_test/  # DL3DV benchmark scenes    (data/dl3dv_benchmark.txt)
├── tandt/                    # Tanks&Temples train, truck (data/tandt_eval.txt)
└── mipnerf360/               # Mip-NeRF360, 9 scenes     (data/mip_eval.txt)
```

## Inference

`configs/inference.yaml` evaluates 16 input views on the DL3DV benchmark. For the other settings in the paper, change `data.num_input_frames`, `data.input_frame_select_type`, `data.data_path` and `data.json_path` (`kmeans` input selection is available for 16, 32, 64 and 128 views on DL3DV, and 16 and 32 views on Tanks&Temples with `data/tnt_fold_8_kmeans_input_idx.json`).

```bash
# inference
CUDA_VISIBLE_DEVICES=0 python inference.py --config configs/inference.yaml

# inference with the network compiled (torch.compile) up to the Gaussians; rendering stays eager
CUDA_VISIBLE_DEVICES=0 python inference.py --config configs/inference.yaml --compile

# print the network time per scene (forward start to just before rasterization)
CUDA_VISIBLE_DEVICES=0 python inference.py --config configs/inference.yaml --check_time
```

## Train

Update the `configs/api_keys.yaml` with your own personal wandb api key.

The VGG-19 weights for the perceptual loss are downloaded automatically to `./imagenet-vgg-verydeep-19.mat` on the first run.

Training has three stages. Each stage saves to `experiments/checkpoints/umvp_stage{1,2,3}` and the next stage starts from the latest checkpoint of the previous one.

If you have enough GPU memory, disable gradient checkpointing in `_ckpt` in `model/umvp.py`.

```bash
# Example for single GPU training
CUDA_VISIBLE_DEVICES=0 python train_single.py --config configs/train_stage1.yaml

# Example for multi GPU training (stage 1, then stage 2)
torchrun --nproc_per_node 8 --nnodes 1 \
         --rdzv_id 1234 --rdzv_endpoint localhost:8888 \
         train.py --config configs/train_stage1.yaml
torchrun --nproc_per_node 8 --nnodes 1 \
         --rdzv_id 1234 --rdzv_endpoint localhost:8888 \
         train.py --config configs/train_stage2.yaml

# Stage 3 uses its own trainer
torchrun --nproc_per_node 8 --nnodes 1 \
         --rdzv_id 1234 --rdzv_endpoint localhost:8888 \
         train_stage3.py --config configs/train_stage3.yaml
```

## Citation
```
@inproceedings{yang2026umvp,
  title     = {U-MVP: Encode Locally, Decode Globally for Feed-Forward 3D Gaussian Splatting},
  author    = {Yang, Seungkwon and Kang, Gyeongjin and Jeong, Hwasik and
               Kang, Byeongjin and Cho, Hyeongbhin and Park, Eunbyung},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Related project

This project is built on many amazing research works, thanks a lot to all the authors for sharing!

- [MVP](https://github.com/Gynjn/MVP)
- [Gaussian-Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [gsplat](https://github.com/nerfstudio-project/gsplat)
- [LVSM](https://github.com/haian-jin/LVSM)
- [Long-LRM](https://github.com/arthurhero/Long-LRM)
- [LaCT](https://github.com/a1600012888/LaCT)
- [iLRM](https://github.com/Gynjn/iLRM)
- [ProPE](https://github.com/liruilong940607/prope)
- [LVT](https://toobaimt.github.io/lvt/)

## ACKNOWLEDGEMENTS

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korean government (MSIT) under the following projects: (No. RS-2024-00457882, AI Research Hub Project); (No. RS-2025-25441838, Development of a human foundation model for human-centric universal artificial intelligence and training of personnel); and (No. RS-2026-25517417, Development of Compression, Reconstruction, and Rendering Technologies for Free-viewpoint Media). This research was also supported by the Advanced GPU Utilization Support Program funded by the Government of the Republic of Korea (Ministry of Science and ICT) and by the AI Seoul Tech Research Support Program of the Seoul Future Foundation.
