# SpectralSplats: Robust Differentiable Tracking via Spectral Moment Supervision [ECCV 2026]


Official implementation. [Project page](https://avigailco.github.io/SpectralSplats/).

<p align="left">
  <img src="img/basketball.jpg" alt="SpectralSplats basketball results" width="50%">
</p>

## Installation

Use a Linux machine with an NVIDIA GPU and Conda. The setup builds CUDA extensions, so the GPU must be available during installation. The environment specifies Python 3.11, PyTorch 2.4.1, and CUDA 12.1.

Clone the repository (the required third-party source folders are included):

```bash
git clone https://github.com/avigailco/SpectralSplats.git
cd SpectralSplats
```

Create the Conda environment and install the required dependencies:

```bash
bash setup.sh
conda activate spectralsplats
python -m pip install gdown pycocotools
```

## Data

Download the data:

```bash
gdown --fuzzy "https://drive.google.com/file/d/1WrHFagI4Mww5VB5cXGm5zgkFFPxI_S17/view?usp=sharing" -O oracle_exp.tar.gz
```

Extract the archive:

```bash
mkdir -p data
tar -xzf oracle_exp.tar.gz -C data
```

The examples below assume the data is placed under:

```text
data/oracle_from_sc4d/
```

For example:

```text
data/
└── oracle_from_sc4d/
    └── dancing_spiderman/
        ├── dancing_spiderman_deformed.ply
        ├── -180.0/
        │   ├── 0.png
        │   ├── 1.png
        │   └── ...
        ├── -90.0/
        ├── 0.0/
        ├── 90.0/
        └── ...
```

The PLY file provides the initial Gaussians. The angle-named directories contain synchronized supervision frames, with numeric filenames in temporal order. Training selects `n_views` from the available angles; the loader prints the selected views. For the PNG directory format, it loads all available frames in each selected view, so each view should contain the same number of frames.

## Training

To run SpectralSplats on a single sequence:

```bash
python train.py \
    --config configs/specsplats_optimize.yaml \
    --target_path ./data/oracle_from_sc4d/dancing_spiderman/dancing_spiderman_deformed.ply \
    --specify_supervision ./data/oracle_from_sc4d/dancing_spiderman \
    image_loss_type=spectral n_views=4 report_to_wandb=False
```

`--target_path` selects the initial Gaussian PLY, and `--specify_supervision` selects the sequence's supervision directory. Use `--output_base /path/to/results` to change the output root.

Both configs enable W&B by default. To enable uploads, configure the entity and project in `train.py:init_wandb` for your account before using `report_to_wandb=True`.

## Evaluation and outputs

Evaluation runs automatically at the end of training. No separate evaluation command is needed. The run directory has this structure:

```text
Outputs/Oracle/<target>/<target>_<timestamp>/
├── run_log/
│   ├── config.json
│   ├── cmd_args.txt
│   └── code_files/
└── Final_Output/
    ├── final_metrics.json
    ├── comparison/train_view/
    ├── Checkpoints/
    │   ├── point_cloud.ply
    │   ├── point_cloud_c.ply
    │   └── timenet.pth
    └── final_output/
```

`final_metrics.json` contains the frame-averaged `psnr`, `ssim`, and `lpips` values.

To inspect the metrics, replace the example path with the run directory printed during training:

```bash
python -m json.tool /path/to/run/Final_Output/final_metrics.json
```

`comparison/train_view/` contains the rendered frames used for this evaluation. With the standard config (`only_quick_final_test=False`), `final_output/` contains GIFs and MP4s rendered from 32 angles, plus masks, for visual inspection. With `only_quick_final_test=True`, the final quick GIFs are saved under `render/` and `render_90/` instead.

## Acknowledgements

Our code builds on [Gaussian See, Gaussian Do (GSGD)](https://github.com/GSGD-MotionTransfer/GSGD) and [SC4D](https://github.com/JarrentWu1031/SC4D). We thank the authors for making their code publicly available.

Third-party components retain their own licenses and author notices; see [NOTICE](NOTICE). In particular, the Gaussian rasterizer, `simple-knn`, and upstream kNN kernels have non-commercial terms. The root Apache license does not replace those third-party licenses.
