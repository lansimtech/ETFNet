# ETFNet

Official PyTorch implementation of:

**ETFNet: An Efficient Transformer-Based RGB–IR Fusion Network for UAV Object Detection**

[Paper](https://doi.org/10.1016/j.inffus.2026.104658)

## Installation

```bash
git clone https://github.com/lansimtech/ETFNet.git
cd ETFNet
pip install -r requirements.txt
```

## Datasets

ETFNet is evaluated on the following RGB–infrared UAV datasets:

- [DroneVehicle](https://github.com/VisDrone/DroneVehicle)
- [VTUAV-Det](https://nnnnerd.github.io/RGBTDronePerson/)
- [RGBTDronePerson](https://nnnnerd.github.io/RGBTDronePerson/)

Download the datasets from their official pages and update the dataset paths in the corresponding configuration files.

## Usage

Use the provided scripts and configuration files to train, evaluate, and run inference with ETFNet.

## Citation

If you use ETFNet in your research, please cite our paper:

```bibtex
@article{nguyen2026etfnet,
  title   = {ETFNet: An Efficient Transformer-Based RGB--IR Fusion Network for UAV Object Detection},
  author  = {Nguyen, Thi Lan and Tran, Cao Truong and Nguyen, Dinh Tan},
  journal = {Information Fusion},
  year    = {2026},
  pages   = {104658},
  doi     = {10.1016/j.inffus.2026.104658},
  url     = {https://doi.org/10.1016/j.inffus.2026.104658}
}
```

## License

ETFNet is distributed under the GNU Affero General Public License v3.0. See [`LICENSE`](LICENSE) for details.

## Acknowledgements

ETFNet is developed based on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). We thank the authors of [DroneVehicle](https://github.com/VisDrone/DroneVehicle), [VTUAV-Det](https://nnnnerd.github.io/RGBTDronePerson/), and [RGBTDronePerson](https://nnnnerd.github.io/RGBTDronePerson/) for making their datasets publicly available.
