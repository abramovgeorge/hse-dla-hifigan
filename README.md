# HiFiGAN Vocoder with PyTorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#comet-ml-project">CometML Project</a> •
  <a href="#demo-notebook">Demo Notebook</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This repository contains a solution for the HiFiGAN homework of the HSE DLA course

## Installation

Follow these steps to install the project:

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   a. `conda` version:

   ```bash
   # create env
   conda create -n project_env python=PYTHON_VERSION

   # activate env
   conda activate project_env
   ```

   b. `venv` (`+pyenv`) version:

   ```bash
   # create env
   ~/.pyenv/versions/PYTHON_VERSION/bin/python3 -m venv project_env

   # alternatively, using default python version
   python3 -m venv project_env

   # activate env
   source project_env/bin/activate
   ```

In this repo, Python 3.10 was used.

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

2. Install `pre-commit`:
   ```bash
   pre-commit install
   ```

## How To Use

To train a model and reproduce the homework submission, run the following command:

```bash
python train.py
```

To run inference on the final model use

```bash
python synthesize.py \
    inferencer.from_pretrained=path/to/hifigan/model_best.pth \
    'text="Sample text."'
```
Final model checkpoints can be found [here](https://drive.google.com/file/d/17ROQ-B871FA7LQz74uf3qV3mTcb_J0W9/view?usp=sharing), or downloaded with a script

```bash
pip install gdown
gdown 17ROQ-B871FA7LQz74uf3qV3mTcb_J0W9 -O hifigan.zip
```
To synthesize a dataset from utterances run

```bash
python synthesize.py \
    inferencer.from_pretrained=path/to/hifigan/model_best.pth \
    datasets.data_dir=path/to/test_data \
```

To synthesize a dataset from utterances run

```bash
python synthesize.py \
    inferencer.from_pretrained=path/to/hifigan/model_best.pth \
    datasets.data_dir=path/to/test_data \
    datasets.resynthesize=true
```

## CometML Project

CometML project with the report can be found [here](https://www.comet.com/abramov-g-evg/hse-dla-hifigan/)

## Demo Notebook

Google Colab demo notebook can be found [here](https://colab.research.google.com/drive/1h1EeBSj2jLjIScCIjbgCzYz2vcs-t-Ge?usp=sharing), or in a repo.

## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
