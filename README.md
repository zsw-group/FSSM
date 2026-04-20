# FSSM-DDI: Fusion State Space Model for Predicting Drug-Drug Interaction using Social-media and Drug Descriptions

This repository contains the code and data processing pipeline for our study on drug-drug interaction (DDI) prediction. 
The related manuscript is currently under consideration at **BMC Biology**.

## Overview
This project includes scripts for:

- training the DDI model
- testing/evaluating the trained model
- processing the raw dataset files
- loading the processed dataset for model development

## Requirements
- Python 3.10+
- PyTorch
- pandas
- numpy
- transformers
- mamba-ssm 2.2.5
- causal-conv1d 1.5.2
- other common Python packages

## Usage
### Data preprocessing

Run the preprocessing scripts in DataProcessing/ to generate the processed dataset files.

```bash
python DataProcessing.py
```

### Model training\Testing
```bash
python Trainer4DDI.py
or
python tester4DDI.py
```

## Repository Structure

```text
.
├── Trainer4DDI/        # training scripts for DDI models
├── tester4DDI/         # testing / evaluation scripts for DDI models
├── DataProcessing/     # scripts for processing raw dataset files
├── Dataset/            # raw and processed dataset files
│   ├── train.csv       # processed training set
│   └── test.csv        # processed test set
├── DataHelper/         # utilities for loading processed dataset files
└── README.md
```
## Pretrained Weights

Due to the large file size of the pretrained PubMedBERT weights (greater than 100 MB), the model files are not included in this repository.  
Users should download the pretrained weights from the official Hugging Face model page before running the code.

Official model:
- [`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)

## Contact

For any questions about the code or dataset, please contact: zsw_group(at)163.com