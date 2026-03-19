#!/bin/bash

python train_lfholo.py --color r --dataset_type DFDataset --device cuda:0
python train_lfholo.py --color g --dataset_type DFDataset --device cuda:0
python train_lfholo.py --color b --dataset_type DFDataset --device cuda:0
