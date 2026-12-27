#!/usr/bin/env bash
set -e

mkdir -p data_uhdm
cd data_uhdm

gdown "https://drive.google.com/uc?id=1bAZRuDq_bxZgxvnGtLwORV9pFKq2_kM_" -O test.tar.gz
tar xzf test.tar.gz

gdown --folder "https://drive.google.com/drive/folders/1M8TKTSOo5wnJHnznu58-JBp_qnBvgzu1" -O train_split
cat train_split/train_split* | tar xzf -
