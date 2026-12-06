#!/usr/bin/env bash
# Downloads public datasets for four detection tasks into storage/downloads and extracts them
# into storage/imports/detection. Then run scripts/prepare_detection_datasets.py.
#   fire/smoke   D-Fire (YOLO, CC0)                      huggingface.co/datasets/Stevebirth/fire-ulm-dfire
#   helmet       Hard Hat Workers (COCO: hardhat / no-hardhat)  huggingface.co/datasets/keremberke/hard-hat-detection
#                Construction-PPE (YOLO, has no_helmet, CC BY 4.0)  Ultralytics
#   phone use    FPI-Det (head + phone boxes, MIT)       github.com/KvCgRv/FPI-Det  (Google Drive)
#                cellphone-detection-dataset (MIT)       huggingface.co/datasets/MahekDharod/cellphone-detection-dataset
#   packaging    ExpirationDate Products-Real/Synth (date/due/prod/code boxes + transcriptions, AFL-3.0)
#                huggingface.co/datasets/dimun/ExpirationDate
set -u
cd "$(dirname "$0")/../storage/downloads"
HF=https://huggingface.co/datasets
get() { mkdir -p "$(dirname "$1")"; [ -s "$1" ] && { echo "have $1"; return; }; echo "get  $1"; curl -fL --retry 3 -C - -s -o "$1.part" "$2" && mv "$1.part" "$1" || echo "FAILED $1"; }
get fire/dfire_yolo.zip            $HF/Stevebirth/fire-ulm-dfire/resolve/main/dfire_yolo_20261016.zip &
get helmet/hardhat_train.zip       $HF/keremberke/hard-hat-detection/resolve/main/data/train.zip &
get helmet/hardhat_valid.zip       $HF/keremberke/hard-hat-detection/resolve/main/data/valid.zip &
get helmet/hardhat_test.zip        $HF/keremberke/hard-hat-detection/resolve/main/data/test.zip &
get helmet/construction-ppe.zip    https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip &
get phone/cellphone_annotated.zip  $HF/MahekDharod/cellphone-detection-dataset/resolve/main/annotated_data.zip &
get packaging/Products-Real.zip    $HF/dimun/ExpirationDate/resolve/main/Products-Real.zip &
get packaging/Products-Synth.zip   $HF/dimun/ExpirationDate/resolve/main/Products-Synth.zip &
wait
if [ ! -s phone/FPI-Det.zip ] && command -v gdown >/dev/null; then
  mkdir -p phone; gdown -q 1nObrvOSJfj2dzRcW9cGdV6yu6iurWcVo -O phone/FPI-Det.zip || echo "FAILED phone/FPI-Det.zip (Google Drive)"
fi
# Extract into storage/imports/detection (existing files are kept)
I=../imports/detection; mkdir -p $I
unzip -qn fire/dfire_yolo.zip -d $I/
unzip -qn helmet/construction-ppe.zip -d $I/
for s in train valid test; do mkdir -p $I/hardhat-workers/$s; unzip -qn helmet/hardhat_$s.zip -d $I/hardhat-workers/$s; done
unzip -qn packaging/Products-Real.zip -d $I/
unzip -qn packaging/Products-Synth.zip -d $I/
[ -d $I/fpi-det ] || { unzip -qn phone/FPI-Det.zip -d $I/ && mv $I/reorganized_dataset $I/fpi-det; }
echo ALL-DONE
