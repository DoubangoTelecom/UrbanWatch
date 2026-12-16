# mount /dev/sda2 "/media/mamadou/TOSHIBA EXT"
python aocr/tools/dataset_build.py \
--target 'japanese' \
--in_folder '/media/mamadou/TOSHIBA EXT/Projects/ocr_datasets/alpr/recogn/japan' \
--out_folder '/home/projects/urban-watch/plate_recogn/aocr/datasets/japanese' \
--val_ratio 0.1