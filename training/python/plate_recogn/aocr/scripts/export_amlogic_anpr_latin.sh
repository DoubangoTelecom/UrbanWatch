CUDA_VISIBLE_DEVICES=-1 python aocr/tools/export_amlogic.py \
    --platforms 001,002,003,004,005,006,007,008 \
    --quantized_dtype w8a8 \
    --target anpr_latin \
    --out_folder amlogic_models \
    --calibration_dataset datasets/latin/calibration/dataset.txt \
    --cfg_path configs/config_anpr_latin.yml \
    --model_path saved_models/anpr_latin/best_norm_ED.pth
