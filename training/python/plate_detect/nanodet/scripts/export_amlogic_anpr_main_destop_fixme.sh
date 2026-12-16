CUDA_VISIBLE_DEVICES=-1 python tools/export_amlogic_fixme.py \
    --platforms 001,002,003,004,005,006,007,008 \
    --target main_desktop \
    --out_folder amlogic_models \
    --calibration_dataset datasets/anpr_main/calibration_desktop/dataset.txt \
    --cfg_path config/anpr_desktop.yml \
    --model_path workspace/anpr_desktop/model_best/model_best.ckpt
