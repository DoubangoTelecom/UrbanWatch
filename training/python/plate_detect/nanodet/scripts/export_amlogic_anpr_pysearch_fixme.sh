CUDA_VISIBLE_DEVICES=-1 python tools/export_amlogic_fixme.py \
    --platforms 001,002,003,004,005,006,007,008 \
    --target pysearch \
    --out_folder amlogic_models \
    --calibration_dataset datasets/anpr_pysearch/calibration/dataset.txt \
    --cfg_path config/anpr_pysearch.yml \
    --model_path workspace/anpr_pysearch/model_best/model_best.ckpt
