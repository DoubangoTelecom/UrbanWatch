# Based on https://github.com/Amlogic-NN/amlnn-toolkit/blob/main/amlnn_toolkit/example/mobilenet/mobilenet.py
import argparse, os, pathlib, shutil
from amlnn.api import AMLNN
from nanodet.util import cfg, load_config

def main(cfg, args):
    # Create out folder
    if not os.path.exists(args.out_folder):
        os.makedirs(args.out_folder)

    # FIXME(dmi): this part is deactivated because we don't have pytorch models (need to re-train)
    if False:
        # Generate the TfLite file
        # Not using ONNX because it fails with error "RuntimeError: Model quantization statistics values (QSVs) are required for the input recipe. This can be obtained by running calibration on sample dataset."
        tflite_python_file_path = os.path.join(pathlib.Path(__file__).parent.resolve(), "export_tflite.py")
        tflite_out_file_pth = os.path.join(args.out_folder, f"temp_anpr_detect_{args.target}.tflite")
        tflite_sh_script = f''' 
            CUDA_VISIBLE_DEVICES=-1 python {tflite_python_file_path} \
            --config {args.cfg_path} \
            --weights {args.model_path} \
            --out_path {tflite_out_file_pth} \
            --per_channel "False" \
            --int16_activation "False" \
            --calibration_dataset {args.calibration_dataset} \
            --opset_version 18
        '''
        print('Script to generate TfLite model:', tflite_sh_script)
        assert os.system(tflite_sh_script) == 0, 'Parser failed'
    else:
        print("THIS PART OF THE CODE NOT CORRECT -> TFLITE model path hard-coded")
        tflite_file_name = f'anpr_detect_{args.target}.tflite'
        tflite_out_file_pth = os.path.join(args.out_folder, f'temp_{tflite_file_name}')
        shutil.copyfile(
            os.path.join(pathlib.Path(__file__).parent.resolve(), "../inference_models/", tflite_file_name), 
            tflite_out_file_pth
        )
        
    
    platforms = args.platforms.split(',')
    assert len(platforms) > 0, "Empty list of platforms"
    for i, platform in enumerate(platforms):
        print('[{:d}/{:2d}] Processing platform {}'.format(i, len(platforms), platform))

        # Create output folder
        print('Create output folder...')
        amlnn_folder = os.path.join(args.out_folder, platform)
        if not os.path.exists(amlnn_folder):
            os.makedirs(amlnn_folder)

        print('Create AMLNN processor...')
        amlnn = AMLNN()

        print('Loading TfLite model...')        
        amlnn.load_tflite(model=tflite_out_file_pth, quantized_model=True)
        
        # Configure
        print('Configuring...')
        amlnn.config(
            quantized_dtype=args.quantized_dtype, 
            target_platform=f"PRODUCT_PID0XA{platform.zfill(3)}",
            normalization_mean=cfg.data.val.pipeline.normalize[0],
            normalization_std=cfg.data.val.pipeline.normalize[1],
            inference_input_type="uint8",
            inference_output_type="float32",
            export_intermediate=False,
            output_dir=amlnn_folder,
        )
        
        print('Building...')
        amlnn.compile()

        print('Exporting...')
        amlnn.export_adla()

        # rename the output file
        print('Moving adla file....')
        file_name = os.path.basename(tflite_out_file_pth).split('.')[0] + '.adla'
        os.rename(os.path.join(amlnn_folder, file_name), f'{os.path.join(amlnn_folder, f"aocr_{args.target}.adla")}.{platform.zfill(3)}')

        print('Deiniting....')
        amlnn.uninit()

    # Remove tflite file
    os.remove(tflite_out_file_pth)

def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Convert .pth or .ckpt model to amlnn plus quantization.",
    )
    parser.add_argument("--cfg_path", type=str, required=True, help="Path to .yml config file.")
    parser.add_argument("--target", type=str, required=True, help="Must be 'anpr_latin' or 'anpr_chinese' or 'anpr_korean' or 'anpr_japanese")
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to .ckpt model."
    )
    parser.add_argument(
        "--calibration_dataset", type=str, required=True, help="TXT file listing images to use for calibration. Built using scripts/calib_*.py"
    )
    parser.add_argument(
        "--out_folder", type=str, default="amlogic_models", help="Onnx model output path."
    )
    parser.add_argument(
        "--platforms", type=str, default='001,002,003,004,005,006,007,008', help="Comma separated list of platforms. Check list at https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_toolkit"
    ) # FIXME(dmi): 007 and 008 do not work
    parser.add_argument(
        "--quantized_dtype", type=str, default='w8a8', help="One of w8a8, w4a8, w4a16..."
    )
    
    return parser.parse_args() 

if __name__ == "__main__":
    print("Execute this file using [amlogic] conda env on the RTX4060 machine")
    os.environ['AMLNN_ENABLE_CHANNEL_LAST_IO']=str(True) # always channels last
    args = parse_args()
    cfg_path = args.cfg_path
    load_config(cfg, cfg_path)
    main(cfg, args)
    print('!!!Done!!!')