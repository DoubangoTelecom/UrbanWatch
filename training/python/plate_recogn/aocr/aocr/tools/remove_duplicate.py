import os
import shutil

IMAGE_EXTs = ['tif','png','jpg','jpeg','bmp']

FOLDER_PATH_IN = 'E:/Projects/ocr_datasets/alpr/garbage2'
FOLDER_PATH_OUT = 'E:/Projects/ocr_datasets/alpr/garbage'

assert(FOLDER_PATH_IN != FOLDER_PATH_OUT)

files = [os.path.join(FOLDER_PATH_IN, name) for name in os.listdir(FOLDER_PATH_IN) if name.split('.')[-1].lower() in IMAGE_EXTs]
assert len(files) > 0, f'Folder ({FOLDER_PATH_IN}) is empty'

filter = {}

for index, img_path in enumerate(files):
    print(f'Processing {index}/{len(files)}...')
    
    if img_path.split('.')[-1] == 'xml':
        continue
    name = os.path.basename(img_path).split('__')[0]
    if name in filter:
        continue
    filter[name] = 'ok'
    name = os.path.basename(img_path)

    try:
        shutil.copyfile(os.path.join(FOLDER_PATH_IN, name.replace('.jpg', '.xml')), os.path.join(FOLDER_PATH_OUT, name.replace('.jpg', '.xml')))
        shutil.copyfile(os.path.join(FOLDER_PATH_IN, name), os.path.join(FOLDER_PATH_OUT, name))
    except:
        continue

print('!!! DONE !!!')
    
    
    