import os, io
from bs4 import BeautifulSoup
from PIL import Image, ImageOps

INPUT_FOLDER = r"C:\Users\dmi83\Downloads\archive\in--"
OUTPUT_FOLDER = r"E:\Projects\ocr_datasets\alpr\recogn\latin\kaggle\out--"
LEGACY_SIZE = 150

XML_TEMPLATE = '''<annotation>	<filename>{}</filename>	<size>		<width>{}</width>		<height>{}</height>		<depth>3</depth>	</size>	<object>	
<text>{}</text></object></annotation>'''

files_xml = [os.path.join(INPUT_FOLDER, name) for name in os.listdir(INPUT_FOLDER) if name.split('.')[-1].lower() == "xml"]

for i, file_xml in enumerate(files_xml):
    print(f'Processing [{i:3d}/{len(files_xml):3d}]: {file_xml}')

    dom = BeautifulSoup(io.open(file_xml, mode="r", encoding="utf-8").read(), features='xml')
    annotation = dom.find('annotation')

    if not annotation or len(annotation) == 0:
        print(f'{file_xml} has no annotation')
        continue

    file_jpg = os.path.join(INPUT_FOLDER, annotation.find('filename').text)
    if not os.path.isfile(file_jpg):
        print(f'{file_jpg} do not exist')
        continue

    image = Image.open(file_jpg).convert('RGB')

    for j, object in enumerate(annotation.find_all('object')):
        text = object.findChildren('name')[0].contents[0]
        bndbox = object.find('bndbox')
        
        xmin, ymin, xmax, ymax = [int(bndbox.findChildren(t)[0].contents[0]) for t in ['xmin', 'ymin', 'xmax', 'ymax'] ]

        plate = ImageOps.contain(image.crop((xmin, ymin, xmax, ymax)), (LEGACY_SIZE, LEGACY_SIZE))

         # Write result    
        fname = f"{text}___{'.'.join(os.path.basename(file_xml).split('.')[:-1])}_{j}"
        img_name = f'{fname}.jpg'
        plate.save(os.path.join(OUTPUT_FOLDER, img_name))
        xml_data = XML_TEMPLATE.format(img_name, plate.size[0], plate.size[1], text)
        with open(os.path.join(OUTPUT_FOLDER, f'{fname}.xml'), "w") as f:
            f.write(xml_data)

print('!! DONE !!')

