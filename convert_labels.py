import json
import os


def convert_to_yolo_labels(base_path, split):
    ann_dir = os.path.join(base_path, split, 'ann')
    img_dir = os.path.join(base_path, split, 'img')
    # YOLO are nevoie de un folder numit 'labels' lângă 'img'
    label_dir = os.path.join(base_path, split, 'labels')

    os.makedirs(label_dir, exist_ok=True)

    class_map = {"Tooth": 0, "Caries": 1, "Cavity": 2, "Crack": 3}

    for json_file in [f for f in os.listdir(ann_dir) if f.endswith('.json')]:
        with open(os.path.join(ann_dir, json_file), 'r') as f:
            data = json.load(f)

        img_w, img_h = data['size']['width'], data['size']['height']
        yolo_lines = []

        for obj in data['objects']:
            title = obj['classTitle']
            if title in class_map and obj['points']['exterior']:
                class_id = class_map[title]
                points = obj['points']['exterior']
                # Normalizare coordonate
                coords = [f"{p[0] / img_w:.6f} {p[1] / img_h:.6f}" for p in points]
                yolo_lines.append(f"{class_id} {' '.join(coords)}")

        # Salvăm .txt cu același nume ca imaginea
        txt_name = json_file.replace('.json', '.txt')
        with open(os.path.join(label_dir, txt_name), 'w') as f_out:
            f_out.write('\n'.join(yolo_lines))


# Setează calea ta din imagine
base_path = r'D:\Facultate\piP'
convert_to_yolo_labels(base_path, 'train')
convert_to_yolo_labels(base_path, 'valid')
print("Labels create în train/labels și valid/labels!")