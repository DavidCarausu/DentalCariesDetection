from pathlib import Path

# Pentru train
labels_train = Path("D:/Facultate/piP/labels/train")
for txt_file in labels_train.glob("*.jpg.txt"):
    new_name = txt_file.name.replace(".jpg.txt", ".txt")
    txt_file.rename(labels_train / new_name)
    print(f"✓ {txt_file.name} → {new_name}")

# Pentru val
labels_val = Path("D:/Facultate/piP/labels/val")
for txt_file in labels_val.glob("*.jpg.txt"):
    new_name = txt_file.name.replace(".jpg.txt", ".txt")
    txt_file.rename(labels_val / new_name)
    print(f"✓ {txt_file.name} → {new_name}")

print("\n✅ Gata! Acum ar trebui să meargă.")