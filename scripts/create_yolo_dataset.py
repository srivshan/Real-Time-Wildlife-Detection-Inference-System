import json
import shutil
from pathlib import Path
import pandas as pd
from tqdm import tqdm



CSV_PATH = "small_balanced_70.csv"

DETECTION_JSON = (
    "iwildcam2022_mdv4_detections.json"
)

SOURCE_ROOT = Path(
    "small_filtered_dataset"
)

OUTPUT_ROOT = Path(
    "yolo_dataset"
)


for split in ["train", "val"]:

    (
        OUTPUT_ROOT /
        "images" /
        split
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        OUTPUT_ROOT /
        "labels" /
        split
    ).mkdir(
        parents=True,
        exist_ok=True
    )




df = pd.read_csv(CSV_PATH)

with open(
    DETECTION_JSON,
    "r"
) as f:
    detections = json.load(f)


det_lookup = {
    item["file"]: item
    for item in detections["images"]
}


copied = 0
missing = 0
empty_boxes = 0


for _, row in tqdm(
    df.iterrows(),
    total=len(df)
):

    split = row["split"]

    image_path = row["image_path"]

    image_name = Path(
        image_path
    ).name

    split_folder = (
        SOURCE_ROOT /
        split
    )

    matches = list(
        split_folder.glob(
            f"**/{image_name}"
        )
    )

    if len(matches) == 0:
        missing += 1
        continue

    src_img = matches[0]

    relative_path = (
        f"train/{src_img.name}"
    )

    det_data = det_lookup.get(
        relative_path
    )

    if det_data is None:
        empty_boxes += 1
        continue


    detections_list = det_data.get(
        "detections",
        []
    )

    animal_boxes = []

    for det in detections_list:

        category = det.get(
            "category"
        )

        confidence = det.get(
            "conf",
            0
        )

        if (
            category == "1"
            and confidence >= 0.5
        ):

            animal_boxes.append(
                det["bbox"]
            )


    if len(animal_boxes) == 0:
        empty_boxes += 1
        continue




    dst_img = (
        OUTPUT_ROOT /
        "images" /
        split /
        src_img.name
    )

    shutil.copy2(
        src_img,
        dst_img
    )


    label_path = (
        OUTPUT_ROOT /
        "labels" /
        split /
        (
            src_img.stem
            + ".txt"
        )
    )

    with open(
        label_path,
        "w"
    ) as f:

        for bbox in animal_boxes:

            x, y, w, h = bbox

            x_center = (
                x + w / 2
            )

            y_center = (
                y + h / 2
            )

            f.write(
                f"0 "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{w:.6f} "
                f"{h:.6f}\n"
            )

    copied += 1


print(f"Copied: {copied}")
print(f"Missing: {missing}")
print(f"No boxes: {empty_boxes}")