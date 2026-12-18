import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection


processor = AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
model = AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")
model.eval()


def detect_and_draw(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb_frame, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_object_detection(
        outputs,
        threshold=0.7,
        target_sizes=[(frame.shape[0], frame.shape[1])],
    )[0]

    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        box = box.detach().cpu().numpy().astype(int)
        label_name = model.config.id2label[label.item()]
        score_text = f"{label_name}: {score.item():.2f}"

        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(
            frame,
            score_text,
            (box[0], max(0, box[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    return frame


def test_image(image_path, output_path=None):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    frame = detect_and_draw(frame)

    if output_path:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        destination = output_path / f"{image_path.stem}_result{image_path.suffix}"
        if not cv2.imwrite(str(destination), frame):
            raise IOError(f"Could not save result image: {destination}")
        print(f"Saved result to {destination}")

    cv2.imshow("YOLOS Object Detection", frame)
    print("Press any key to close the image window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def test_folder(folder_path, output_folder=None):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {folder}")

    for image_path in images:
        print(f"Testing {image_path}")
        test_image(image_path, output_folder)


def open_camera():
    for backend_name, backend in (
        ("DirectShow", cv2.CAP_DSHOW),
        ("Media Foundation", cv2.CAP_MSMF),
        ("default", cv2.CAP_ANY),
    ):
        for index in range(5):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                print(f"Opened camera index {index} using {backend_name}")
                return cap
            cap.release()
    return None


def run_camera():
    cap = open_camera()
    if cap is None:
        raise RuntimeError("No accessible camera was found.")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow("YOLOS Object Detection", detect_and_draw(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Path to an image")
    parser.add_argument("--folder", help="Path to a folder of images")
    parser.add_argument("--output", help="Folder for annotated result images")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    test_folder_path = base_dir / "test"

    if args.folder:
        test_folder(args.folder, args.output)
    elif args.image:
        test_image(args.image, args.output)
    elif test_folder_path.is_dir():
        test_folder(test_folder_path, args.output)
    elif (base_dir / "test.jpg").is_file():
        test_image(base_dir / "test.jpg", args.output)
    else:
        print("No test folder or test.jpg found; trying camera mode.")
        run_camera()
