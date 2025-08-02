from ultralytics import YOLO

def main():
    # Path to your dataset's YAML configuration file
    data_yaml = 'Clash-Royale-Dataset/data.yaml'

    # Load a base model (you can try yolov8n.pt, yolov8s.pt, etc.)
    model = YOLO('yolov8n.pt')

    # Train the model on your custom Clash Royale dataset
    model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        name='cr_yolov8',
        project='runs/detect'
    )

if __name__ == '__main__':
    main()