# Parking Lot YOLO Monitor

A system designed to detect vehicles using a YOLO model and then detecting their position through OpenCV dots drawn on bottom/lower middle part of the vehicles bounding box. 

DISCLAIMER!: The Yolo models used have not been trained in any way and as such are inconsistent (at best), do not expect a 100% success rate, further imporvements will be made, if you need to use the model to detect a specific vehicle/color you can train your own model using custom weights and samples. 

## Features

- **Real-time Vehicle Detection**: Uses YOLOv8 to detect cars, buses, and trucks
- **Parking Space Mapping**: Draw custom parking space polygons on the video 
- **Occupancy Detection**: Automatically detects which parking spaces are occupied
- **Live Statistics**: Displays real-time occupancy metrics
- **Configurable UI**: Toggle detection boxes and vehicle position markers
- **Frame Optimization**: Processes frames at 50% scale for better performance
- **Persistent Storage**: Save and load parking space configurations

## Requirements

- Python 3.8+
- OpenCV (`cv2`)
- NumPy
- YOLOv8 (from `ultralytics`)
- JSON support (standard library)

## Installation

1. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows
   ```

2. Install required packages:
   ```bash
   pip install opencv-python numpy ultralytics
   ```

## Configuration

Edit the CONFIG section in `Yolo_parking.py`:

```python
VIDEO_PATH = "parking_lot.mp4"        # Input video file
JSON_FILE = "parking_spaces.json"     # Parking space definitions file
MODEL_PATH = "yolov8m.pt"             # YOLO model file
CONF_THRESHOLD = 0.25                 # Detection confidence threshold (0-1)
SHOW_BOXES = True                     # Display vehicle bounding boxes
SHOW_DOTS = True                      # Display vehicle detection points
SCALE = 0.50                          # Frame resize scale (50% = Some video frames may be too big when at full scale so resize based on your own needs)
```

## Usage

1. Place your video file in the workspace directory (sample video provided: `parking_lot_2.mp4`)
 IMPORTANT: If you are using a new video make sure to clear the `parking_spaces.json` file so that there is no Polygon overlap from previous runs
2. Run the application:
   ```bash
   python Yolo_parking.py
   ```
3. A window titled "Parking Monitor" will appear

## Keyboard Shortcuts

| Key | Function |
|-----|----------|
| **Left Click** | Add a point to define a parking space polygon |
| **K** | Finish the current polygon (must have at least 3 points) |
| **S** | Save all parking spaces to `parking_spaces.json` |
| **C** | Clear the current polygon being drawn |
| **U** | Undo the last saved parking space |
| **B** | Toggle vehicle bounding boxes ON/OFF |   - Even if turned off, YOLO will keep on detecting correctly
| **D** | Toggle vehicle detection points ON/OFF | - Even if turned off, YOLO will keep on detecting correctly
| **ESC** | Save and exit the application |

## Workflow

### Setting Up Parking Spaces

1. Run the application
2. **Left-click** on the video to define parking space boundaries
3. Click at least 3 points to form a polygon around each space
4. Press **K** to finalize the parking space
5. Repeat for all spaces
6. Press **S** to save all spaces to `parking_spaces.json`

### Monitoring Occupancy

- **Green polygons**: Empty parking spaces
- **Red polygons**: Occupied parking spaces
- **Cyan boxes**: Detected vehicles with confidence scores
- **Magenta dots**: Vehicle detection points (bottom-center of vehicles)
- **Statistics panel**: Shows occupied, free, total spaces, and occupancy percentage

## File Structure

```
parking_yolo/
├── Yolo_parking.py           # Main application script
├── parking_spaces.json       # Saved parking space definitions
├── yolov8m.pt                # YOLOv8 Medium model
├── yolov8n.pt                # YOLOv8 Nano model (alternative) - not recommended (kinda dumb/slow, but can be used if the system can't handle larger ones)
├── parking_lot_2.mp4         # Input video file
└── README.md                 # This file
```

## Detection Classes

The system detects the following vehicle types (COCO classes):
- **2**: Car
- **5**: Bus
- **7**: Truck

## Performance Tips

- **Frame Scaling**: The default 0.50 scale reduces frame size by 50%, improving performance
- **Confidence Threshold**: Increase `CONF_THRESHOLD` to reduce false positives
- **Model Selection**: Use `yolov8n.pt` (Nano) for faster inference on slower hardware
- **Polygon Simplicity**: Use simpler polygons (fewer points - 4 is the golden ration) for better detection accuracy

## Output

### Console Output
- Model loading information
- Point additions during polygon creation
- Parking space save confirmations
- UI toggle state changes

### Visual Output
- Real-time video with overlays
- Parking space occupancy visualization
- Vehicle detection with confidence scores
- Live statistics panel

## Troubleshooting

### No detections appearing
- Check video file path and format
- Verify model file exists and is not corrupted
- Lower `CONF_THRESHOLD` value
- Try `yolov8n.pt` model

### Inaccurate occupancy detection
- Ensure parking space polygons properly cover the spaces
- Adjust `CONF_THRESHOLD` for better vehicle detection
- Verify video quality and lighting

### Performance issues
- Reduce `SCALE` value further (below 0.50)
- Use YOLOv8 Nano model instead of Medium
- Increase `CONF_THRESHOLD` to skip false positives

## Notes

- Video will loop automatically when it reaches the end
- All changes to parking spaces are only saved when you press **S** or **ESC** - Haven't yet added a "Quit system that saves nothing"
- The system uses point-in-polygon detection for occupancy determination
- Frame resizing maintains aspect ratio and is applied consistently to preserve polygon coordinates

## License

This project uses YOLOv8 from Ultralytics. Please refer to the Ultralytics documentation for licensing information.
