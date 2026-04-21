# Air_scribbling
# ✋ Air Drawing with Hand Tracking
> Draw in the air using just your finger and a webcam!

## 🛠️ Tech Stack
| Tool        | Version    | Purpose                    |
|-------------|------------|----------------------------|
| Python      | 3.12.10    | Programming Language        |
| MediaPipe   | 0.10.21    | Hand landmark detection     |
| OpenCV      | 4.10.0.84  | Camera + drawing on frame   |
| NumPy       | 1.26.4     | Canvas/image manipulation   |

## 💡 How It Works
1. Webcam captures live video
2. MediaPipe detects 21 hand landmarks
3. Index finger tip (landmark 8) tracked as pen
4. Lines drawn between consecutive positions
5. Canvas merged on top of live video

## 🖐️ Gestures
| Gesture              | Action        |
|----------------------|---------------|
| ☝️ Index finger only  | Draw          |
| ✌️ Index + Middle     | Erase         |
| 🖐️ Any other gesture  | Pen lifted    |
| 👆 Hover top bar      | Pick color    |

## 🎮 Keyboard Controls
| Key | Action           |
|-----|------------------|
| C   | Clear canvas     |
| S   | Save drawing     |
| +   | Bigger brush     |
| -   | Smaller brush    |
| Q   | Quit             |

## ⚙️ Installation
    # Must use Python 3.12.10
    C:\Users\kapil\AppData\Local\Programs\Python\Python312\python.exe -m pip install mediapipe==0.10.21
    C:\Users\kapil\AppData\Local\Programs\Python\Python312\python.exe -m pip install opencv-python==4.10.0.84
    C:\Users\kapil\AppData\Local\Programs\Python\Python312\python.exe -m pip install numpy==1.26.4

## ▶️ Run
    C:\Users\kapil\AppData\Local\Programs\Python\Python312\python.exe air_draw.py
    # OR just double click run.bat
