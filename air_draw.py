"""
================================================
PROJECT  : Air Drawing with Hand Tracking
AUTHOR   : Kashish
DATE     : 2026
VERSION  : 1.0

DESCRIPTION:
    A computer vision application that lets users
    draw in the air using hand gestures detected
    through a webcam.

DEPENDENCIES:
    - Python   3.12.10
    - MediaPipe 0.10.21
    - OpenCV    4.10.0.84
    - NumPy     1.26.4

HOW TO RUN:
    python air_draw.py
================================================
"""

import cv2
import mediapipe as mp
import numpy as np

# ══════════════════════════════════════════════════════════
#  SECTION 1: CONFIGURATION
#  All settings in one place — easy to change!
# ══════════════════════════════════════════════════════════
FRAME_W, FRAME_H = 1280, 720   # webcam resolution
PALETTE_H        = 80           # height of color bar at top
BOX_W            = 182          # width of each color box

# Color palette — BGR format (Blue, Green, Red)
# Note: OpenCV uses BGR not RGB!
COLORS = {
    "RED"    : (0,   0,   255),
    "GREEN"  : (0,   255, 0  ),
    "BLUE"   : (255, 0,   0  ),
    "YELLOW" : (0,   255, 255),
    "PURPLE" : (255, 0,   255),
    "CYAN"   : (255, 255, 0  ),
    "WHITE"  : (255, 255, 255),
}
COLOR_LIST  = list(COLORS.values())
COLOR_NAMES = list(COLORS.keys())

# ══════════════════════════════════════════════════════════
#  SECTION 2: MEDIAPIPE SETUP
#
#  MediaPipe Hands detects 21 landmarks on each hand
#  Key landmarks we use:
#
#       8  ← INDEX TIP   (our drawing pen!)
#       6  ← INDEX PIP   (middle joint)
#      12  ← MIDDLE TIP
#      10  ← MIDDLE PIP
#
#  Confidence values (0.0 to 1.0):
#  Higher = more accurate but slower
# ══════════════════════════════════════════════════════════
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,         # False = video mode (faster)
    max_num_hands=1,                  # track only 1 hand
    min_detection_confidence=0.8,     # how sure before detecting
    min_tracking_confidence=0.7       # how sure to keep tracking
)

# ══════════════════════════════════════════════════════════
#  SECTION 3: HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════

def get_finger_tip(hand_landmarks, frame_shape):
    """
    Gets the pixel position of the index finger tip.

    MediaPipe gives coordinates as decimals (0.0 to 1.0)
    We multiply by frame size to get actual pixel position.

    Args:
        hand_landmarks : detected hand landmark object
        frame_shape    : (height, width, channels) of frame

    Returns:
        (x, y) pixel coordinates of index finger tip

    Example:
        landmark.x = 0.5, frame width = 1280
        pixel x    = 0.5 * 1280 = 640 (center of screen)
    """
    h, w, _ = frame_shape
    lm = hand_landmarks.landmark[8]   # 8 = index finger tip
    x  = int(lm.x * w)
    y  = int(lm.y * h)
    return x, y


def fingers_up(hand_landmarks):
    """
    Detects which fingers are currently raised up.

    Logic:
    - For each finger, compare TIP position to PIP position
    - If TIP is ABOVE PIP (smaller y value) → finger is UP
    - Thumb uses x-axis comparison instead of y-axis

    Landmark pairs checked:
        Thumb  : tip=4,  pip=3   (uses x axis)
        Index  : tip=8,  pip=6   (uses y axis)
        Middle : tip=12, pip=10  (uses y axis)
        Ring   : tip=16, pip=14  (uses y axis)
        Pinky  : tip=20, pip=18  (uses y axis)

    Args:
        hand_landmarks : detected hand landmark object

    Returns:
        list of 5 values [thumb, index, middle, ring, pinky]
        1 = finger UP, 0 = finger DOWN

    Example:
        [0, 1, 0, 0, 0] = only index finger up → DRAW mode
        [0, 1, 1, 0, 0] = index + middle up    → ERASE mode
    """
    tips   = [4,  8,  12, 16, 20]
    pip    = [3,  6,  10, 14, 18]
    status = []

    # Thumb — compare x position
    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[pip[0]].x:
        status.append(1)
    else:
        status.append(0)

    # Four fingers — compare y position
    # Remember: y=0 is TOP of screen, so smaller y = higher up
    for i in range(1, 5):
        if hand_landmarks.landmark[tips[i]].y < hand_landmarks.landmark[pip[i]].y:
            status.append(1)
        else:
            status.append(0)

    return status


def draw_palette(frame, active_color, thickness):
    """
    Draws the color selection bar at the top of the frame.

    Creates colored rectangles side by side.
    Highlights the currently selected color with white border.
    Shows brush size and instructions.

    Args:
        frame        : current video frame to draw on
        active_color : currently selected BGR color tuple
        thickness    : current brush thickness in pixels

    Returns:
        frame with palette drawn on it
    """
    for i, (name, color) in enumerate(COLORS.items()):
        x1 = i * BOX_W          # left edge of box
        x2 = x1 + BOX_W         # right edge of box

        # Draw filled color rectangle
        cv2.rectangle(frame, (x1, 0), (x2, PALETTE_H), color, -1)

        # White border around SELECTED color
        if color == active_color:
            cv2.rectangle(frame, (x1, 0), (x2, PALETTE_H),
                         (255, 255, 255), 4)

        # Color name label
        text_col = (0,0,0) if name not in ["BLUE","PURPLE"] else (255,255,255)
        cv2.putText(frame, name, (x1+8, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_col, 2)

    # Brush size indicator (top right)
    cv2.putText(frame, f"Brush: {thickness}px  [+/-]",
                (FRAME_W - 280, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    # Instructions (bottom of frame)
    cv2.putText(frame,
                "1-finger:DRAW  2-finger:ERASE  C:clear  S:save  Q:quit",
                (10, FRAME_H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 2)

    return frame


def check_palette_select(ix, iy):
    """
    Checks if finger is hovering over the color palette.

    Divides top bar into equal boxes.
    Checks which box the finger x position falls into.

    Args:
        ix : finger x pixel position
        iy : finger y pixel position

    Returns:
        BGR color tuple if finger is in palette
        None if finger is not in palette area
    """
    if iy < PALETTE_H:                    # is finger in top bar?
        idx = ix // BOX_W                 # which box?
        if idx < len(COLOR_LIST):
            return COLOR_LIST[idx]
    return None


def merge_canvas(frame, canvas):
    """
    Blends the drawing canvas on top of the live camera frame.

    Process:
    1. Convert canvas to grayscale
    2. Create mask where canvas is BLACK (no drawing)
    3. Apply mask to frame (hide frame where drawing exists)
    4. Add frame + canvas together

    Result: drawing appears ON TOP of camera feed!

    Args:
        frame  : live webcam frame (BGR)
        canvas : drawing layer — black background + colored lines

    Returns:
        combined image with drawing overlaid on camera feed
    """
    gray        = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    bg          = cv2.bitwise_and(frame, frame, mask=inv_mask)
    return cv2.add(bg, canvas)


# ══════════════════════════════════════════════════════════
#  SECTION 4: MAIN APPLICATION
# ══════════════════════════════════════════════════════════
def main():
    """
    Main application loop.

    Flow every frame:
    1. Read frame from webcam
    2. Flip frame (mirror effect)
    3. Detect hand landmarks with MediaPipe
    4. Get finger positions and gesture
    5. Draw/erase on canvas based on gesture
    6. Merge canvas with frame
    7. Draw UI (palette, instructions)
    8. Show final frame
    9. Handle keyboard input
    """

    # ── Webcam Setup ─────────────────────────────────────
    cap = cv2.VideoCapture(0)               # 0 = default webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    # ── Initial State ─────────────────────────────────────
    canvas          = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    prev_x, prev_y  = 0, 0          # previous finger position
    draw_color      = COLOR_LIST[0] # start with RED
    brush_thick     = 8             # default brush size
    eraser_thick    = 50            # eraser size
    mode_text       = "READY"       # current mode display

    print("=" * 50)
    print("  ✋ AIR DRAWING STARTED!")
    print("=" * 50)
    print("  ☝️  Index finger       → Draw")
    print("  ✌️  Index + Middle     → Erase")
    print("  👆  Hover top bar      → Pick color")
    print("  ⌨️  C → clear | S → save | Q → quit")
    print("=" * 50)

    # ── Main Loop ─────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera not found!")
            break

        # Mirror the frame so it feels natural
        # (like looking in a mirror)
        frame  = cv2.flip(frame, 1)

        # Convert to RGB for MediaPipe
        # (OpenCV uses BGR, MediaPipe needs RGB)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # ── Hand Detected ─────────────────────────────────
        if result.multi_hand_landmarks:
            for hand_lm in result.multi_hand_landmarks:

                # Get finger tip pixel position
                ix, iy  = get_finger_tip(hand_lm, frame.shape)

                # Get which fingers are up
                fingers = fingers_up(hand_lm)

                # ── COLOR SELECT: finger in palette bar ───
                palette_hit = check_palette_select(ix, iy)
                if palette_hit and fingers[1] == 1:
                    draw_color     = palette_hit
                    prev_x, prev_y = 0, 0
                    mode_text      = "COLOR SELECTED"

                # ── DRAW MODE: only index finger up ───────
                elif fingers[1] == 1 and fingers[2] == 0:
                    mode_text = "DRAWING"

                    # Show dot at finger tip
                    cv2.circle(frame, (ix, iy),
                               brush_thick, draw_color, -1)

                    # Reset if first point of new stroke
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = ix, iy

                    # Draw line from last position to current
                    # This makes smooth continuous lines!
                    cv2.line(canvas,
                             (prev_x, prev_y),
                             (ix, iy),
                             draw_color,
                             brush_thick)

                    prev_x, prev_y = ix, iy

                # ── ERASE MODE: index + middle up ─────────
                elif fingers[1] == 1 and fingers[2] == 1:
                    mode_text = "ERASING"

                    # Show eraser circle outline on frame
                    cv2.circle(frame, (ix, iy),
                               eraser_thick, (128,128,128), 2)

                    # Erase on canvas by drawing BLACK circle
                    cv2.circle(canvas, (ix, iy),
                               eraser_thick, (0,0,0), -1)

                    prev_x, prev_y = 0, 0

                # ── PEN UP: any other gesture ──────────────
                else:
                    mode_text      = "PEN UP"
                    prev_x, prev_y = 0, 0  # reset so no jump lines

                # Draw hand skeleton on frame
                mp_draw.draw_landmarks(
                    frame, hand_lm,
                    mp_hands.HAND_CONNECTIONS
                )

                # Show current mode text
                cv2.putText(frame, mode_text,
                            (10, FRAME_H - 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, draw_color, 3)

        # ── Merge Drawing + Camera Frame ──────────────────
        final = merge_canvas(frame, canvas)

        # ── Draw UI on top ────────────────────────────────
        final = draw_palette(final, draw_color, brush_thick)

        # ── Show Final Frame ──────────────────────────────
        cv2.imshow("Air Drawing", final)

        # ── Keyboard Controls ─────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("👋 Goodbye!")
            break

        elif key == ord('c'):
            # Clear canvas completely
            canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            print("🗑️  Canvas cleared!")

        elif key in [ord('+'), ord('=')]:
            # Increase brush size (max 50)
            brush_thick = min(brush_thick + 2, 50)
            print(f"📏 Brush size: {brush_thick}")

        elif key == ord('-'):
            # Decrease brush size (min 2)
            brush_thick = max(brush_thick - 2, 2)
            print(f"📏 Brush size: {brush_thick}")

        elif key == ord('s'):
            # Save drawing as PNG
            filename = "drawings/my_drawing.png"
            cv2.imwrite(filename, canvas)
            print(f"💾 Saved: {filename}")

    # ── Cleanup ───────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()


# ── Entry Point ───────────────────────────────────────────
if __name__ == "__main__":
    main()