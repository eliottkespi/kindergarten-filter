# Kindergarten AI Filter 🤖👶

A privacy-focused automation tool that filters WhatsApp group media locally. It scans incoming photos/videos from a source group (e.g., Kindergarten), detects a specific face (your child), and forwards matches to a private family group.

## Features
- **Dual AI Engines:** Choose between **KNN** (High Accuracy for group photos) or **Threshold** (Simple matching).
- **Privacy First:** All data stays on your laptop.
- **Video Support:** Filters both images and video clips.
- **Safe Mode:** Mimics human behavior to protect your WhatsApp number.
- **Debug Tools:** Built-in tools to visualize how the AI sees faces and tunes accuracy.

## Prerequisites
1. **Node.js** (v18+)
2. **Python** (v3.8+)
3. **Libraries:**
   - CMake (Required for `face_recognition`)
   - Visual Studio Build Tools (Windows only) or `build-essential` (Linux)

## Installation

1. **Clone & Install Node dependencies**
   ```bash
   npm install
   ```

2. **Install Python dependencies**
   ```bash
   pip install face_recognition opencv-python scikit-learn
   ```

3. **Setup Training Data (Crucial)**
   Create a directory: `assets/son/` (or your preferred name).
   Add 3-10 photos of your child inside.
   See the "How to Train" section below for best results.

4. **Configuration**
   Edit `config/default.js` or create a `.env` file.

   Run the helper script to find your Family Group ID:
   ```bash
   node scripts/getGroupIds.js "Group Name"
   ```

   Update `TARGET_GROUP_ID` in `config/default.js`.

5. **Usage**
   Start the bot:
   ```bash
   node src/bot.js
   ```
   Scan the QR code with your phone (Settings -> Linked Devices -> Link a Device).
   The bot will save the session locally. You won't need to scan again unless you log out.
   Keep the terminal running (or use pm2 to keep it alive in the background).

## Debugging & Tuning 🛠️

If the bot is missing faces or flagging the wrong kids, use the `debug_faces.py` script to see exactly what the AI sees.

### Usage
```bash
python3 scripts/debug_faces.py knn --target-file ./path/to/test_image.jpg --target-assets-path ./assets/son/ --other-assets-path ./assets/other/
```

### Understanding the Output
The debugger runs in **3 Phases**, starting fast and getting more detailed if needed.

```text
--- PHASE 1: HOG (upsample=1) ---
Found 2 faces.

Face 1 (saved to /tmp/debug_face_p1_hog_1_134319.jpg)
  Neighbors (top 3):
    - ./assets/other/18.jpg (other): distance 0.0259  KEPT
    - ./assets/other/4.jpg (other): distance 0.4289  KEPT
  Decision: other
```

- **Phases:**
  1. **HOG (upsample=1):** Fast, finds standard faces.
  2. **HOG (upsample=2):** Slower, finds smaller/distant faces.
  3. **CNN:** Slowest but most accurate (GPU recommended but works on CPU).
- **Neighbors:** The AI compares the found face to your training data.
  - **Distance:** How similar the face is (0.0 is identical, >0.6 is usually a different person).
  - **KEPT/DROPPED:** If the distance is too high (above `KNN_TOLERANCE`), the neighbor is ignored.
- **Voting:** The AI tallies the "KEPT" neighbors to decide if it's your child ("target") or someone else ("other").

## Troubleshooting
- **"No module named face_recognition":** Make sure you installed the python requirements and have CMake installed on your OS.
- **Bot doesn't detect son in videos:** Video processing takes longer (5-15 seconds). Wait a bit. If still failing, check if your "Distance" reference photo is good.
- **Too many false positives (other kids):** Open `config/default.js` and lower the `AI_TOLERANCE` (or `KNN_TOLERANCE`) from 0.55 to 0.45.

## Disclaimer
This tool uses an unofficial WhatsApp library. Use at your own risk. Do not use your primary personal number if you cannot afford a temporary ban (though "Safe Mode" mitigates this risk significantly).

## How to Train the Model 🧠
You can choose between two methods in `config/default.js`.

### Option A: KNN (Recommended for Accuracy)
This method uses a classifier to understand the difference between your son and his classmates. It creates a specific decision boundary.

**Setup:**
- Set `AI_METHOD: 'knn'` in `config/default.js`.
- **Positive Data:** Put 5-10 varied photos of your son in `assets/son/`.
- **Negative Data:** Put 10-20 photos of other children in `assets/other/`.
- **Crucial:** Pick random photos from the group chat. Include kids who have similar hair color or age. The more "distractors" you add, the smarter the AI gets at rejecting them.

### Option B: Threshold (Simpler)
This method simply calculates the mathematical distance between faces. Good if you don't have photos of other children.

**Setup:**
- Set `AI_METHOD: 'threshold'` in `config/default.js`.
- Put photos of your son in `assets/son/`.
- The `assets/other/` folder is ignored.
- If you get too many false positives, lower `THRESHOLD_TOLERANCE` in config (e.g., from 0.55 to 0.45).
