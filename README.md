# dark-synaptic-vesicle-segmentation

Python programs for automating the segmentation of darker-colored synaptic vesicles in motor neuron TEM images.

---

## Installation

1. Clone this repository:

    ```bash
    git clone https://github.com/KK201431873/dark-synaptic-vesicle-segmentation.git
    cd dark-synaptic-vesicle-segmentation
    ```

2. Install Python 3 if not already installed.

3. Install dependencies:

    ```bash
    pip install -r requirements.txt
    ```

   If on newer versions, use:
    ```bash
    py -m pip install -r requirements.txt
    ```

---

## How to Use

There are two main Python files:

- `vesicles_tuner.py`: allows the user to tune the segmentation algorithm to an MRC file and download those settings.
- `vesicles_zstack_processor.py`: applies those settings to an MRC file and downloads the result to a TIF file, which can be loaded into Dragonfly for manual correction and further analysis.

### Using `vesicles_tuner.py`

1. Open a terminal in the project directory and run:

    ```bash
    python vesicles_tuner.py
    ```

   If on newer versions, use:
    ```bash
    py vesicles_tuner.py
    ```

2. Select the MRC file you want to tune the algorithm to.

3. A window with two images and sliders will appear.
   - Your original image (left) vs. the processed image (right)
   - You can scroll through the z-stack (hold SHIFT to scroll 10x speed).
   - Adjust the sliders to accurately extract dark vesicles from the image.

#### Adjusting the Sliders

- **Threshold**: Controls brightness threshold for identifying dark synaptic vesicles.  
  _Higher = stricter, lower = more inclusive._

- **Radius**: Smooths edges and reduces noise.  
  _Higher = less detail._

- **Circularity Threshold**: Filters out contours (connected groups of white pixels) with low circularity.  
  _Circularity = 4π × Area / (Perimeter²)._

- **Plane**: Determines which plane you are viewing the image from.  
  _0: XY plane_  
  _1: XZ plane_  
  _2: YZ plane_  

#### Tuning Tips

- Start with all sliders at 0 except threshold. Tune threshold until the dark vesicle interiors appear clearly but are mostly disconnected from each other.
- It's better to have more false positives than false negatives. Therefore, it may be ideal to keep set a low circularity threshold.

#### Save Your Settings

- Press **CTRL+S** to save current settings to a JSON file.
- Settings auto-save if the program is closed accidentally.

---

### Using `vesicles_zstack_processor.py`

1. Run:

    ```bash
    python vesicles_zstack_processor.py
    ```

   If on newer versions, use:
    ```bash
    py vesicles_zstack_processor.py
    ```

2. A GUI will appear with four buttons and a logs textbox.

#### Buttons Instructions

Click these buttons in order—

- **Select Vesicles Settings**: Choose the JSON settings file you saved.
- **Select MRC File**: Select the MRC file you want to process using these settings.
- **Process Images**: Starts processing. A "STOP" button will appear to the right if you need to cancel the operation. When the progress reaches 100%, you will be prompted to choose a location to save the output file.
  - This generates a binary (black and white) `.tif` z-stack.
- **Review Output**: Select the `.tif` file you generated and a viewing window will appear. You can scroll through the z-stack (hold SHIFT to scroll 10x faster).

---

## Modifying the Algorithm

The segmentation algorithm is in the `process_image(...)` functions in both Python files. Feel free to edit the code in `vesicles_tuner.py`, but make sure to copy your changes to `vesicles_zstack_processor.py` to maintain consistency.

---
