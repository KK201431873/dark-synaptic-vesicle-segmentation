import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import gaussian_filter
import mrcfile
import os
import json
from pathlib import Path
import math
import tkinter as tk
from tkinter import filedialog, Tk
import matplotlib as mpl
mpl.rcParams['keymap.save'] = []   # remove 's' binding

CONFIG_DIR = "__program_config__"
LAST_SLICE_FILE = f"{CONFIG_DIR}/last_slice_tuner.txt"
CONFIG_FILE = f"{CONFIG_DIR}/config_vesicles_tuner.json"

def init_default_settings():
    global THRESHOLD, RADIUS, CIRC_THRESH
    THRESHOLD = 138
    RADIUS = 15
    CIRC_THRESH = 0.33

root_dir = Path(__file__).parent
config_abs_path = os.path.join(root_dir, CONFIG_FILE.replace("/","\\"))
if os.path.exists(config_abs_path):
    with open(CONFIG_FILE, "r") as f:
        try:
            config = json.load(f)
            THRESHOLD = config["THRESHOLD"]
            RADIUS = config["RADIUS"]
            CIRC_THRESH = config["CIRC_THRESH"]
        except Exception as e:
            init_default_settings()
else:
    init_default_settings()


def sign(x):
    return 1 if x > 0 else -1 if x < 0 else 0

class ZStackViewer:
    def __init__(self, mrc_path):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        self.mrc_path = mrc_path
        self.load_data()
        self.current_slice = self.load_last_slice()
        self.threshold = THRESHOLD
        self.radius = RADIUS
        self.circ_thresh = CIRC_THRESH

        # Create figure and main axes
        self.fig, self.axes = plt.subplots(1, 2, figsize=(10, 5))
        self.ax_main, self.ax_avg = self.axes

        # Add sliders BEFORE adjusting layout!
        self.ax_threshold = self.fig.add_axes([0.25, 0.3, 0.5, 0.03])
        self.slider_threshold = Slider(self.ax_threshold, 'Threshold', 0, 255, valinit=self.threshold, valstep=1)
        self.slider_threshold.on_changed(self.update)

        self.ax_radius = self.fig.add_axes([0.25, 0.27, 0.5, 0.03])
        self.slider_radius = Slider(self.ax_radius, 'Radius', 1, 20, valinit=self.radius, valstep=1)
        self.slider_radius.on_changed(self.update)

        self.ax_circ_thresh = self.fig.add_axes([0.25, 0.24, 0.5, 0.03])
        self.slider_circ_thresh = Slider(self.ax_circ_thresh, 'Circ Thresh', 0, 1, valinit=self.circ_thresh, valstep=0.01)
        self.slider_circ_thresh.on_changed(self.update)

        self.planes = ['XY', 'XZ', 'YZ']
        self.current_plane = 'XY'

        # Plane slider (or dropdown alternative)
        self.ax_plane = self.fig.add_axes([0.25, 0.21, 0.5, 0.03])
        self.slider_plane = Slider(self.ax_plane, 'Plane', 0, 2, valinit=0, valstep=1)
        self.slider_plane.on_changed(self.change_plane)

        # Now adjust the layout
        plt.subplots_adjust(top=0.95, bottom=0.4, left=0.05, right=0.95, wspace=0.3)

        # Initialize images
        self.img_main = self.ax_main.imshow(self.data[self.current_slice], cmap='gray')
        self.ax_main.set_title(f"Slice {self.current_slice}")

        img_processed = self.process_image()
        img_processed[0, 0] = 255
        self.img_proc = self.ax_avg.imshow(img_processed, cmap='gray')
        self.ax_avg.set_title("Processed")

        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.fig.canvas.mpl_connect('close_event', self.on_close)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)

        plt.show()
        
    def change_plane(self, val):
        self.current_plane = self.planes[int(val)]
        self.current_slice = 0  # reset to start of new axis
        self.update_display()

    def get_current_slice_data(self):
        if self.current_plane == 'XY':
            return self.data[self.current_slice, :, :]
        elif self.current_plane == 'XZ':
            return self.data[:, self.current_slice, :]
        elif self.current_plane == 'YZ':
            return self.data[:, :, self.current_slice]

    def create_circular_kernel(self, radius):
        """Create a circular kernel mask"""
        y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
        mask = x*x + y*y <= radius*radius
        kernel = mask.astype(np.float32)
        kernel /= np.sum(kernel.astype(np.uint8))
        return kernel

    def remove_thin_features_lite(self, peanuts_map, binary_map):
        # Diameter of kernel and white lines. Must be odd
        kernel_diameter = 20
        degree_interval = 45

        filtered_map = binary_map.copy()
        h, w = peanuts_map.shape
        half_kernel = kernel_diameter //2

        # Find white pixels
        white_pixels = np.where(peanuts_map == 255)

        # Create template ring within kernel diameter    
        prep = [(half_kernel*math.cos(math.radians(t)), half_kernel*math.sin(math.radians(t))) for t in range(0, 180, degree_interval)]
        prep2 = [(int(sign(x)*0.5+x), int(sign(y)*0.5+y)) for x, y in prep]
        pairs = [(x, y, -x, -y) for x, y in prep2]

        for y, x in zip(white_pixels[0], white_pixels[1]):
            for px1, py1, px2, py2 in pairs:
                x1, y1, x2, y2 = px1+x, py1+y, px2+x, py2+y
                
                # check bounds
                if (0 > x1 or w <= x1) or (0 > y1 or h <= y1) or (0 > x2 or w <= x2) or (0 > y2 or h <= y2):
                    continue

                # check if both ends are black            
                if peanuts_map[y1, x1] == 0 and peanuts_map[y2, x2] == 0:
                    cv2.line(filtered_map, (x1, y1), (x2, y2), 0, 1) # black line, 1 px
        return filtered_map
    
    def process_image(self):
        global THRESHOLD, RADIUS, CIRC_THRESH
        img_gray = self.get_current_slice_data().astype(np.uint8)
        threshold_val = self.slider_threshold.val
        radius_val = self.slider_radius.val
        circ_thresh_val = self.slider_circ_thresh.val

        THRESHOLD = threshold_val
        RADIUS = radius_val
        CIRC_THRESH = circ_thresh_val

        kernel = self.create_circular_kernel(radius_val)
        img = cv2.filter2D(src=img_gray, ddepth=-1, kernel=kernel)
        _, thresh = cv2.threshold(img, threshold_val, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circularities = [4 * math.pi * cv2.contourArea(c) / (cv2.arcLength(c, True) ** 2)
                        if cv2.arcLength(c, True) != 0 else 0 for c in contours]
        circular = []
        peanut = []
        for c, circ in zip(contours, circularities):
            if circ >= circ_thresh_val:
                circular.append(c)
            else: 
                peanut.append(c)
        filtered = [c for c, circ in zip(contours, circularities) if circ >= circ_thresh_val]

        # peanut_binary = np.zeros_like(thresh)
        # cv2.drawContours(peanut_binary, peanut, -1, color=255, thickness=-1)

        # output_binary = self.remove_thin_features_lite(peanut_binary, thresh)
        
        output_binary = np.zeros_like(thresh)
        cv2.drawContours(output_binary, filtered, -1, color=255, thickness=-1)

        return output_binary

    def update(self, _):
        slice_data = self.get_current_slice_data()
        self.img_main.set_data(slice_data)
        self.ax_main.set_title(f"Slice {self.current_slice} - {self.current_plane}")

        img_processed = self.process_image()
        self.img_proc.set_data(img_processed)
        self.ax_avg.set_title("Processed")

        self.fig.canvas.draw_idle()

    def load_data(self):
        with mrcfile.open(self.mrc_path, permissive=True) as mrc:
            self.data = mrc.data
        if self.data.ndim != 3:
            raise ValueError("Expected a 3D volume in the MRC file.")
        self.z, self.y, self.x = self.data.shape
        
    def load_last_slice(self):
        try:
            with open(LAST_SLICE_FILE, 'r') as f:
                index = int(f.read())
                if 0 <= index < self.data.shape[0]:
                    return index
        except Exception:
            pass
        return 0
    
    def save_last_slice(self):
        with open(LAST_SLICE_FILE, 'w') as f:
            f.write(str(self.current_slice))
            
    def on_close(self, event):
        self.save_last_slice()
        print(f"Last slice index {self.current_slice} saved to {LAST_SLICE_FILE}.")

    def on_scroll(self, event):
        step = 10 if event.key == 'shift' else 1

        if self.current_plane == 'XY':
            max_idx = self.z - 1
        elif self.current_plane == 'XZ':
            max_idx = self.y - 1
        elif self.current_plane == 'YZ':
            max_idx = self.x - 1

        if event.button == 'up':
            self.current_slice = min(max_idx, self.current_slice + step)
        elif event.button == 'down':
            self.current_slice = max(0, self.current_slice - step)

        self.update_display()

    def update_display(self):
        slice_data = self.get_current_slice_data()
        self.img_main.set_data(slice_data)
        self.ax_main.set_title(f"Slice {self.current_slice} - {self.current_plane}")

        img_processed = self.process_image()
        self.img_proc.set_data(img_processed)
        self.ax_avg.set_title("Processed")

        self.fig.canvas.draw_idle()

    def on_key_press(self, event):
        if event.key == "ctrl+s":
            self.save_settings_dialog()

    def save_settings_dialog(self):
        """Prompt user for save path and save the current filter settings as JSON."""
        # Create a hidden root window for Tkinter dialogs
        root = tk.Tk()
        root.withdraw()

        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            initialfile="vesicles_settings.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        root.destroy()

        if file_path:  # if user didn't cancel
            settings = {
                "THRESHOLD": self.slider_threshold.val,
                "RADIUS": self.slider_radius.val,
                "CIRC_THRESH": self.slider_circ_thresh.val
            }
            try:
                with open(file_path, "w") as f:
                    json.dump(settings, f, indent=4)
                print(f"Settings saved to {file_path}")
            except Exception as e:
                print(f"Failed to save settings: {e}")
                
# Open file dialog
def select_image_file():
    global root
    root.withdraw()
    file_path = filedialog.askopenfilename(
        filetypes=[("MRC files", "*.mrc"), ("All files", "*.*")]
    )
    return file_path

if __name__ == "__main__":
    root = Tk()
    file_path = select_image_file()
    if not file_path:
        print("No file selected.")
        exit()
    root.after(0, root.destroy)
    print("Scroll to change slice")
    print("SHIFT+Scroll to quickly change slice")
    print("CTRL+S to save current settings")
    ZStackViewer(file_path)
    # ZStackViewer("Mut2_E9_Join_Crop1.mrc")
    # ZStackViewer("WT_Black_L1_Join_Crop1.mrc")
    try:
        with open(CONFIG_FILE, "w") as f:
            settings = {
                "THRESHOLD" : THRESHOLD,
                "RADIUS" : RADIUS,
                "CIRC_THRESH" : CIRC_THRESH
            }
            json.dump(settings, f, indent=4)
    except Exception as e:
        print(f"Failed to save config file: {e}")

