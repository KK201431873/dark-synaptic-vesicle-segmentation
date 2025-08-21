import tkinter as tk
import mrcfile
from tkinter import filedialog, messagebox
import json
import os
from pathlib import Path
import cv2
import numpy as np
import math
import threading
import time
from scipy.ndimage import label, find_objects
from PIL import Image, ImageTk
import tifffile

CONFIG_DIR = "__program_config__"
root_dir = Path(__file__).parent
CONFIG_FILE = os.path.join(root_dir, CONFIG_DIR, "config_vesicles_imgproc.json")
os.makedirs(CONFIG_DIR, exist_ok=True)

class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vesicles Image Processor")
        self.root.geometry("960x600")
        self.root.protocol("WM_DELETE_WINDOW", self.on_exit)

        # Settings
        self.settings_frame = tk.Frame(root)
        self.settings_frame.pack(pady=5, fill="x", padx=10)
        tk.Button(self.settings_frame, text="Select Vesicles Settings", command=self.select_settings).pack(side="left")
        self.settings_label = tk.Label(self.settings_frame, text="No file selected", anchor="w")
        self.settings_label.pack(side="left", padx=10, fill="x", expand=True)

        # Images
        self.images_frame = tk.Frame(root)
        self.images_frame.pack(pady=5, fill="x", padx=10)
        tk.Button(self.images_frame, text="Select MRC File", command=self.select_mrc).pack(side="left")
        self.mrc_label = tk.Label(self.images_frame, text="No MRC file selected", anchor="w")
        self.mrc_label.pack(side="left", padx=10, fill="x", expand=True)

        # Process images
        self.imgproc_frame = tk.Frame(root)
        self.imgproc_frame.pack(pady=5, fill="x", padx=10)
        tk.Button(self.imgproc_frame, text="Process Images", command=self.process_images).pack(side="left")
        self.imgproc_label = tk.Label(self.imgproc_frame, text="Inactive", anchor="w")
        self.imgproc_label.pack(side="left", padx=10, fill="x", expand=True)

        # STOP button (initially hidden)
        self.stop_button = tk.Button(self.imgproc_frame, text="STOP", fg="white", bg="red", command=self.stop_processing)
        self.stop_button.pack(side="left", padx=10)
        self.stop_button.pack_forget()  # Hide by default

        # Review output
        self.review_frame = tk.Frame(root)
        self.review_frame.pack(pady=5, fill="x", padx=10)
        tk.Button(self.review_frame, text="Review Output", command=self.review_output).pack(side="left")

        # Settings list display
        self.output_frame = tk.Frame(root)
        self.output_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.output_text = tk.Text(self.output_frame, height=10, state="disabled", wrap="word")
        self.output_text.pack(side="left", fill="both", expand=True)

        scrollbar = tk.Scrollbar(self.output_frame, command=self.output_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.output_text.configure(yscrollcommand=scrollbar.set)
        self.read_settings({})

        self.settings = None
        self.settings_path = None
        self.mrc_path = None
        self.save_directory = None
        self.temp_var = 0
        self.load_config()

    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r") as f:
                try:
                    config = json.load(f)
                    if "settings_path" in config.keys() and config["settings_path"] and os.path.exists(config["settings_path"]):
                        self.settings_path = config["settings_path"]
                        self.load_settings(self.settings_path)
                        self.read_settings(self.settings)
                    else:
                        self.settings = None
                        self.settings_path = None
                    if "mrc_path" in config.keys() and config["mrc_path"]:
                        self.mrc_path = config["mrc_path"]
                        self.load_mrc()
                    return
                except Exception as e:
                    print(e)
                    pass
        
        self.settings = None
        self.settings_path = None
        self.mrc_path = None

    def select_settings(self):
        path = filedialog.askopenfilename(
            title="Select Vesicles Settings JSON",
            filetypes=[("JSON Files", "*.json")]
        )
        if path:
            self.load_settings(path)
        if self.settings:
            self.read_settings(self.settings)
    
    def load_settings(self, path):
        try:
            with open(path, 'r') as f:
                self.settings = json.load(f)
                self.settings_path = path
            filename = os.path.basename(path)
            self.settings_label.config(text=filename)
        except Exception as e:
            self.settings = None
            self.settings_label.config(text="No file selected")
            messagebox.showerror("Error", f"Failed to load settings:\n{e}")

    def read_settings(self, settings):
        keys = ["THRESHOLD","RADIUS","CIRC_THRESH"]
        if all(key in settings for key in keys):
            self.init_threshold = settings["THRESHOLD"]
            self.init_radius = settings["RADIUS"]
            self.init_circ_thresh = settings["CIRC_THRESH"]

        res_text = "Settings:"
        for key in keys:
            res_text += f"\n|   {key}: {settings[key] if key in settings else '-'}"
        self.output_text.config(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("end", res_text)
        self.output_text.config(state="disabled")

    def select_mrc(self):
        file = filedialog.askopenfilename(
            title="Select MRC File",
            filetypes=[("MRC Files", "*.mrc")]
        )
        if file:
            self.mrc_path = file
        if self.mrc_path:
            self.load_mrc()

    def load_mrc(self):
        self.mrc_label.config(text=os.path.basename(self.mrc_path))

    def process_images(self):
        if not self.settings:
            messagebox.showwarning("Missing Settings", "Please select a settings JSON file first.")
            return
        if not self.mrc_path:
            messagebox.showwarning("No MRC file", "Please select a MRC file.")
            return
        
        self.stop_requested = False
        self.root.after(0, self.stop_button.pack)
        threading.Thread(target=self._process_images_thread, daemon=True).start()

    def _process_images_thread(self):
        process_images_text = "Processing Steps (Automated):\n"
        process_images_text += "|   (1) Process the zstack from all 3 axes\n"
        process_images_text += "|   (2) Take the intersection of the three output stacks\n"
        process_images_text += "|   (3) Filter out invalid vesicles\n"
        self.root.after(0, self.output_text.config, {"state":"normal"})
        self.root.after(0, lambda: self.output_text.delete("1.0", "end"))
        self.root.after(0, lambda: self.output_text.insert("end", process_images_text))
        self.root.after(0, self.output_text.config, {"state":"disabled"})
        
        self.root.after(0, self.imgproc_label.config, {"text":"0.0%"})
        start_time = time.time()

        if not self.stop_requested:
            # process stacks from each axis
            with mrcfile.open(self.mrc_path, permissive=True) as mrc:
                zstack = mrc.data  # shape: (Z, Y, X)

            stacks = []
            self.temp_var = 0
            for axis, name in zip([0, 1, 2], ['xy', 'xz', 'yz']):
                print(f"Processing {name.upper()} plane...")
                processed_stack = self.process_stack_along_axis(zstack, axis)
                binary_stack = (processed_stack > 0)
                stacks.append(binary_stack)

        if not self.stop_requested:
            self.root.after(0, self.imgproc_label.config, {"text":f"50.0%"})
            # combine zstacks
            summed = stacks[0].astype(np.uint8) + stacks[1].astype(np.uint8) + stacks[2].astype(np.uint8)
            thresholded = (summed >= 3).astype(np.uint8)

        if not self.stop_requested:
            self.root.after(0, self.imgproc_label.config, {"text":f"66.7%"})
            # filter out non vesicles
            vesicle_regions, labeled_volume = self.detect_vesicles(thresholded)
            vesicle_mask = self.reconstruct_mask_from_labels(labeled_volume, vesicle_regions)
        
        if not self.stop_requested:
            self.root.after(0, self.imgproc_label.config, {"text":f"99% Downloading"})
        
            elapsed_time = self.format_remaining_time(time.time() - start_time)
            self.save_vesicle_mask(vesicle_mask)
            
            self.root.after(0, self.imgproc_label.config, {"text":f"100% Completed in {elapsed_time}."})

        self.root.after(0, self.stop_button.pack_forget)

        if self.stop_requested:
            self.root.after(0, lambda: messagebox.showerror("Processing Stopped", "Image processing was stopped."))
        else:
            self.root.after(0, lambda: messagebox.showinfo("Processing Complete", "Finished processing images."))

    def save_vesicle_mask(self, vesicle_mask):
        file_path = filedialog.asksaveasfilename(
            title="Save output TIF stack to...",
            defaultextension=".tif",
            initialfile="vesicle_mask.tif",
            filetypes=[("TIF files", "*.tif"), ("All files", "*.*")]
        )
        if not file_path:
            return

        # Save as a 3D TIFF stack
        tifffile.imwrite(file_path, vesicle_mask.astype(np.uint8))
    
    def stop_processing(self):
        self.stop_requested = True

    def review_output(self):
        process_images_text = "Review Output:\n"
        process_images_text += "|   Scroll to change the current slice\n"
        process_images_text += "|   Hold SHIFT to scroll 10x faster"
        self.root.after(0, self.output_text.config, {"state":"normal"})
        self.root.after(0, lambda: self.output_text.delete("1.0", "end"))
        self.root.after(0, lambda: self.output_text.insert("end", process_images_text))
        self.root.after(0, self.output_text.config, {"state":"disabled"})

        # --- Step 1: File dialog ---
        file_path = filedialog.askopenfilename(
            filetypes=[("TIFF files", "*.tif *.tiff")]
        )
        if not file_path:
            return  # User cancelled

        # --- Step 2: Load zstack ---
        zstack = tifffile.imread(file_path)  # shape = (Z, Y, X)
        num_slices = zstack.shape[0]

        # --- Step 3: Setup viewer window ---
        viewer = tk.Toplevel()
        viewer.title("Z-Stack Viewer")

        canvas = tk.Canvas(viewer)
        canvas.pack(fill="both", expand=True)

        # Keep track of current slice
        state = {"slice": 0, "photo": None}

        def show_slice(index):
            """Render slice to canvas"""
            index = max(0, min(num_slices - 1, index))  # clamp
            state["slice"] = index
            img = Image.fromarray(zstack[index])

            # --- Resize to half ---
            w, h = img.size
            divisor = 1.3
            img = img.resize((int(w // divisor), int(h // divisor)), Image.LANCZOS)

            # Convert to PhotoImage
            state["photo"] = ImageTk.PhotoImage(img)
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=state["photo"])

            # Resize window to match new image size
            viewer.geometry(f"{img.size[0]}x{img.size[1]}")

            viewer.title(f"Z-Stack Viewer - Slice {index+1}/{num_slices}")

        def scroll(event):
            """Scroll handler: wheel or shift+wheel"""
            step = 10 if (event.state & 0x0001) else 1  # Shift pressed?
            delta = 1 if event.delta > 0 else -1        # Wheel direction
            new_index = state["slice"] + delta * step
            show_slice(new_index)

        # --- Step 4: Bind scroll ---
        viewer.bind("<MouseWheel>", scroll)  # Windows/Mac
        viewer.bind("<Button-4>", scroll)    # Linux scroll up
        viewer.bind("<Button-5>", scroll)    # Linux scroll down

        # Show first slice
        show_slice(0)
    
    def on_exit(self):
        try:
            with open(CONFIG_FILE, "w") as f:
                config = {
                    "settings_path": self.settings_path,
                    "mrc_path": self.mrc_path
                }
                json.dump(config, f, indent=4)
                self.root.destroy()  # Actually close the window
        except Exception as e:
            print(f"Failed to save file: {e}")
        
    def format_remaining_time(self, seconds_remaining):
        seconds_remaining = int(round(seconds_remaining))
        if seconds_remaining < 60:
            return f"{seconds_remaining} second{'s' if seconds_remaining != 1 else ''}"
        else:
            minutes = seconds_remaining // 60
            seconds = seconds_remaining % 60
            return (f"{minutes} minute{'s' if minutes!=1 else ''}") + (f", {seconds} second{'s' if seconds!=1 else ''}" if seconds>0 else '')
                    
    













    def sign(self, x):
        return 1 if x > 0 else -1 if x < 0 else 0

    def create_circular_kernel(self, radius):
        """Create a circular kernel mask"""
        y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
        mask = x*x + y*y <= radius*radius
        kernel = mask.astype(np.float32)
        kernel /= np.sum(kernel.astype(np.uint8))
        return kernel

    def process_image(self, img_gray):
        threshold_val = self.init_threshold
        radius_val = self.init_radius
        circ_thresh_val = self.init_circ_thresh

        # Threshold image (binary)
        kernel = self.create_circular_kernel(radius_val)
        img = cv2.filter2D(src=img_gray.astype(np.uint8), ddepth=-1, kernel=kernel)
        _, thresh = cv2.threshold(img, threshold_val, 255, cv2.THRESH_BINARY)

        # Find circular contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circularities = [4 * math.pi * cv2.contourArea(c) / (cv2.arcLength(c, True) ** 2) if cv2.arcLength(c, True) != 0 else 0 for c in contours]
        circular = []
        peanut = []
        for c, circ in zip(contours, circularities):
            if circ >= circ_thresh_val:
                circular.append(c)
            else: 
                peanut.append(c)
        filtered = [c for c, circ in zip(contours, circularities) if circ >= circ_thresh_val]
        
        output_binary = np.zeros_like(thresh)
        cv2.drawContours(output_binary, filtered, -1, color=255, thickness=-1)

        return output_binary

    def process_stack_along_axis(self, stack, axis):
        this_step_weight = 1/2 * 1/3
        """
        Process slices along the given axis (0=z, 1=y, 2=x) and return result in (Z, Y, X) shape
        """
        if axis == 0:  # XY plane (default)
            processed = []
            n = stack.shape[0]
            tenth_n = int(math.ceil(n/10))
            for z in range(n):
                processed.append(self.process_image(stack[z]))
                if z%tenth_n==0:
                    self.temp_var += this_step_weight/10
                    self.root.after(0, self.imgproc_label.config, {"text":f"{self.temp_var*100:.1f}%"})

                if self.stop_requested:
                    return np.zeros((1,1))
                
            processed = np.array(processed, dtype=np.uint8)
            self.temp_var = 1*this_step_weight
            self.root.after(0, self.imgproc_label.config, {"text":f"{self.temp_var*100:.1f}%"})
        elif axis == 1:  # XZ plane
            processed = []
            n = stack.shape[1]
            tenth_n = int(math.ceil(n/10))
            for y in range(n):
                processed.append(self.process_image(stack[:, y, :]))
                if y%tenth_n==0:
                    self.temp_var += this_step_weight/10
                    self.root.after(0, self.imgproc_label.config, {"text":f"{self.temp_var*100:.1f}%"})

                if self.stop_requested:
                    return np.zeros((1,1))
                
            processed = np.array(processed, dtype=np.uint8)
            processed = np.transpose(processed, (1, 0, 2))  # from (Y, Z, X) → (Z, Y, X)
            self.temp_var = 2*this_step_weight
            self.root.after(0, self.imgproc_label.config, {"text":f"{self.temp_var*100:.1f}%"})
        elif axis == 2:  # YZ plane
            processed = []
            n = stack.shape[2]
            tenth_n = int(math.ceil(n/10))
            for x in range(n):
                processed.append(self.process_image(stack[:, :, x]))
                if x%tenth_n==0:
                    self.temp_var += this_step_weight/10
                    self.root.after(0, self.imgproc_label.config, {"text":f"{self.temp_var*100:.1f}%"})

                if self.stop_requested:
                    return np.zeros((1,1))
                
            processed = np.array(processed, dtype=np.uint8)
            processed = np.transpose(processed, (1, 2, 0))  # from (X, Z, Y) → (Z, Y, X)
            self.temp_var = 3*this_step_weight
            self.root.after(0, self.imgproc_label.config, {"text":f"{self.temp_var*100:.1f}%"})
        else:
            raise ValueError("Axis must be 0 (XY), 1 (XZ), or 2 (YZ)")

        return processed
    













    def detect_vesicles(self, zstack_binary, max_end_area=200, min_widest_area=200):
        structure = np.array([[[0,0,0],[0,1,0],[0,0,0]],
                        [[0,1,0],[1,1,1],[0,1,0]],
                        [[0,0,0],[0,1,0],[0,0,0]]], dtype=np.uint8)
        labeled, num_features = label(zstack_binary, structure=structure)
        objects = find_objects(labeled)

        num_detected_voxels = np.sum(zstack_binary)
        num_labeled_voxels = np.sum(labeled > 0)
        # print(f"{num_detected_voxels = }, {num_labeled_voxels = }")
        
        missing = sum(1 for s in objects if s is None)
        # print(f"{missing} components returned None from find_objects")

        vesicle_bounding_boxes = []
        print(f"Detecting vesicles in {num_features} connected components...")

        for i, slice_tuple in enumerate(objects, start=1):

            # Extract subregion and mask for this label
            subregion = labeled[slice_tuple]
            component_mask = (subregion == i)

            # Sum areas along z axis (i.e. per-slice 2D area)
            z_start, z_stop = slice_tuple[0].start, slice_tuple[0].stop
            z_range = z_stop - z_start
            
            y_start, y_stop = slice_tuple[1].start, slice_tuple[1].stop
            y_range = y_stop - y_start
            
            x_start, x_stop = slice_tuple[2].start, slice_tuple[2].stop
            x_range = x_stop - x_start

            thin_threshold = 20
            if z_range < thin_threshold or y_range < thin_threshold or x_range < thin_threshold:
                continue  # Ignore too thin components

            thick_threshold = 160
            if z_range > thick_threshold or y_range > thick_threshold or x_range > thick_threshold:
                continue # Ignore too thick components

            # Compute per-slice areas
            per_slice_areas = [np.sum(component_mask[z_idx - z_start]) for z_idx in range(z_start, z_stop)]

            first_area = per_slice_areas[0]
            last_area = per_slice_areas[-1]
            max_area = max(per_slice_areas)

            if (first_area < max_end_area or last_area < max_end_area) and max_area >= min_widest_area:
                # print(f"Component {i}: First={first_area}, Max={max_area}, Last={last_area}")
                # print(f"  ✔ Kept: starts at slice {z_start}, spans {z_range} slices\n")
                vesicle_bounding_boxes.append((i, slice_tuple))

        print(f"{len(vesicle_bounding_boxes)} vesicle(s) kept after filtering.")
        return vesicle_bounding_boxes, labeled

    def reconstruct_mask_from_labels(self, labeled, label_bbox_pairs):
        output = np.zeros_like(labeled, dtype=np.uint8)
        for label_num, bbox in label_bbox_pairs:
            region = labeled[bbox]
            mask = (region == label_num)
            output[bbox][mask] = 255
        return output
    































if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessorApp(root)
    root.mainloop()