import os
import cv2
import numpy as np
import torch
import faiss
import pickle
import open_clip
import rasterio
from PIL import Image, ImageTk
from tkinter import Tk, Label, Button, Canvas, filedialog, messagebox, Toplevel, Entry, Frame, Scrollbar, Scale, VERTICAL, HORIZONTAL, LEFT, X, END
from tkinter.ttk import Progressbar
from pathlib import Path
import shutil
from sklearn.metrics.pairwise import cosine_similarity
import warnings

warnings.filterwarnings("ignore")

# --- Configuration for Search App ---
CHIP_SIZE_SEARCH = (224,224)
OVERLAP_PERCENT = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SUPPORTED_IMAGE_TYPES = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')

# --- Configuration for Visualizer ---
CHIP_SIZE_VIZ = 224
MERGE_THRESHOLD = 50 
TARGET_OBJECT = "Metro Shed" 
OUTPUT_LABEL_FILENAME = "all_merged_labels.txt"
BOX_COLOR = (0, 0, 255)
BOX_THICKNESS = 2

# --- 1. Core Data Processing Functions for Search ---

def generate_chips(image_path_str, chip_size=CHIP_SIZE_SEARCH, overlap_percent=OVERLAP_PERCENT):
    """Generates overlapping chips from a single image."""
    path = Path(image_path_str)
    if path.suffix.lower() in ('.tif', '.tiff'):
        try:
            with rasterio.open(image_path_str) as src:
                data = src.read()
                h, w = src.height, src.width
                if len(data) >= 3:
                    data = data[:3]
                else:
                    last = data[-1:]
                    while len(data) < 3:
                        data = np.concatenate([data, last], axis=0)
                for i in range(3):
                    band = data[i]
                    if band.dtype != np.uint8:
                        p1, p99 = np.percentile(band, [1, 99])
                        if p1 < p99:
                            band_clipped = np.clip((band - p1) / (p99 - p1) * 255, 0, 255).astype(np.uint8)
                        else:
                            band_clipped = np.zeros_like(band, dtype=np.uint8)
                        data[i] = band_clipped
                img_array = np.transpose(data, (1, 2, 0)).astype(np.uint8)
                img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"Error reading {image_path_str}: {e}")
            return [], [], []
    else:
        img = cv2.imread(str(image_path_str))
        if img is None:
            print(f"Error: Could not read image at {image_path_str}")
            return [], [], []
        h, w, _ = img.shape
    h, w, _ = img.shape
    chip_h, chip_w = chip_size
    overlap_h = int(chip_h * overlap_percent)
    overlap_w = int(chip_w * overlap_percent)
    chips = []
    coords = []
    img_wh = []
    
    pad_h = (chip_h - overlap_h) - (h - overlap_h) % (chip_h - overlap_h) if (h - overlap_h) % (chip_h - overlap_h) != 0 else 0
    pad_w = (chip_w - overlap_w) - (w - overlap_w) % (chip_w - overlap_w) if (w - overlap_w) % (chip_w - overlap_w) != 0 else 0
    
    padded_img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    padded_h, padded_w, _ = padded_img.shape
    
    for y in range(0, padded_h - chip_h + 1, chip_h - overlap_h):
        for x in range(0, padded_w - chip_w + 1, chip_w - overlap_w):
            chip = padded_img[y:y+chip_h, x:x+chip_w]
            chips.append(chip)
            coords.append([x,y])
            img_wh.append([w,h])
    return chips, coords, img_wh


def process_all_images_and_generate_embeddings(app_instance):
    """Processes all images in the source folder, generates chips, and creates CLIP embeddings."""
    source_dir = app_instance.source_dir
    output_dir = app_instance.output_dir
    if not source_dir:
        messagebox.showerror("Error", "No source directory selected. Please select source directory.")
        return
    if not output_dir:
        messagebox.showerror("Error", "Output directory is not selected. Please select an output directory.")
        return

    FOLDER_IMAGES = Path(source_dir)

    if not any(FOLDER_IMAGES.iterdir()):
        messagebox.showerror("Error", "Source directory is empty. Please add images to the source directory.")
        return

    image_files = [f for f in FOLDER_IMAGES.iterdir() if f.suffix.lower() in SUPPORTED_IMAGE_TYPES]

    if not image_files:
        messagebox.showerror("Error", "No supported image files found in the source directory.")
        return

    FOLDER_CHIPS = Path(output_dir) / 'folder_chips'
    FOLDER_EMBEDDINGS = Path(output_dir) / 'folder_embeddings'

    FOLDER_CHIPS.mkdir(exist_ok=True)
    FOLDER_EMBEDDINGS.mkdir(exist_ok=True)

    try:
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')
        model.to(DEVICE)
        model.eval()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load OpenCLIP model: {e}")
        return

    progress_bar_window = Toplevel()
    progress_bar_window.title("Processing Images")
    progress_label = Label(progress_bar_window, text="Generating embeddings...")
    progress_label.pack(pady=10)
    progress = Progressbar(progress_bar_window, orient=HORIZONTAL, length=300, mode='determinate')
    progress.pack(pady=10, padx=10)

    for i, image_path in enumerate(image_files):
        progress['value'] = (i + 1) * 100 / len(image_files)
        progress_bar_window.update_idletasks()
        
        img_base_name = image_path.stem
        chip_folder_path = FOLDER_CHIPS / img_base_name
        chip_folder_path.mkdir(exist_ok=True)
        
        chips, coords, img_wh = generate_chips(image_path)
        if not chips: continue
        
        embedding_folder_path = FOLDER_EMBEDDINGS / img_base_name
        embedding_folder_path.mkdir(exist_ok=True)
        
        for j, chip_cv2 in enumerate(chips):
            chip_filename = f"{img_base_name}_chip_{j}_{img_wh[j][0]}_{img_wh[j][1]}_{coords[j][0]}_{coords[j][1]}.jpg"
            chip_pil = Image.fromarray(cv2.cvtColor(chip_cv2, cv2.COLOR_BGR2RGB))
            chip_img_tensor = preprocess(chip_pil).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                embedding = model.encode_image(chip_img_tensor)
                embedding /= embedding.norm(dim=-1, keepdim=True)
            
            emb_filename = Path(chip_filename).stem + '.pt'
            torch.save(embedding.squeeze().cpu(), embedding_folder_path / emb_filename)
            
            # Save the visual chip image for later retrieval
            chip_save_path = chip_folder_path / chip_filename
            chip_pil.save(chip_save_path)
    
    progress_bar_window.destroy()
    messagebox.showinfo("Success", "All images processed and embeddings saved!")
    
    app_instance.build_faiss_index_ui()

def setup_faiss_index(app_instance):
    """Builds and saves a FAISS index from all generated embeddings."""
    output_dir = app_instance.output_dir
    if not output_dir:
        messagebox.showerror("Error", "Output directory is not selected. Please select an output directory.")
        return None, None
    
    FOLDER_EMBEDDINGS = Path(output_dir) / 'folder_embeddings'
    
    all_embeddings = []
    metadata = []
    
    if not FOLDER_EMBEDDINGS.exists() or not any(FOLDER_EMBEDDINGS.iterdir()):
        messagebox.showerror("Error", "Embedding folder is empty. Please run 'Process Images & Create Embeddings' first.")
        return None, None

    embedding_files = list(FOLDER_EMBEDDINGS.rglob('*.pt'))
    if not embedding_files:
        messagebox.showerror("Error", "No embedding files found. Index cannot be built.")
        return None, None

    for emb_path in embedding_files:
        try:
            embedding = torch.load(emb_path).numpy().astype('float32')
            all_embeddings.append(embedding)
            metadata.append({'parent_image': emb_path.parent.name, 'chip_name': emb_path.name})
        except Exception as e:
            print(f"Error loading {emb_path}: {e}")
            
    embeddings_np = np.vstack(all_embeddings)
    dimension = embeddings_np.shape[1]
    
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)
    
    FAISS_PATH = Path(output_dir) / 'FAISS'
    FAISS_PATH.mkdir(exist_ok=True)
    
    faiss.write_index(index, str(FAISS_PATH / 'faiss_index.bin'))
    with open(FAISS_PATH / 'faiss_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
        
    messagebox.showinfo("Success", "FAISS index built and saved successfully!")
    return index, metadata

def prepare_user_image(user_image):
    """Prepares the user's cropped image based on a set of rules for embedding."""
    img_width, img_height = user_image.size
    prepared_images = []
    if img_width < 224 and img_height < 224:
        new_image = Image.new('RGB', (224, 224), (0, 0, 0))
        paste_x = (224 - img_width) // 2
        paste_y = (224 - img_height) // 2
        new_image.paste(user_image, (paste_x, paste_y))
        prepared_images.append(new_image)
    elif (224 <= img_width <= 512) or (224 <= img_height <= 512):
        if img_width > img_height:
            new_size = (img_width, img_width)
            new_image = Image.new('RGB', new_size, (0, 0, 0))
            new_image.paste(user_image, (0, (img_width - img_height) // 2))
        else:
            new_size = (img_height, img_height)
            new_image = Image.new('RGB', new_size, (0, 0, 0))
            new_image.paste(user_image, ((img_height - img_width) // 2, 0))
        final_image = new_image.resize((224, 224), Image.Resampling.LANCZOS)
        prepared_images.append(final_image)
    elif img_width > 512 and img_height > 512:
        chip_size = 512
        overlap = int(chip_size * 0.5)
        for y in range(0, img_height, chip_size - overlap):
            if y + chip_size > img_height: y = img_height - chip_size
            for x in range(0, img_width, chip_size - overlap):
                if x + chip_size > img_width: x = img_width - chip_size
                chip = user_image.crop((x, y, x + chip_size, y + chip_size))
                prepared_images.append(chip.resize((224, 224), Image.Resampling.LANCZOS))
                if x + chip_size >= img_width: break
            if y + chip_size >= img_height: break
    elif (img_width > 512 and img_height <= 512) or (img_width <= 512 and img_height > 512):
        chip_size = 512
        overlap = int(chip_size * 0.5)
        if img_width > 512:
            new_height = 512
            new_image = Image.new('RGB', (img_width, new_height), (0, 0, 0))
            new_image.paste(user_image, (0, (new_height - img_height) // 2))
            for x in range(0, img_width, chip_size - overlap):
                if x + chip_size > img_width: x = img_width - chip_size
                chip = new_image.crop((x, 0, x + chip_size, new_height))
                prepared_images.append(chip.resize((224, 224), Image.Resampling.LANCZOS))
                if x + chip_size >= img_width: break
        elif img_height > 512:
            new_width = 512
            new_image = Image.new('RGB', (new_width, img_height), (0, 0, 0))
            new_image.paste(user_image, ((new_width - img_width) // 2, 0))
            for y in range(0, img_height, chip_size - overlap):
                if y + chip_size > img_height: y = img_height - chip_size
                chip = new_image.crop((0, y, new_width, y + chip_size))
                prepared_images.append(chip.resize((224, 224), Image.Resampling.LANCZOS))
                if y + chip_size >= img_height: break
    return prepared_images


def find_similar_images(user_images, faiss_index, metadata, model, preprocess, source_dir):
    """Finds similar image chips based on a user-provided list of cropped images."""
    if not user_images:
        return []
    
    all_search_results = []
    with torch.no_grad():
        for user_image in user_images:
            prepared_images = prepare_user_image(user_image)
            for img in prepared_images:
                img_tensor = preprocess(img).unsqueeze(0).to(DEVICE)
                embedding = model.encode_image(img_tensor)
                embedding /= embedding.norm(dim=-1, keepdim=True)
                user_embedding = embedding.cpu().numpy().astype('float32')
                
                top_k = 100
                distances, indices = faiss_index.search(user_embedding, top_k)
                
                for i, dist in zip(indices[0], distances[0]):
                    if 0 <= i < len(metadata):
                        parent_image_name = metadata[i]['parent_image']
                        chip_name = metadata[i]['chip_name']
                        
                        original_image_path = "Path not found"
                        for ext in SUPPORTED_IMAGE_TYPES:
                            potential_path = Path(source_dir) / (parent_image_name + ext)
                            if potential_path.exists():
                                original_image_path = str(potential_path)
                                break
                        
                        # Convert L2 distance to a 0-100 similarity score
                        similarity_score = 25 * (4 - dist)
                        
                        all_search_results.append({
                            'parent_image_name': parent_image_name,
                            'parent_image_path': original_image_path,
                            'chip_name': chip_name,
                            'similarity_score': similarity_score
                        })
    
    return all_search_results

# --- Visualizer Functions ---

class DisjointSetUnion:
    """A simple implementation of the Disjoint Set Union (DSU) data structure."""
    def __init__(self, n_elements):
        self.parent = list(range(n_elements))

    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j
            return True
        return False

def boxes_are_close(box_a, box_b, threshold):
    """Checks if two bounding boxes are close enough."""
    x1_a, y1_a, x2_a, y2_a = box_a
    x1_b, y1_b, x2_b, y2_b = box_b

    x1_a_exp = x1_a - threshold
    y1_a_exp = y1_a - threshold
    x2_a_exp = x2_a + threshold
    y2_a_exp = y2_a + threshold

    intersects = (x1_a_exp < x2_b and x2_a_exp > x1_b and
                  y1_a_exp < y2_b and y2_a_exp > y1_b)
    
    return intersects

def merge_final_overlaps(boxes: list):
    """Performs a final, iterative merge on any remaining overlapping boxes."""
    if not boxes: return []
    merged = False
    while not merged:
        merged = True
        i = 0
        while i < len(boxes):
            j = i + 1
            while j < len(boxes):
                if boxes_are_close(boxes[i], boxes[j], threshold=0):
                    merged_box = (
                        min(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1]),
                        max(boxes[i][2], boxes[j][2]), max(boxes[i][3], boxes[j][3])
                    )
                    boxes[i] = merged_box
                    del boxes[j]
                    merged = False
                else:
                    j += 1
            i += 1
    return boxes

def merge_overlapping_boxes(boxes: list):
    """Merges a list of overlapping/proximate bounding boxes using DSU."""
    if not boxes: return []
    num_boxes = len(boxes)
    dsu = DisjointSetUnion(num_boxes)
    for i in range(num_boxes):
        for j in range(i + 1, num_boxes):
            if boxes_are_close(boxes[i], boxes[j], MERGE_THRESHOLD):
                dsu.union(i, j)

    dsu_merged_boxes = {}
    for i in range(num_boxes):
        root = dsu.find(i)
        if root not in dsu_merged_boxes:
            dsu_merged_boxes[root] = list(boxes[i])
        else:
            current_box = dsu_merged_boxes[root]
            box = boxes[i]
            dsu_merged_boxes[root] = [
                min(current_box[0], box[0]), min(current_box[1], box[1]),
                max(current_box[2], box[2]), max(current_box[3], box[3])
            ]
    dsu_merged_list = [tuple(box) for box in dsu_merged_boxes.values()]
    return merge_final_overlaps(dsu_merged_list)

def load_and_preprocess_image(image_path, preprocess_fn):
    """Loads an image, converts to RGB, and applies the OpenCLIP preprocess function."""
    try:
        img_pil = Image.open(image_path).convert('RGB')
        return preprocess_fn(img_pil).unsqueeze(0).to(DEVICE)
    except Exception:
        return None

def calculate_similarity_score(query_embedding, box_crop_pil, model, preprocess):
    """Calculates the cosine similarity between the query embedding and the cropped box image."""
    try:
        merged_box_crop_resized = box_crop_pil.resize((224, 224), Image.Resampling.LANCZOS)
        merged_box_tensor = preprocess(merged_box_crop_resized).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            merged_box_embedding = model.encode_image(merged_box_tensor)
            merged_box_embedding /= merged_box_embedding.norm(dim=-1, keepdim=True)
        
        similarity = cosine_similarity(
            query_embedding.cpu().numpy(), 
            merged_box_embedding.cpu().numpy()
        )[0][0]

        # Normalize the similarity from the range [-1, 1] to [0, 1]
        similarity_score = (similarity + 1) / 2 
        return similarity_score
        
    except Exception as e:
        return 0.0

def run_visual_retrieval_pipeline(source_dir, output_dir, target_object="Metro Shed"):
    """
    Runs the full pipeline: Loads CLIP, merges boxes, calculates similarity, 
    visualizes, saves results into a TARGET_OBJECT subfolder, and moves the query chip.
    """
    
    # 0. Setup and Initial Checks
    query_chip_path = Path(output_dir) / 'query_chip' / 'q_chip.jpg'
    if not query_chip_path.exists():
        print(f"Error: Query chip not found at '{query_chip_path}'. Please ensure it exists.")
        return
    
    # Define the dynamic output folder path
    output_folder = Path(output_dir) / 'visualized_results_merged' / target_object
    output_folder.mkdir(parents=True, exist_ok=True)
    output_label_path = output_folder / OUTPUT_LABEL_FILENAME

    folder_images = Path(source_dir)
    folder_chips = Path(output_dir) / 'search_results'

    # 1. Load the OpenCLIP model
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-L-14', pretrained='laion2b_s32b_b82k'
        )
        model.to(DEVICE)
        model.eval()
        print("✅ OpenCLIP model loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load OpenCLIP model: {e}")
        return

    # 2. Generate embedding for the query chip
    query_img_tensor = load_and_preprocess_image(query_chip_path, preprocess)
    if query_img_tensor is None: return
        
    with torch.no_grad():
        query_embedding = model.encode_image(query_img_tensor)
        query_embedding /= query_embedding.norm(dim=-1, keepdim=True)
    
    print("✅ Query chip embedding generated.")

    # 3. Parse filenames and group chips by parent image
    parent_images_data = {}
    print("\n--- Step 1: Parsing chips and grouping by parent image ---")
    for filename in os.listdir(folder_chips):
        if filename.endswith(".jpg"):
            try:
                file_without_ext = os.path.splitext(filename)[0]
                if '_chip_' in file_without_ext:
                    basename_part, rest_of_filename = file_without_ext.split('_chip_', 1)
                    coord_parts = rest_of_filename.rsplit('_', 2)
                    if len(coord_parts) == 3:
                        x1 = int(coord_parts[1])
                        y1 = int(coord_parts[2])
                        parent_images_data.setdefault(basename_part, []).append((x1, y1, x1 + CHIP_SIZE_VIZ, y1 + CHIP_SIZE_VIZ))
            except Exception:
                continue

    # 4. Process each parent image: Merge, Calculate Similarity, Visualize, and Save
    all_final_labels = []
    print("\n--- Step 2: Merging boxes, calculating similarity, and visualizing ---")
    
    for parent_basename, original_boxes in parent_images_data.items():
        parent_image_name = f"{parent_basename}.jpg"
        parent_image_path = folder_images / parent_image_name
        
        if not parent_image_path.exists():
            # Try .tif
            parent_image_path = folder_images / f"{parent_basename}.tif"
            if not parent_image_path.exists(): continue
        
        # Load image handling both jpg and tif
        if parent_image_path.suffix.lower() in ['.tif', '.tiff']:
            try:
                with rasterio.open(parent_image_path) as src:
                    data = src.read()
                    if len(data) >= 3:
                        data = data[:3]
                    else:
                        last = data[-1:]
                        while len(data) < 3:
                            data = np.concatenate([data, last], axis=0)
                    for i in range(data.shape[0]):
                        band = data[i]
                        if band.dtype != np.uint8:
                            p1, p99 = np.percentile(band, [1, 99])
                            if p1 < p99:
                                band_clipped = np.clip((band - p1) / (p99 - p1) * 255, 0, 255).astype(np.uint8)
                            else:
                                band_clipped = np.zeros_like(band, dtype=np.uint8)
                            data[i] = band_clipped
                    img_array = np.transpose(data, (1, 2, 0))
                    parent_img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"Error loading TIF {parent_image_path}: {e}")
                continue
        else:
            parent_img_cv = cv2.imread(str(parent_image_path))
            if parent_img_cv is None: continue
        
        try:
            parent_img_pil = Image.open(parent_image_path).convert('RGB')
        except Exception: continue
        
        merged_boxes = merge_overlapping_boxes(original_boxes)

        # c. Process Merged Boxes: Calculate Similarity and Prepare Labels
        for x1, y1, x2, y2 in merged_boxes:
            merged_box_crop = parent_img_pil.crop((x1, y1, x2, y2))
            similarity_score = calculate_similarity_score(query_embedding, merged_box_crop, model, preprocess)

            # Draw Bounding Box 
            cv2.rectangle(parent_img_cv, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
            
            # Store the final label data
            all_final_labels.append({
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'target_object': target_object,
                'parent_image_name': parent_image_name,
                'similarity_score': similarity_score
            })
        
        # Save the modified image to the TARGET_OBJECT subfolder
        output_path = output_folder / f"{parent_basename}_visualized.jpg"
        cv2.imwrite(str(output_path), parent_img_cv)
        print(f"Saved image and processed {len(merged_boxes)} merged boxes for: {parent_basename}")

    # 5. Save all final results to the single output file
    print("\n--- Step 3: Saving all final labels with similarity scores ---")
    with open(output_label_path, 'w') as f_out:
        for score_data in all_final_labels:
            line = (
                f"{score_data['x1']},{score_data['y1']},{score_data['x2']},{score_data['y2']},"
                f"{score_data['target_object']},{score_data['parent_image_name']},"
                f"{score_data['similarity_score']:.4f}\n" 
            )
            f_out.write(line)

    # 6. CUT/PASTE (Move) the Query Chip to the Results Folder
    print("\n--- Step 4: Moving Query Chip to Results Folder ---")
    try:
        # shutil.move is used for "cut paste"
        shutil.move(str(query_chip_path), str(output_folder / query_chip_path.name))
        print(f"✅ Moved query chip from '{query_chip_path.parent}' to '{output_folder}'")
    except FileNotFoundError:
        print(f"❌ Error: Query chip not found at '{query_chip_path}' during move operation. It may have already been moved.")
    except Exception as e:
        print(f"❌ Error moving query chip: {e}")


    print("\n✅ Process completed successfully!")
    print(f"Total merged boxes processed: {len(all_final_labels)}")
    print(f"All labels with similarity scores saved to: '{output_label_path}'")
    print(f"Visualized images and Query Chip saved to: '{output_folder}'")

# --- 2. Tkinter UI and App Logic ---
class ImageSearchApp:
    def __init__(self, master):
        self.master = master
        master.title("Multi-Modal Visual Search")
        master.geometry("1200x800")
        master.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.source_dir = None
        self.output_dir = None
        self.original_image = None
        self.tk_image = None
        self.cropped_images = []
        self.rect_coords = []
        self.rect_canvas_ids = []
        self.uploaded_chip_names = []
        self.faiss_index = None
        self.metadata = None
        self.model = None
        self.preprocess = None
        
        self.x1, self.y1, self.x2, self.y2 = 0, 0, 0, 0
        self.rect_id = None
        self.start_x, self.start_y = None, None
        
        # Pan attributes
        self.pan_x = 0
        self.pan_y = 0
        self.is_drawing = False
        self.is_panning = False
        self.pan_start_x = 0
        self.pan_start_y = 0

        # Attributes for displaying the image on the canvas
        self.image_display_x = 0
        self.image_display_y = 0
        self.resized_image = None

        self.create_widgets()
        self.load_model()

    def on_closing(self):
        self.master.destroy()

    def create_widgets(self):
        top_frame = Frame(self.master)
        top_frame.pack(fill=X, pady=10, padx=10)

        Button(top_frame, text="Select Source Directory", command=self.select_source_dir).pack(side=LEFT, padx=5)
        Button(top_frame, text="Select Output Directory", command=self.select_output_dir).pack(side=LEFT, padx=5)
        Button(top_frame, text="Process Images & Create Embeddings", command=lambda: process_all_images_and_generate_embeddings(self)).pack(side=LEFT, padx=5)
        Button(top_frame, text="Load FAISS Index", command=self.load_faiss_index).pack(side=LEFT, padx=5)
        Button(top_frame, text="Load Image for Search", command=self.load_image_for_search).pack(side=LEFT, padx=5)
        Button(top_frame, text="Upload Query Chips", command=self.upload_query_chips).pack(side=LEFT, padx=5)
        Button(top_frame, text="Run Similarity Visualization", command=self.run_similarity_visualization).pack(side=LEFT, padx=5)
        
        self.canvas = Canvas(self.master, bg="grey", relief="sunken", borderwidth=2)
        self.canvas.pack(fill="both", expand=True, padx=10)

        # Bindings for drawing, pan, double click
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_press)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)
        self.canvas.bind("<Button-2>", self.on_middle_press)  # Middle button for pan start
        self.canvas.bind("<B2-Motion>", self.on_middle_drag)  # Middle drag for pan
        self.canvas.bind("<ButtonRelease-2>", self.on_middle_release)
        self.canvas.bind("<Configure>", self.on_canvas_resize)

        bottom_frame = Frame(self.master)
        bottom_frame.pack(fill=X, pady=10, padx=10)
        
        Button(bottom_frame, text="Search from Drawn Box", command=self.perform_image_search_ui).pack(side=LEFT, padx=5)

        Label(bottom_frame, text="Text:", font=("Arial", 10, "bold")).pack(side=LEFT, padx=(15, 5))
        self.text_search_entry = Entry(bottom_frame, width=40, font=("Arial", 10))
        self.text_search_entry.pack(side=LEFT, padx=5, fill=X, expand=True)
        Button(bottom_frame, text="Search by Text", command=self.perform_text_search_ui).pack(side=LEFT, padx=5)

        hybrid_frame = Frame(bottom_frame)
        hybrid_frame.pack(side=LEFT, padx=(15, 5))

        Button(hybrid_frame, text="Hybrid Search (Image+Text)", command=self.perform_hybrid_search_ui).pack(side=LEFT)
        Label(hybrid_frame, text="Img").pack(side=LEFT, padx=(10,0))
        self.weight_slider = Scale(hybrid_frame, from_=0, to=100, orient=HORIZONTAL, length=120, sliderlength=15, showvalue=0)
        self.weight_slider.set(50)
        self.weight_slider.pack(side=LEFT)
        Label(hybrid_frame, text="Txt").pack(side=LEFT)

        results_outer_frame = Frame(self.master)
        results_outer_frame.pack(fill="both", expand=True, padx=10, pady=5)
        Label(results_outer_frame, text="Search Results:", font=("Arial", 14, "bold")).pack(anchor='w')
        
        result_canvas_frame = Frame(results_outer_frame)
        result_canvas_frame.pack(fill="both", expand=True)
        self.result_canvas = Canvas(result_canvas_frame)
        self.result_scrollbar = Scrollbar(result_canvas_frame, orient=VERTICAL, command=self.result_canvas.yview)
        self.scrollable_frame = Frame(self.result_canvas)
        
        self.scrollable_frame.bind("<Configure>", lambda e: self.result_canvas.configure(scrollregion=self.result_canvas.bbox("all")))
        self.result_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.result_canvas.configure(yscrollcommand=self.result_scrollbar.set)
        
        self.result_canvas.pack(side=LEFT, fill="both", expand=True)
        self.result_scrollbar.pack(side=LEFT, fill="y")

    def select_source_dir(self):
        dir_path = filedialog.askdirectory(title="Select Source Directory for Satellite Imagery")
        if dir_path:
            self.source_dir = dir_path
            messagebox.showinfo("Selected", f"Source directory set to: {dir_path}")

    def select_output_dir(self):
        dir_path = filedialog.askdirectory(title="Select Output Directory")
        if dir_path:
            self.output_dir = dir_path
            messagebox.showinfo("Selected", f"Output directory set to: {dir_path}")

    def load_model(self):
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')
            self.model.to(DEVICE)
            self.model.eval()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")

    def load_faiss_index(self):
        if not self.output_dir:
            messagebox.showerror("Error", "Please select output directory first.")
            return
        faiss_path = Path(self.output_dir) / 'FAISS'
        index_path = faiss_path / 'faiss_index.bin'
        meta_path = faiss_path / 'faiss_metadata.pkl'
        if index_path.exists() and meta_path.exists():
            self.faiss_index = faiss.read_index(str(index_path))
            with open(meta_path, 'rb') as f:
                self.metadata = pickle.load(f)
            messagebox.showinfo("Success", "FAISS index loaded successfully!")
        else:
            messagebox.showwarning("Warning", "FAISS index files not found in output directory.")

    def build_faiss_index_ui(self):
        self.faiss_index, self.metadata = setup_faiss_index(self)

    def run_similarity_visualization(self):
        if not self.output_dir or not self.source_dir:
            messagebox.showerror("Error", "Source and output directories must be selected.")
            return
        query_text = self.text_search_entry.get().strip()
        if not query_text:
            target_object = TARGET_OBJECT
        else:
            target_object = query_text.replace(" ", "_").title()
        run_visual_retrieval_pipeline(self.source_dir, self.output_dir, target_object)
        messagebox.showinfo("Success", f"Similarity visualization complete for {target_object}")

    def load_image_for_search(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*" + ";*".join(SUPPORTED_IMAGE_TYPES))])
        if file_path:
            try:
                with rasterio.open(file_path) as src:
                    data = src.read()
                    # Force to 3 bands: take first 3, or replicate if fewer
                    if len(data) >= 3:
                        data = data[:3]
                    else:
                        while len(data) < 3:
                            data = np.concatenate([data, data[-1:]], axis=0)
                    # Percentile clip + scale per band for contrast
                    for i in range(data.shape[0]):
                        band = data[i]
                        if band.dtype == np.uint8:
                            continue
                        p1, p99 = np.percentile(band, [1, 99])
                        if p1 < p99:
                            band_clipped = np.clip((band - p1) / (p99 - p1) * 255, 0, 255)
                        else:
                            band_clipped = np.zeros_like(band)
                        data[i] = band_clipped.astype(np.uint8)
                    img_array = np.transpose(data, (1, 2, 0))
                    self.original_image = Image.fromarray(img_array)
                self.cropped_images = []
                self.rect_coords = []
                self.rect_canvas_ids = []
                self.uploaded_chip_names = []
                self.pan_x = 0
                self.pan_y = 0
                self.display_image()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
            
    def upload_query_chips(self):
        if len(self.cropped_images) >= 5:
            messagebox.showwarning("Maximum Chips", "At most 5 query chips allowed.")
            return
        file_paths = filedialog.askopenfilenames(filetypes=[("Image files", "*" + ";*".join(SUPPORTED_IMAGE_TYPES))])
        uploaded_count = 0
        for path in file_paths:
            if len(self.cropped_images) >= 5:
                break
            chip_name = Path(path).stem
            if chip_name in self.uploaded_chip_names:
                messagebox.showwarning("Duplicate Chip", f"Chip '{chip_name}' already uploaded. Skipping.")
                continue
            try:
                with rasterio.open(path) as src:
                    data = src.read()
                    # Force to 3 bands: take first 3, or replicate if fewer
                    if len(data) >= 3:
                        data = data[:3]
                    else:
                        while len(data) < 3:
                            data = np.concatenate([data, data[-1:]], axis=0)
                    # Percentile clip + scale per band for contrast
                    for i in range(data.shape[0]):
                        band = data[i]
                        if band.dtype == np.uint8:
                            continue
                        p1, p99 = np.percentile(band, [1, 99])
                        if p1 < p99:
                            band_clipped = np.clip((band - p1) / (p99 - p1) * 255, 0, 255)
                        else:
                            band_clipped = np.zeros_like(band)
                        data[i] = band_clipped.astype(np.uint8)
                    img_array = np.transpose(data, (1, 2, 0))
                    img_pil = Image.fromarray(img_array)
                    self.cropped_images.append(img_pil)
                    self.uploaded_chip_names.append(chip_name)
                    uploaded_count += 1
            except Exception as e:
                print(f"Error loading {path}: {e}")
        if uploaded_count > 0:
            messagebox.showinfo("Uploaded", f"Uploaded {uploaded_count} query chips. Total: {len(self.cropped_images)}")

    # Pan methods
    def on_middle_press(self, event):
        self.is_panning = True
        self.pan_start_x = event.x
        self.pan_start_y = event.y

    def on_middle_drag(self, event):
        if self.is_panning:
            dx = event.x - self.pan_start_x
            dy = event.y - self.pan_start_y
            self.pan_x += dx
            self.pan_y += dy
            self.pan_start_x = event.x
            self.pan_start_y = event.y
            self.display_image()

    def on_middle_release(self, event):
        self.is_panning = False

    def on_mouse_press(self, event):
        self.is_drawing = True
        self.start_x = self.canvas.canvasx(event.x)
        self.start_y = self.canvas.canvasy(event.y)
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(self.start_x, self.start_y, self.start_x, self.start_y, outline="red", width=2, tags="selection_rect")

    def on_mouse_drag(self, event):
        if self.is_drawing and self.rect_id:
            self.canvas.coords(self.rect_id, self.start_x, self.start_y, self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))

    def on_mouse_release(self, event):
        if self.is_drawing:
            self.is_drawing = False
            self.end_draw(event)

    def on_double_click(self, event):
        item = self.canvas.find_closest(event.x, event.y)[0]
        tags = self.canvas.gettags(item)
        if "saved_rect" in tags:
            if item in self.rect_canvas_ids:
                index = self.rect_canvas_ids.index(item)
                del self.rect_coords[index]
                del self.cropped_images[index]
                del self.rect_canvas_ids[index]
                self.canvas.delete(item)
                self.display_image()

    def on_canvas_resize(self, event):
        self.display_image()

    def display_image(self):
        if not self.original_image:
            return
        
        self.canvas.delete("selection_rect")
        self.canvas.delete("saved_rect")
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width < 2 or canvas_height < 2:
            return
        
        img_width, img_height = self.original_image.size
        ratio = min(canvas_width / img_width, canvas_height / img_height)
        display_width = int(img_width * min(1.0, ratio))
        display_height = int(img_height * min(1.0, ratio))
        
        self.resized_image = self.original_image.resize((display_width, display_height), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(self.resized_image)
        
        # Position with pan
        self.image_display_x = canvas_width / 2 + self.pan_x
        self.image_display_y = canvas_height / 2 + self.pan_y
        
        self.canvas.create_image(self.image_display_x, self.image_display_y, image=self.tk_image, anchor="center", tags="image")
        
        # Scale factor for coords
        self.scale_x = img_width / display_width
        self.scale_y = img_height / display_height

        # Redraw saved rectangles (adjusted for pan)
        self.rect_canvas_ids = []
        for rect in self.rect_coords:
            disp_x1 = self.image_display_x - display_width / 2 + (rect['x1'] / self.scale_x)
            disp_y1 = self.image_display_y - display_height / 2 + (rect['y1'] / self.scale_y)
            disp_x2 = self.image_display_x - display_width / 2 + (rect['x2'] / self.scale_x)
            disp_y2 = self.image_display_y - display_height / 2 + (rect['y2'] / self.scale_y)
            rect_id = self.canvas.create_rectangle(disp_x1, disp_y1, disp_x2, disp_y2, outline="red", width=2, tags="saved_rect")
            self.rect_canvas_ids.append(rect_id)

    def end_draw(self, event):
        if self.original_image is None or self.resized_image is None:
            return
        display_width, display_height = self.resized_image.size
        end_x = self.canvas.canvasx(event.x)
        end_y = self.canvas.canvasy(event.y)
        # Unscale to original coords
        orig_start_x = (self.start_x - self.image_display_x + display_width / 2) * self.scale_x
        orig_start_y = (self.start_y - self.image_display_y + display_height / 2) * self.scale_y
        orig_end_x = (end_x - self.image_display_x + display_width / 2) * self.scale_x
        orig_end_y = (end_y - self.image_display_y + display_height / 2) * self.scale_y
        
        self.x1 = int(min(orig_start_x, orig_end_x))
        self.y1 = int(min(orig_start_y, orig_end_y))
        self.x2 = int(max(orig_start_x, orig_end_x))
        self.y2 = int(max(orig_start_y, orig_end_y))
        
        img_w, img_h = self.original_image.size
        self.x1 = max(0, self.x1)
        self.y1 = max(0, self.y1)
        self.x2 = min(img_w, self.x2)
        self.y2 = min(img_h, self.y2)

        if self.x1 >= self.x2 or self.y1 >= self.y2:
            self.canvas.delete(self.rect_id)
            self.rect_id = None
            messagebox.showwarning("Invalid Selection", "Please draw a valid box on the image.")
            return
        if len(self.cropped_images) >= 5:
            messagebox.showwarning("Maximum Chips", "At most 5 query chips allowed.")
            self.canvas.delete(self.rect_id)
            self.rect_id = None
            return
        crop = self.original_image.crop((self.x1, self.y1, self.x2, self.y2))
        self.cropped_images.append(crop)
        self.rect_coords.append({'x1': self.x1, 'y1': self.y1, 'x2': self.x2, 'y2': self.y2})
        self.rect_id = None
        self.display_image()
    
    def perform_image_search_ui(self):
        """Handles the UI logic for an image-based search."""
        
        if not self.cropped_images:
            messagebox.showerror("Error", "Please load an image and draw at least one valid box or upload at least one query chip.")
            return
        if not self.faiss_index or not self.metadata or not self.model:
            messagebox.showerror("Error", "Required resources not loaded. Please process images and build the index.")
            return
        if not self.source_dir:
            messagebox.showerror("Error", "Source directory not selected.")
            return

        similar_results = find_similar_images(self.cropped_images, self.faiss_index, self.metadata, self.model, self.preprocess, self.source_dir)
        self.display_search_results(similar_results)

    def perform_text_search_ui(self):
        """Handles the UI logic for a text-based search."""
        query_text = self.text_search_entry.get().strip()
        if not query_text:
            messagebox.showerror("Error", "Please enter a text query in the search box.")
            return
        if not self.faiss_index or not self.metadata or not self.model:
            messagebox.showerror("Error", "Required resources not loaded. Please process images and build the index first.")
            return
        if not self.source_dir:
            messagebox.showerror("Error", "Source directory not selected.")
            return
        
        full_query = f"a satellite photo of {query_text}"
        text_tokens = open_clip.tokenize([full_query]).to(DEVICE)
        with torch.no_grad():
            text_embedding = self.model.encode_text(text_tokens)
            text_embedding /= text_embedding.norm(dim=-1, keepdim=True)
        query_embedding_np = text_embedding.cpu().numpy().astype('float32')

        top_k = 100
        distances, indices = self.faiss_index.search(query_embedding_np, top_k)
        
        similar_results = []
        for i, dist in zip(indices[0], distances[0]):
            if 0 <= i < len(self.metadata):
                meta = self.metadata[i]
                parent_image_name = meta['parent_image']
                chip_name = meta['chip_name']
                
                original_image_path = "Path not found"
                for ext in SUPPORTED_IMAGE_TYPES:
                    potential_path = Path(self.source_dir) / (parent_image_name + ext)
                    if potential_path.exists():
                        original_image_path = str(potential_path)
                        break
                
                similarity_score = 25 * (4 - dist)
                
                similar_results.append({
                    'parent_image_name': parent_image_name,
                    'parent_image_path': original_image_path,
                    'chip_name': chip_name,
                    'similarity_score': similarity_score
                })
        
        self.display_search_results(similar_results)

    def perform_hybrid_search_ui(self):
        """Handles the UI logic for a combined image and text search."""
        query_text = self.text_search_entry.get().strip()
        
        if not self.cropped_images:
            messagebox.showerror("Error", "Please draw at least one box on the image or upload at least one query chip for hybrid search.")
            return
        if not query_text:
            messagebox.showerror("Error", "Please enter text for hybrid search.")
            return
        if not self.faiss_index or not self.metadata or not self.model:
            messagebox.showerror("Error", "Required resources not loaded.")
            return
        if not self.source_dir:
            messagebox.showerror("Error", "Source directory not selected.")
            return

        full_query = f"a satellite photo of {query_text}"

        try:
            query_chip_dir = Path(self.output_dir) / 'query_chip'
            query_chip_dir.mkdir(exist_ok=True)
            first_crop = self.cropped_images[0]
            query_chip = cv2.cvtColor(np.array(first_crop), cv2.COLOR_RGB2BGR)
            query_chip_path = query_chip_dir / 'q_chip.jpg'
            cv2.imwrite(str(query_chip_path), query_chip)

            all_prepared = []
            for crop in self.cropped_images:
                all_prepared.extend(prepare_user_image(crop))
            if not all_prepared:
                messagebox.showerror("Error", "No valid prepared images from boxes.")
                return

            with torch.no_grad():
                batch = torch.stack([self.preprocess(img) for img in all_prepared]).to(DEVICE)
                image_embeddings = self.model.encode_image(batch)
                image_embeddings /= image_embeddings.norm(dim=-1, keepdim=True)
                avg_image_embedding = image_embeddings.mean(dim=0).unsqueeze(0)

            text_tokens = open_clip.tokenize([full_query]).to(DEVICE)
            with torch.no_grad():
                text_embedding = self.model.encode_text(text_tokens)
                text_embedding /= text_embedding.norm(dim=-1, keepdim=True)
            
            image_weight = self.weight_slider.get() / 100.0
            text_weight = 1.0 - image_weight
            
            hybrid_embedding = (avg_image_embedding * image_weight) + (text_embedding * text_weight)
            
            hybrid_embedding_np = hybrid_embedding.cpu().numpy()
            faiss.normalize_L2(hybrid_embedding_np)

            top_k = 100
            distances, indices = self.faiss_index.search(hybrid_embedding_np.astype('float32'), top_k)
            
            similar_results = []
            for i, dist in zip(indices[0], distances[0]):
                if 0 <= i < len(self.metadata):
                    meta = self.metadata[i]
                    parent_image_name = meta['parent_image']
                    chip_name = meta['chip_name']
                    
                    original_image_path = "Path not found"
                    for ext in SUPPORTED_IMAGE_TYPES:
                        potential_path = Path(self.source_dir) / (parent_image_name + ext)
                        if potential_path.exists():
                            original_image_path = str(potential_path)
                            break
                    
                    similarity_score = 25 * (4 - dist)
                    
                    similar_results.append({
                        'parent_image_name': parent_image_name,
                        'parent_image_path': original_image_path,
                        'chip_name': chip_name,
                        'similarity_score': similarity_score
                    })
            
            self.display_search_results(similar_results)

        except Exception as e:
            messagebox.showerror("Search Error", f"An error occurred during the hybrid search: {e}")

    def display_search_results(self, similar_results):
        """Clears old results and displays the new ones in the scrollable frame."""
        if not self.output_dir:
            messagebox.showerror("Error", "Output directory not selected.")
            return
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
            
        FOLDER_SAVE_RESULTS = Path(self.output_dir) / 'search_results'
        FOLDER_SAVE_RESULTS.mkdir(exist_ok=True)
        FOLDER_CHIPS = Path(self.output_dir) / 'folder_chips'
            
        if similar_results:
            top_results = sorted(similar_results, key=lambda x: x['similarity_score'], reverse=True)[:100]

            print("Saving top 50 chip results...")
            for result in top_results:
                parent_name = result['parent_image_name']
                similarity_score = f"{result['similarity_score']:.2f}"
                chip_name_pt = result['chip_name']
                chip_name_jpg = Path(chip_name_pt).stem + '.jpg'
                
                display_text = f"Chip: {chip_name_jpg} | Score: {similarity_score} | Source: {parent_name}"
                Label(self.scrollable_frame, text=display_text, font=("Arial", 10), justify=LEFT, anchor="w").pack(fill=X, padx=15, pady=2)
                
                source_chip_path = FOLDER_CHIPS / parent_name / chip_name_jpg
                destination_path = FOLDER_SAVE_RESULTS / chip_name_jpg
                
                try:
                    if source_chip_path.exists():
                        shutil.copy(source_chip_path, destination_path)
                    else:
                        print(f"Warning: Source chip not found at {source_chip_path}. Skipping save.")
                except Exception as e:
                    print(f"Error saving file {source_chip_path}: {e}")

            print("Saving complete.")
            messagebox.showinfo("Success", f"Search complete. Top chip images have been saved to {FOLDER_SAVE_RESULTS}")
        else:
            Label(self.scrollable_frame, text="No similar images found.", font=("Arial", 12, "italic")).pack(padx=5, pady=20)

if __name__ == '__main__':
    root = Tk()
    app = ImageSearchApp(root)
    root.mainloop()