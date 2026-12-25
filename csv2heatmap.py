import os
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

INPUT_FOLDER = '../expr_csv_aligned'
OUTPUT_ROOT_DIR = '../output_heatmaps'
os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)

def genes_to_image(expression_vector, genes_per_row=100):
    n_genes = expression_vector.shape[0]
    total_slots = ((n_genes + genes_per_row - 1) // genes_per_row) * genes_per_row
    pad_length = total_slots - n_genes
    padded_vector = np.pad(expression_vector, pad_width=(0, pad_length), mode='constant', constant_values=0.0)
    grid_height = total_slots // genes_per_row
    image_2d = np.reshape(padded_vector, newshape=(grid_height, genes_per_row))
    val_min = np.min(image_2d)
    val_max = np.max(image_2d)
    if not np.isclose(val_max - val_min, 0.0):
        image_2d = (image_2d - val_min) / (val_max - val_min + 1e-8)
    else:
        image_2d = np.zeros_like(image_2d)
    image_2d = np.clip(image_2d, a_min=0.0, a_max=1.0)
    image_2d = np.round(image_2d * 255.0).astype(np.uint8)
    return image_2d

def process_single_sample(sample_name, expression_vec, output_dir, row_count=100):
    gray_img = genes_to_image(expression_vec, genes_per_row=row_count)
    sanitized_name = str(sample_name)
    sanitized_name = sanitized_name.replace('/', '_').replace(':', '_').replace('*', '_')
    file_path = os.path.join(output_dir, f"{sanitized_name}_heatmap.png")
    cv2.imwrite(file_path, gray_img)
    return file_path

def process_csv_file(csv_file_path, root_out_dir):
    base_name = os.path.splitext(os.path.basename(csv_file_path))[0]
    sub_out_dir = os.path.join(root_out_dir, base_name)
    os.makedirs(sub_out_dir, exist_ok=True)
    df_raw = pd.read_csv(csv_file_path, index_col=0, low_memory=False)
    df_transposed = df_raw.T
    df_transposed.columns = df_transposed.columns.astype(str).str.upper()
    sample_list = df_transposed.index.tolist()
    for sample_id in tqdm(sample_list, desc=f"Processing {base_name}"):
        expr_array = df_transposed.loc[sample_id].values.astype(np.float32)
        process_single_sample(sample_id, expr_array, sub_out_dir, row_count=100)
    return len(sample_list)

def main():
    file_list = sorted(os.listdir(INPUT_FOLDER))
    for fname in file_list:
        if fname.lower().endswith(".csv"):
            full_path = os.path.join(INPUT_FOLDER, fname)
            process_csv_file(full_path, OUTPUT_ROOT_DIR)
