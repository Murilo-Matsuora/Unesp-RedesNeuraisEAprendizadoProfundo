import numpy as np
import os
import glob

COMPARISON_DIR = 'saida'
OUTPUT_FILE = 'distancias_ordenadas.txt'

def calculate_euclidean_distance(vector_a, vector_b):
    try:
        if vector_a.shape != vector_b.shape:
            a_flat = vector_a.flatten()
            b_flat = vector_b.flatten()

            if a_flat.shape != b_flat.shape:
                print("Error: Vectors must have the same dimension after flattening.")
                return np.nan

        distance = np.linalg.norm(vector_a - vector_b)
        return distance

    except Exception as e:
        print(f"An error occurred during calculation: {e}")
        return np.nan
    
my_image_latent = np.load("./my_image.npy")
print(f"Reference Vector Shape: {my_image_latent.shape}\n")
print(f"Loading comparison vectors from directory: '{COMPARISON_DIR}'\n")

# Load the comparison latents
npy_files = glob.glob(os.path.join(COMPARISON_DIR, '*.npy'))
if not npy_files:
    print(f"WARNING: No .npy files found in the '{COMPARISON_DIR}' directory. Please ensure the 'saida' folder exists and contains .npy files.")

# Variable to store smallest distance
all_distances = []

# Calculates Euclidian distance of my_image_latent to all other latents
print("--- Calculating Euclidean Distances ---")
for file_path in npy_files:
    try:
        comparison_vector = np.load(file_path)

        distance = calculate_euclidean_distance(my_image_latent, comparison_vector)

        file_name = os.path.basename(file_path)        
        # print(f"Distance to {file_name:<20}: {distance:.4f}")

        all_distances.append((distance, file_name))

    except Exception as e:
        print(f"Failed to process file {file_path}: {e}")

print("---------------------------------------")

all_distances.sort(key=lambda x: x[0])

if all_distances:
    try:
        # Open the output file for writing
        with open(OUTPUT_FILE, 'w') as f:
            f.write("--- Results Sorted by Closest Distance (Ascending) ---\n")
            f.write("Filename             | Distance         | Sample\n")
            f.write("---------------------|------------------|------------------\n")

            for distance, file_name in all_distances:
                # Write each result to the file
                f.write(f"{file_name[-5]} {' '*18} | {distance:.4f} {' '*8} | {file_name[6:-11]}\n")
            
            f.write("------------------------------------------------------\n")

        print(f"\nSUCCESS: All sorted distances have been saved to '{OUTPUT_FILE}'.")
        
    except Exception as e:
        print(f"\nERROR: Could not write results to file '{OUTPUT_FILE}'. Error: {e}")
else:
    print("No comparison files were processed, so no output file was created.")


