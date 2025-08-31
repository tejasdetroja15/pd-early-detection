import pandas as pd
import numpy as np
import glob
import os

def extract_features_from_file(file_path):
    # Load semicolon-separated data
    df = pd.read_csv(file_path, sep=';', header=None)
    df.columns = ["x", "y", "pen_status", "time_index", "pressure", "timestamp", "tilt"]
    
    # Basic statistics
    x_mean, y_mean = df['x'].mean(), df['y'].mean()
    x_std, y_std = df['x'].std(), df['y'].std()
    
    # Path length
    dx = df['x'].diff().fillna(0)
    dy = df['y'].diff().fillna(0)
    path_length = np.sum(np.sqrt(dx**2 + dy**2))
    
    # Velocity
    velocity = np.sqrt(dx**2 + dy**2)
    vel_mean, vel_std = velocity.mean(), velocity.std()
    
    # Pressure
    pres_mean, pres_std = df['pressure'].mean(), df['pressure'].std()
    
    # Pen lifts
    pen_lifts = np.sum(df['pen_status'].diff().fillna(0).abs())
    
    return [x_mean, y_mean, x_std, y_std, path_length, vel_mean, vel_std, pres_mean, pres_std, pen_lifts]

# Loop over all files
base_path = "data/parkinsons_spiral/dynamic/spiral_images/"
all_features = []
all_labels = []

for group, label in [("H",0), ("C",0), ("P",1)]:
    folder = os.path.join(base_path, group)
    for file in glob.glob(f"{folder}/*.txt"):
        features = extract_features_from_file(file)
        all_features.append(features)
        all_labels.append(label)

# Create DataFrame
columns = ["x_mean","y_mean","x_std","y_std","path_length","vel_mean","vel_std","pres_mean","pres_std","pen_lifts"]
df_features = pd.DataFrame(all_features, columns=columns)
df_features['label'] = all_labels

# Save CSV
df_features.to_csv("data/parkinsons_spiral/dynamic_spiral_features.csv", index=False)
print("Feature extraction done, saved to dynamic_spiral_features.csv")
