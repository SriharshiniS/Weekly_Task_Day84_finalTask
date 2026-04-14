import pandas as pd
import numpy as np

def load_data(path):
    return pd.read_csv(path)

def encode(df):
    user_map = {id:i for i,id in enumerate(df["user_id"].unique())}
    item_map = {id:i for i,id in enumerate(df["item_id"].unique())}

    df["user"] = df["user_id"].map(user_map)
    df["item"] = df["item_id"].map(item_map)

    return df, user_map, item_map

def create_matrix(df, num_users, num_items):
    R = np.zeros((num_users, num_items))
    for _, row in df.iterrows():
        R[int(row["user"]), int(row["item"])] = row["rating"]
    return R