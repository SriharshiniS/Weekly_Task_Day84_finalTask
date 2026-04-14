import pandas as pd

def simulate_stream(df, new_row):
    new_df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    return new_df