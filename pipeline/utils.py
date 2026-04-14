import pandas as pd
from datetime import datetime

def log_interaction(user_id, item_id, action):
    log = {
        "user_id": user_id,
        "item_id": item_id,
        "action": action,
        "timestamp": datetime.now()
    }

    try:
        df = pd.read_csv("logs/user_logs.csv")
        df = pd.concat([df, pd.DataFrame([log])])
    except:
        df = pd.DataFrame([log])

    df.to_csv("logs/user_logs.csv", index=False)