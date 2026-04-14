def assign_group(user_id):
    return "A" if user_id % 2 == 0 else "B"

def compare_models(score_a, score_b):
    return "A better" if score_a < score_b else "B better"