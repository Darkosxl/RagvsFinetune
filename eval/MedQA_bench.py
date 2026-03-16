import numpy as np
import pandas as pd

def pull_questions(file_path, num_questions=None):    
    jsonObj = pd.read_json(path_or_buf=file_path, lines=True)
    questions = jsonObj["question"].tolist()
    answers = jsonObj["answer"].tolist()
    if num_questions is not None:
        questions = questions[:num_questions]
        answers = answers[:num_questions]
    return questions, answers
