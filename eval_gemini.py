
import os
import time
import pandas as pd
import google.generativeai as genai

GEMINI_API_KEY = "AIzaSyBwmWS_HauE5ToD56_uN6tZFzvM4zJ6IrE"

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.0-flash") 


def evaluate_response(question, model_answer, ground_truth=None):
    if ground_truth:
        prompt = f"""
Hãy đánh giá câu trả lời của mô hình AI.
Câu hỏi: {question}
Câu trả lời mô hình: {model_answer}
Đáp án đúng: {ground_truth}

Trả lời đúng: trả về "1"
Trả lời sai: trả về "0"
Chỉ trả về duy nhất 1 số 0 hoặc 1.
"""
    else:
        prompt = f"""
Hãy đánh giá câu trả lời của mô hình AI.
Câu hỏi: {question}
Câu trả lời mô hình: {model_answer}

Nếu câu trả lời chính xác và hợp lý, trả về "1".
Nếu không, trả về "0".
Chỉ trả về duy nhất 1 số 0 hoặc 1.
"""
    response = model.generate_content(prompt)
    text = response.text.strip()
    return 1 if text.startswith("1") else 0


def evaluate_file(input_csv, output_csv="evaluation_results.csv", delay=1.0):
    
    df = pd.read_csv(input_csv)
    if "question" not in df.columns or "model_answer" not in df.columns:
        raise ValueError("File CSV phải có cột 'question' và 'model_answer'.")

    
    ground_truths = df["ground_truth"] if "ground_truth" in df.columns else [None] * len(df)

    scores = []
    for i, row in df.iterrows():
        q = str(row["question"])
        a = str(row["model_answer"])
        g = str(ground_truths[i]) if ground_truths[i] is not None else None
        print(f"Đánh giá {i+1}/{len(df)} ...")
        score = evaluate_response(q, a, g)
        scores.append(score)
        time.sleep(delay) 
    
    df["score"] = scores
    accuracy = df["score"].mean() if len(df) > 0 else 0.0
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"\nĐộ chính xác trung bình: {accuracy:.2%}")
    print(f"Kết quả lưu tại: {output_csv}")
    return accuracy


if __name__ == "__main__":
    accuracy = evaluate_file("model_outputs.csv")
