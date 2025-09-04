import gradio as gr
import pickle
import numpy as np

# Load trained model
with open("../model/linear_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_performance(age, medu, fedu, traveltime, studytime):
    features = np.array([[age, medu, fedu, traveltime, studytime]])
    prediction = model.predict(features)
    return float(prediction[0])

with gr.Blocks() as demo:
    gr.Markdown("<h1 style='text-align:center;'>Student Performance Prediction</h1>")

    with gr.Row():
        with gr.Column():
            age = gr.Number(label="Age", value=18)
            medu = gr.Number(label="Mother Education (Medu)", value=2)
            fedu = gr.Number(label="Father Education (Fedu)", value=2)
            traveltime = gr.Number(label="Travel time", value=1)
            studytime = gr.Number(label="Study time", value=2)
        with gr.Column():
            output = gr.Number(label="Predicted Score")
            flag = gr.Button("Predict")

    flag.click(
        predict_performance, 
        inputs=[age, medu, fedu, traveltime, studytime],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch()
