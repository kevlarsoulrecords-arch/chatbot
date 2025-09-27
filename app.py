from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)
CORS(app)  # allow browser calls from your index.html

# ---- model setup ----
MODEL_NAME = "facebook/blenderbot-400M-distill"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# keep a small rolling history (input, response, input, response, ...)
conversation_history: list[str] = []
MAX_HISTORY_PAIRS = 6  # at most 6 exchanges (12 strings)

@app.route("/")
def home():
    # simple health/landing page
    return "Chatbot backend is running. POST to /chatbot with {'prompt': '...'}"

@app.route("/ui")
def ui():
    # serve the front-end file from the same folder
    here = os.path.dirname(os.path.abspath(__file__))
    return send_from_directory(here, "index.html")

@app.route("/chatbot", methods=["POST"])
def handle_prompt():
    # 1) parse JSON safely
    data = request.get_json(silent=True) or {}
    input_text = (data.get("prompt") or "").strip()
    if not input_text:
        return jsonify({"error": "Missing 'prompt'"}), 400

    # 2) build history string
    history_string = "\n".join(conversation_history)

    # 3) tokenize + generate (robust: padding/truncation)
    try:
        with torch.no_grad():
            inputs = tokenizer(
                history_string,
                input_text,             # pass as a pair so the model sees history + new input
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    except Exception as e:
        return jsonify({"error": f"inference failed: {type(e).__name__}: {e}"}), 500

    # 4) update rolling history (cap length)
    conversation_history.append(input_text)
    conversation_history.append(response)
    if len(conversation_history) > MAX_HISTORY_PAIRS * 2:
        conversation_history[:] = conversation_history[-MAX_HISTORY_PAIRS * 2 :]

    # 5) return a proper Flask response
    return jsonify({"response": response})

if __name__ == "__main__":
    # start the dev server (Skills Network: expose port 5000 and open via “Launch Application”)
    app.run(host="0.0.0.0", port=5000)
