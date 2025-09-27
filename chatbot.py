from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Choose the model (swap to "facebook/blenderbot_small-90M" if RAM is tight)
MODEL_NAME = "facebook/blenderbot-400M-distill"

# Load tokenizer + model (first run may download weights)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Rolling conversation history: [user_1, bot_1, user_2, bot_2, ...]
conversation_history: list[str] = []

def chat_turn(input_text: str) -> str:
    """Generate a reply using prior history + current input."""
    # Step 5.2: encode conversation history as a single string
    history_string = "\n".join(conversation_history)

    # Step 5.4: tokenize (history + current input)
    inputs = tokenizer.encode_plus(history_string, input_text, return_tensors="pt")

    # Step 5.5: generate output (sampling for more natural replies)
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
    )

    # Step 5.6: decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Step 5.7: update history
    conversation_history.append(input_text)
    conversation_history.append(response)

    # --- Upgrade #1: cap history so it doesn't grow forever (keep last 6 turns) ---
    if len(conversation_history) > 12:
        conversation_history[:] = conversation_history[-12:]

    # Optional debug: show running history
    # print("HIST:", conversation_history)

    return response


def save_transcript(path: str = "chat_transcript.txt") -> None:
    """Write the conversation to a simple text file."""
    with open(path, "w") as f:
        for i in range(0, len(conversation_history), 2):
            user = conversation_history[i]
            bot = conversation_history[i + 1] if i + 1 < len(conversation_history) else ""
            f.write(f"You: {user}\nBot: {bot}\n")
    print(f"Saved transcript to {path}")


if __name__ == "__main__":
    print("BlenderBot chat with history (type 'quit' to exit)")
    try:
        while True:
            user = input("You: ").strip()
            if user.lower() in {"quit", "exit"}:
                break
            bot = chat_turn(user)
            print("Bot:", bot)
    except KeyboardInterrupt:
        pass
    finally:
        # --- Upgrade #3: persist the dialogue when you finish ---
        save_transcript()
