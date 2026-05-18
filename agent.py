import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPEN_API_KEY"))

SYSTEM = "You are a helpful assistant. Keep answers short and clear."

def chat():
    messages = [{"role": "system", "content": SYSTEM}]
    print("Simple agent. Type 'exit' to quit.\n")
    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": user})
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=50,
            temperature=0.5
        )
        text = resp.choices[0].message.content
        print(f"\nAgent: {text}\n")
        messages.append({"role": "assistant", "content": text})

if __name__ == "__main__":
    if not os.getenv("OPEN_API_KEY"):
        raise SystemExit("Missing OPEN_API_KEY in .env")
    chat()