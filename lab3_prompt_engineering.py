"""
LAB 3: Prompt Engineering Patterns & Personalization
Patterns: Persona, Cognitive Verifier, Question Refinement, Provide Information & Ask Questions, Root Prompt
"""

import os
from groq import Groq

# ----------------- API SETUP -----------------
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not set")

client = Groq(api_key=api_key)
MODEL = "llama-3.1-8b-instant"

ROOT_PROMPT = """
You are an academic AI assistant.
Follow instructions strictly.
Do not hallucinate.
Provide clear and structured responses.
"""

# ----------------- GROQ CALL FUNCTION -----------------
def run_prompt(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=300
    )
    return response.choices[0].message.content

# ----------------- LAB 3 PATTERNS -----------------
def persona_prompt(user_input=None):
    topic = user_input or "blockchain"
    prompt = f"{ROOT_PROMPT}\n\nPersona:\nYou are a Computer Science professor.\n\nTask:\nExplain {topic} in simple terms."
    return run_prompt(prompt)

def cognitive_verifier_prompt(user_input=None):
    question = user_input or "What is Machine Learning?"
    prompt = f"{ROOT_PROMPT}\n\nQuestion:\n{question}\n\nAfter answering, verify:\n- Is the answer correct?\n- Are there assumptions?\n- Revise if needed."
    return run_prompt(prompt)

def question_refinement_prompt(user_input=None):
    question = user_input or "What is AI and how does it work in real life?"
    prompt = f"{ROOT_PROMPT}\n\nRefine the following question to be clearer:\n\"{question}\""
    return run_prompt(prompt)

def info_and_question_prompt(user_input=None):
    info = user_input or "Blockchain is a distributed ledger technology."
    prompt = f"{ROOT_PROMPT}\n\nInformation:\n{info}\nAsk two relevant follow-up questions."
    return run_prompt(prompt)

# ----------------- MAIN EXECUTION -----------------
def main():
    interactive = input("Do you want interactive mode? (y/n): ").strip().lower() == "y"

    patterns = [
        ("Persona Prompt", persona_prompt),
        ("Cognitive Verifier", cognitive_verifier_prompt),
        ("Question Refinement", question_refinement_prompt),
        ("Info + Questions", info_and_question_prompt)
    ]

    for name, func in patterns:
        print(f"\n--- {name} ---")
        if interactive:
            user_input = input(f"Enter input for {name} (or leave blank for default): ").strip()
            result = func(user_input if user_input else None)
        else:
            result = func()
        print(result)

if __name__ == "__main__":
    main()