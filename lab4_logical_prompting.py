"""
LAB 4: Logical Reasoning & Structured Prompting
Patterns: Chain-of-Thought, Tabular, Fill-in-the-Blank, RGC, Zero-Shot, One-Shot, Few-Shot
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

# ----------------- LAB 4 PATTERNS -----------------
def chain_of_thought_prompt(user_input=None):
    question = user_input or "Why is data preprocessing important in machine learning?"
    prompt = f"{ROOT_PROMPT}\n\nQuestion:\n{question}\nProvide step-by-step reasoning."
    return run_prompt(prompt)

def tabular_prompt(user_input=None):
    topic = user_input or "Supervised vs Unsupervised Learning"
    prompt = f"{ROOT_PROMPT}\n\nExplain {topic} in a markdown table with columns: Type | Description | Example"
    return run_prompt(prompt)

def fill_blank_prompt(user_input=None):
    template = user_input or "Machine learning models require ______ data for training and ______ data for evaluation."
    prompt = f"{ROOT_PROMPT}\n\nFill in the blanks:\n{template}"
    return run_prompt(prompt)

def zero_shot_prompt(user_input=None):
    question = user_input or "Explain what cloud computing is."
    return run_prompt(question)

def one_shot_prompt(user_input=None):
    question = user_input or "What is Machine Learning?"
    prompt = f"""
Q: What is Artificial Intelligence?
A: Artificial Intelligence is the simulation of human intelligence by machines.

Q: {question}
"""
    return run_prompt(prompt)

def few_shot_prompt(user_input=None):
    question = user_input or "What is JavaScript?"
    prompt = f"""
Q: What is HTML?
A: A markup language used to structure web pages.

Q: What is CSS?
A: A styling language used to design web pages.

Q: {question}
"""
    return run_prompt(prompt)

def rgc_prompt(user_input=None):
    topic = user_input or "Recursion"
    prompt = f"""
Role:
You are a Computer Science instructor.

Goal:
Explain the concept of {topic}.

Constraints:
- Be concise
- Provide step-by-step explanation
- Give an example
"""
    return run_prompt(prompt)

# ----------------- MAIN EXECUTION -----------------
def main():
    interactive = input("Do you want interactive mode? (y/n): ").strip().lower() == "y"

    patterns = [
        ("Chain-of-Thought", chain_of_thought_prompt),
        ("Tabular Format", tabular_prompt),
        ("Fill in the Blank", fill_blank_prompt),
        ("Zero-Shot", zero_shot_prompt),
        ("One-Shot", one_shot_prompt),
        ("Few-Shot", few_shot_prompt),
        ("RGC Prompt", rgc_prompt)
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