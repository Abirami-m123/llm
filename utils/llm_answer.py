# utils/llm_answer.py

import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.groq.com/openai/v1"  # This makes it talk to Groq, not OpenAI!
)

def get_answer_from_groq(question: str, context: str) -> str:
    try:
        system_prompt = (
            "You are an insurance policy assistant. Based on the provided policy document text, "
            "answer the user’s question. Be accurate and brief. If the answer isn't found, say 'Not available in policy.'"
        )

        user_prompt = f"""
Context:
\"\"\"
{context}
\"\"\"

Question: {question}
Answer:
"""

        response = client.chat.completions.create(
            model="mixtral-8x7b-32768",  # Supported model on Groq
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print("LLM error:", e)
        return f"Error generating answer: {str(e)}"
