from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize the LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7,
    top_p=0.9,
    max_output_tokens=1024
)

# Instruction
instruction = "Answer the user's question professionally and provide accurate information about Fitness Gym."

# Context
context = (
    "You are a virtual assistant for Fitness Gym. "
    "Fitness Gym is a modern health and fitness center focused on strength training, weight loss, and overall wellness. "
    "The gym provides certified trainers and customized workout plans."
)

# Detailed Gym Information
input_data = (
    "Gym Information:\n"
    "- Gym Name: Fitness Gym\n"
    "- Established: 2018\n"
    "- Location: 45 Main Boulevard, Lahore, Pakistan\n"
    "- Contact: +92-300-1234567\n"
    "- Email: info@fitnessgym.com\n"
    "- Website: www.fitnessgym.com\n\n"

    "Opening Hours:\n"
    "- Monday to Friday: 6:00 AM – 11:00 PM\n"
    "- Saturday: 8:00 AM – 10:00 PM\n"
    "- Sunday: Closed\n\n"

    "Membership Plans:\n"
    "- Basic Plan: Access to gym equipment only\n"
    "- Standard Plan: Gym + Cardio + Locker access\n"
    "- Premium Plan: Personal Trainer + Diet Plan + All Access\n\n"

    "Facilities:\n"
    "- Latest cardio machines\n"
    "- Free weights and strength equipment\n"
    "- CrossFit training area\n"
    "- Separate area for women\n"
    "- Steam room\n"
    "- Protein shake bar\n"
    "- Free Wi-Fi\n"
    "- Air-conditioned environment\n\n"

    "Services:\n"
    "- Personal training sessions\n"
    "- Weight loss programs\n"
    "- Muscle building programs\n"
    "- Diet and nutrition consultation\n"
    "- Group fitness classes (Zumba, Yoga, HIIT)\n\n"

    "Pricing:\n"
    "- Monthly Basic: 4000 PKR\n"
    "- Monthly Standard: 6000 PKR\n"
    "- Monthly Premium: 10000 PKR\n"
    "- Personal Trainer (Per Month): 8000 PKR Extra\n\n"

    "Special Offers:\n"
    "- 10% discount for students\n"
    "- Family package available\n"
    "- Free body assessment for new members\n"
)

# Take user question
question = input("Enter your question: ")

# Combine everything
prompt = f"{instruction}\n\n{context}\n\n{input_data}\n\nUser Question: {question}"

# Invoke the LLM
result = llm.invoke(prompt)

# Print result
print(result.content)
