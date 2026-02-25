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
instruction = "Answer the user's question politely and provide accurate hotel information."

# Context about the hotel
context = (
    "You are a virtual assistant for Sunshine Hotel. "
    "The hotel provides luxury rooms including a swimming pool, "
    "free Wi-Fi, a fitness center, and 24/7 room service."
)

# Additional hotel details
input_data = (
    "Additional Information:\n"
    "- Check-in time: 2:00 PM\n"
    "- Check-out time: 11:00 AM\n"
    "- Address: 123 Beachside Lane, Miami, FL\n"
    "- Contact: +1-800-555-6789\n"
)

# Take user question
question = input("Enter your question: ")

# Combine everything into one prompt
prompt = f"{instruction}\n\n{context}\n\n{input_data}\n\nUser Question: {question}"

# Invoke the LLM
result = llm.invoke(prompt)

# Print result
print(result.content)
