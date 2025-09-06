from dotenv import load_dotenv
import torch
load_dotenv()
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

docA = Document(
    page_content="Langchain Expression Language, or LCEL is a declarative way to easily compose chains together."
)

#Instanciate model
# Load a free local model
llm = HuggingFacePipeline.from_model_id(
    model_id="distilgpt2",
    task="text-generation",
    model_kwargs={"max_length": 50, "temperature": 0.4}
)


############# EXAMPLE 1 
# Prompt Template
prompt = ChatPromptTemplate.from_template("""
        Answer the user's question: 
        Context: {context}
        Question: {input}
        """)

# Create an LLM chain
chain = prompt | llm

# Use the model
response = chain.invoke({"input": "What is LCEL?", "context":[docA]}) 
print(response)
