from dotenv import load_dotenv
import torch
load_dotenv()
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


#Instanciate model
# Load a free local model
llm = HuggingFacePipeline.from_model_id(
    model_id="distilgpt2",
    task="text-generation",
    model_kwargs={"max_length": 50, "temperature": 0.7}
)


############# EXAMPLE 1 
# Prompt Template
prompt = ChatPromptTemplate.from_template("tell me a joke about a {subject}")

# Create an LLM chain
chain = prompt | llm

# Use the model
response = chain.invoke({"subject": "dog"}) 
print(response)


############# EXAMPLE 2
# Prompt Messages
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an AI chef. Create a unique recipe based on the following main ingredients"),
        ("human", "{input}")
    ]
)

# Create an LLM chain
chain = prompt | llm

# Use the model
response = chain.invoke({"input": "tomatoes, lettuce, paprika, onion"}) 
print(response)

############# EXAMPLE 3
# Prompt Messages
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Generate a list of 10 synonyms for the following word. don't put it in a new sentence, give me a single word that is the synonym. Return the results as a comma separated list."),
        ("human", "{input}")
    ]
)

# Create an LLM chain
chain = prompt | llm

# Use the model
response = chain.invoke({"input": "happy"}) 
print(response)