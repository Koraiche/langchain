from dotenv import load_dotenv
import torch
load_dotenv()
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, CommaSeparatedListOutputParser, JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


#Instanciate model
# Load a free local model
llm = HuggingFacePipeline.from_model_id(
    model_id="distilgpt2",
    task="text-generation",
    model_kwargs={"max_length": 50, "temperature": 0.7}
)

def call_string_output_parser(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Generate a list of 10 synonyms for the following word. don't put it in a new sentence, give me a single word that is the synonym. do not give me the same word 10 times and Return the results as a comma separated list."),
            ("human", "{input}")
        ]
    )
    parser = StrOutputParser()

    # Create an LLM chain
    chain = prompt | llm | parser

    # Use the model
    return chain.invoke({"input": "happy"}) 

def call_list_output_parser(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Generate a list of 10 synonyms for the following word. don't put it in a new sentence, give me a single word that is the synonym. do not give me the same word 10 times and Return the results as a comma separated list."),
            ("human", "{input}")
        ]
    )
    parser = CommaSeparatedListOutputParser()

    # Create an LLM chain
    chain = prompt | llm | parser

    # Use the model
    return chain.invoke({"input": "angry"}) 

def call_json_output_parser1(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Extract information from the following phrase.\nFormatting instructions: {format_instructions}"),
            ("human", "{phrase}")
        ]
    )
    class Person(BaseModel):
        name: str = Field(description="the name of the person")
        age: int = Field(description="the age of the person")

    parser = JsonOutputParser(pydantic_object=Person)

    # Create an LLM chain
    chain = prompt | llm | parser

    # Use the model
    return chain.invoke({"phrase": "Max is 30 years old", "format_instructions": parser.get_format_instructions()}) 

def call_json_output_parser2(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Extract information from the following phrase.\nFormatting instructions: {format_instructions}"),
            ("human", "{phrase}")
        ]
    )
    class Recipe(BaseModel):
        recipe: str = Field(description="the name of the recipe")
        ingredients: list = Field(description="ingredients")

    parser = JsonOutputParser(pydantic_object=Recipe)

    # Create an LLM chain
    chain = prompt | llm | parser

    # Use the model
    return chain.invoke({
        "phrase": "The ingredients of a Margherita pizza are tomatoes, onions, cheese, basil... ", 
        "format_instructions": parser.get_format_instructions()
    }) 
print("#################################################")
print(call_string_output_parser(llm))
print("#################################################")
print(call_list_output_parser(llm))
print("#################################################")
print(call_json_output_parser1(llm))
print("#################################################")
print(call_json_output_parser2(llm))