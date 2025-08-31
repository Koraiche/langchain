# Using the Smartest Local LLMs with LangChain
# pip install langchain transformers torch accelerate

from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
import torch

# Check if you have GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


# Option 3: Fallback - Smaller but accessible models
print("Loading fallback model...")
try:
    # Use a smaller model that works without special access
    fallback_llm = HuggingFacePipeline.from_model_id(
        model_id="microsoft/DialoGPT-large",
        task="text-generation",
        model_kwargs={
            "temperature": 0.7,
            "max_length": 100,
            "pad_token_id": 50256
        }
    )
    
    simple_prompt = PromptTemplate(
        input_variables=["input"],
        template="{input}"
    )
    
    simple_chain = simple_prompt | fallback_llm
    response = simple_chain.invoke({"input": "What is machine learning?"})
    print(f"Fallback Model Response:\n{response}")
    
except Exception as e:
    print(f"Error with fallback: {e}")

# Hardware recommendations
print("\n" + "="*60)
print("HARDWARE RECOMMENDATIONS:")
print("• 8GB RAM: Use Phi-3.5 Mini or DialoGPT")
print("• 16GB RAM: Use Llama 3.1 8B or Gemma 2 9B") 
print("• 32GB+ RAM: Use Llama 3.1 70B or Mixtral 8x7B")
print("• GPU (8GB+): Significantly faster inference")
print("• CPU only: Stick to smaller models (< 7B parameters)")