# Using the Smartest Local LLMs with LangChain
# pip install langchain transformers torch accelerate

from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
import torch

# Check if you have GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


print("Loading Phi-3.5 Mini...")
try:
    phi_llm = HuggingFacePipeline.from_model_id(
        model_id="microsoft/Phi-3.5-mini-instruct",
        task="text-generation",
        device=0 if device == "cuda" else -1,
        model_kwargs={
            "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
            "temperature": 0.7,
            "do_sample": True
        }
    )
    
    phi_prompt = PromptTemplate(
        input_variables=["question"],
        template="<|user|>\n{question}<|end|>\n<|assistant|>\n"
    )
    
    phi_chain = phi_prompt | phi_llm
    response = phi_chain.invoke({"question": "Write a Python function to calculate fibonacci numbers"})
    print(f"Phi-3.5 Mini Response:\n{response}\n")
    
except Exception as e:
    print(f"Couldn't load Phi-3.5: {e}")

print("="*60)



# Hardware recommendations
print("\n" + "="*60)
print("HARDWARE RECOMMENDATIONS:")
print("• 8GB RAM: Use Phi-3.5 Mini or DialoGPT")
print("• 16GB RAM: Use Llama 3.1 8B or Gemma 2 9B") 
print("• 32GB+ RAM: Use Llama 3.1 70B or Mixtral 8x7B")
print("• GPU (8GB+): Significantly faster inference")
print("• CPU only: Stick to smaller models (< 7B parameters)")