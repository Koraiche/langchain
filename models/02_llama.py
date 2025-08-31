# Using the Smartest Local LLMs with LangChain
# pip install langchain transformers torch accelerate

from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
import torch

# Check if you have GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Option 1: Llama 3.1 8B (Best balance of intelligence and size)
print("Loading Llama 3.1 8B...")
try:
    llama_llm = HuggingFacePipeline.from_model_id(
        model_id="meta-llama/Llama-3.1-8B-Instruct",  # Requires HF login
        task="text-generation",
        device=0 if device == "cuda" else -1,
        model_kwargs={
            "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
            "temperature": 0.7,
            "max_new_tokens": 200,
            "do_sample": True
        }
    )
    
    prompt = PromptTemplate(
        input_variables=["question"],
        template="<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    )
    
    chain = prompt | llama_llm
    response = chain.invoke({"question": "Explain quantum computing in simple terms"})
    print(f"Llama 3.1 8B Response:\n{response}\n")
    
except Exception as e:
    print(f"Couldn't load Llama 3.1: {e}")

# Hardware recommendations
print("\n" + "="*60)
print("HARDWARE RECOMMENDATIONS:")
print("• 8GB RAM: Use Phi-3.5 Mini or DialoGPT")
print("• 16GB RAM: Use Llama 3.1 8B or Gemma 2 9B") 
print("• 32GB+ RAM: Use Llama 3.1 70B or Mixtral 8x7B")
print("• GPU (8GB+): Significantly faster inference")
print("• CPU only: Stick to smaller models (< 7B parameters)")