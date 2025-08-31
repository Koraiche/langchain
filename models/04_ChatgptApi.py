from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI



llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.2,
    max_completion_tokens=1000,
    verbose=True
)
response = llm.invoke("hello how are you ?")
print(response)

response = llm.batch(["hello how are you ?", "write a poem"])
print(response)

response = llm.stream("write a poem about ai")
for chunk in response:
    print(chunk.content, end="", flush=True)