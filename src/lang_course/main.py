from dotenv import load_dotenv
import langchain_core
from importlib.metadata import version

load_dotenv()

from langchain_groq import ChatGroq

def main():
    core_version = version("langchain-core")
    lg_version = version("langgraph")
    print(f"langchain version {core_version}")
    print(f"langraph version {lg_version}")
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    response = llm.invoke("I am not done yet, how to say it in one word")
    print(f"Response from chatGroq --> '{response.content}'")

if __name__ == "__main__":
    main()