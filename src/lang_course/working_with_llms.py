from dotenv import load_dotenv
import os
from langchain_core.callbacks import streaming_stdout
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

def demo_init_chat_model():
    chat_model = init_chat_model(
        model = "openai/gpt-oss-120b", 
        model_provider="groq", 
        temperature= 0.7,
        streaming = True,
        max_retries = 3
        )

    response = chat_model.invoke("What is the capital of karnataka.? Answer in one word")
    print(f"capital of karnataka is :{response.content}")

    return chat_model

def demo_model_comparison():
    prompt = "Explain recursion i one sentence"

    models = {
        "gpt-oss-120b" : init_chat_model(
            model = "openai/gpt-oss-120b", 
            model_provider="groq",
            temperature = 0.7,
            streaming = False,
        ),
        "qwen" : init_chat_model(
            model = "qwen/qwen3.8-27b",
            model_provider="groq",
            temperature = 0.7,
            streaming = False
        )
    }

    # add antropic if available
    if os.getenv("ANTHROPIC_API_KEY"):
        models["claude-sonnet-4-5-20250929"] = init_chat_model(
            model = "clude-sonnet-4-5-20250929",
            model_provider="groq",
            temperature = 0.7,
            streaming = False
        )

    print(f"prompt : {prompt}\n")

    for modelname, model in models.items():
        response = model.invoke(prompt)
        print(f"Response from {modelname} : {response.content}\n")

def demo_messages():
    model = ChatGroq(model= "qwen/qwen3.8-27b", temperature = 0.7)
    #Using message object (more control over roles)
    messages = [
        SystemMessage(content = "You are a weather wizard. Always answer like weather wizard."),
        HumanMessage(content = "What is the weather today in heyderabad.?")
    ]
    # print("Using messages object:")
    # print(f"Messages :{messages[0] }| {messages[1]}")

    response = model.invoke(messages)
    print(f"Response from pirate: {response.content}")  
    print("Continuing the conversation...")
    print(messages)

    #Multi-turn conversation using message objects
    messages.append(response) #add model's response to the conversation  
    messages.append(HumanMessage(content="what about tomorrow"))
    response = model.invoke(messages)
    print(f"Response from pirate : {response.content}")

if __name__ == "__main__":
    # demo_init_chat_model()
    # demo_model_comparison()
    demo_messages()