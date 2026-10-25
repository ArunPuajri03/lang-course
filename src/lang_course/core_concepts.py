from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

load_dotenv()

def demo_basic_chain():
    """Demonstrates a basic chain using LCEL and Runables."""
    
    # Component 1 -> Define the prompt template using LCEL
    prompt = ChatPromptTemplate.from_template(
        "You are helpfull assistant. Answer in one sentence : {question}")
    model = ChatGroq(model= "openai/gpt-oss-120b", temperature = 0.7)
    parser = StrOutputParser()

    # Compose with pipe operator
    chain = prompt | model | parser

    #Execute chain with an input
    result = chain.invoke({"question": "What is LangChain?"})
    print(f"Response : {result}")

    return chain

def demo_batch_execution():
    """Demonstrate batch execution for multiple inputs"""
    prompt = ChatPromptTemplate.from_template(
        "Translate to japaneese:  {text}")
    model = ChatGroq(model ="openai/gpt-oss-120b", temperature=0.7)
    parser = StrOutputParser()

    chain = prompt | model | parser

    # Batch - run with multiple inputs 
    inputs = [{"text": "Hello. How are you..?"}, {"text": "What is you name..?"}, {"text":"Thankyou!"}]
    results = chain.batch(inputs)

    for text in zip(inputs, results):
        print(f"Input : {text[0]['text']} => Output : {text[1]}")

def demo_streaming():
    """Demonstrate real time streaming for real-time output."""
    promt = ChatPromptTemplate.from_template("Write a hiku about : {topic}")
    model = ChatGroq(model= "openai/gpt-oss-120b", temperature = 0.7)
    parser = StrOutputParser()

    chain = promt | model | parser

    #Streaming - run with streaming enabled
    print("Streaming output : ")
    for chunk in chain.stream({"topic": "nature"}):
        print(chunk, end ="", flush= True)
    print() # new line after streaming

def demo_schema_inspection():
    """Demonstrates input/output schema inspection"""
    prompt = ChatPromptTemplate.from_template("Summarize the following text : {text}")
    model = ChatGroq(model="openai/gpt-oss-120b", temperature = 0.7)
    parser = StrOutputParser()

    chain = prompt | model | parser

    #Inspect input and output schema
    input_schema = chain.input_schema.model_json_schema()
    output_schema = chain.output_schema.model_json_schema()

    print(f"Input Schema : {input_schema}")
    print(f"Output schema : {output_schema}")

#Execrcise - 1 : Build your first chain
def exercise_first_chain(product : str, audience : str):
    """
    Excercise : Create a chain that 
    1. Takes a product name and Traget audience
    2. Generates a marketing Tagline
    3. Returns just the tagline a string

    Test with : Product = "AI Course", audience= "developers"
    """

    prompt = ChatPromptTemplate.from_template(f"""You are an expert marketing copywriter.

    Generate exactly ONE catchy marketing tagline for the given product
    and target audience.

    Product: {product}
    Target audience: {audience}

    Return ONLY the tagline as a plain string.
    Do not include explanations, alternatives, headings, or Markdown.""")

    model = ChatGroq(model = "openai/gpt-oss-120b", temperature = 0.7)
    parser = StrOutputParser()

    chain = prompt | model | parser

    response = chain.invoke({"product":"AI Course","audience":"developers"})
    print(response)
    return response

#model initialization - best way(universal way)
def new_way():
    #The universal way to initialize a model
    model = init_chat_model("openai/gpt-oss-120b", temperature= 0.7, max_tokens=1500)   

# Excercise : Multi-model setup
def exercise_multi_model(question : str, model_names : list[str]) -> dict[str, str]:
    """
    Excercise : Create a function that :
    1. Takes a question and list a model names 
    2. Gets responses from all models 
    3. Returns a dict of {model_name: response}

    Test with : question = "What is AI?", models = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b" ] 
    """
    responses={}
    for modelname in model_names:
        model = init_chat_model(
            model = modelname,
            model_provider="groq",
            temperature = 0.7,
            streaming = False
        )
        response = model.invoke(question)
        responses[modelname] = response.content

    return responses


if __name__ == "__main__":
    #demo_batch_execution()
    #demo_streaming()
    #demo_schema_inspection()
    # exercise_first_chain("chewingum", "sportsmans") 
    result = exercise_multi_model("what is AI?", ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"])
    for model_name, answer in result.items():
        print(f"\n{'=' * 50}")
        print(f"Model: {model_name}")
        print('=' * 50)
        print(answer)