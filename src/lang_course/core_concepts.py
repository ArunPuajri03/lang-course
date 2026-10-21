from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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

if __name__ == "__main__":
    #demo_batch_execution()
    #demo_streaming()
    #demo_schema_inspection()
    exercise_first_chain("chewingum", "sportsmans")
    