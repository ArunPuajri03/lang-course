"""
Prompt Teamplates and Messages in Langchain V1
"""
from tkinter import Variable
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage, ChatMessage
from langchain_groq import ChatGroq

#importing the dotenv file
from dotenv import load_dotenv

from lang_course.prompt_messages import final_prompt

#loading the data from the env file
load_dotenv()

def demo_basic_templates():
    """Basic ChatPrompt Template usage."""

    #simple template
    simple = ChatPromptTemplate.from_template("Translate '{text}' to {language}")

    messages = simple.format_messages(text= "Hello, world!", language="Kanada")
    print("Simple Template:")
    print(f"{messages}")

    #multi-message template
    multi = ChatPromptTemplate.from_messages(
        [
            ("system", "you are a translator be consie."),
            ("human", "translate '{text}' to {language}")
        ]
    )

    messages = multi.format_messages(
        text="good morning", language="Japanese"
    )
    print("\n Multi-message template")
    for msg in messages:
        print(f" {type(msg).__name__}:{msg.content}")

def demo_message_types():
    """working with differnet message types"""

    model = ChatGroq(model="openai/gpt-oss-120b", temperature = 0)

    #build conversation manually
    messages =[
        SystemMessage(content = "You are a math tutuor. Be brief"),
        HumanMessage(content = "What is 5*5"),
        AIMessage(content="25"),
        HumanMessage(content="And if i add 10")
    ]

    response = model.invoke(messages)
    print(f'conversation result: {response.content}')

def demo_messages_placeholder():
    """Use MessagesPlaceholder for dynamic conversation history"""

    prompt= ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful asistant"),
            MessagesPlaceholder(variable_name ="history"),
            ("human", "{question}"),
        ]
    )

    #simulate conversation history
    history = [
        HumanMessage(content="My name is paulo"),
        AIMessage(content="Nice to meet you paulo")
        ]

    messages = prompt.format_messages(history=history, question ="What is my name?")

    print("with history placeholder:")
    for msg in messages:
        print(f"{type(msg).__name__}:{msg.content[:50]}...")


    #Execute
    model = ChatGroq(model="openai/gpt-oss-120b", temperature= 0)
    chain = prompt | model
    response = model.invoke(messages)
    print(f"\n Responses : {response.content}")

def demo_few_shot():
    """Few-shot prompting ith exmaple"""

    #define examples
    examples = [
        {"word": "happy", "opposite": "sad"},
        {"word": "fast", "opposite":"slow"},
        {"word": "big", "opposite": "small"},
    ]

    #template for each example
    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "What is the opposite word of '{word}'?"),
            ("ai", "The opposite of '{word}' is '{opposite}'.")
        ]
    )

    #few-shot wrapper
    few_shot = FewShotChatMessagePromptTemplate(
        example_prompt = example_prompt,
        examples = examples
    )

    #final prompt
    final_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You give the opposite of words. follow the examples."),
            few_shot,
            ("human", "what is the opposite of '{word}'?")
        ]
    ) 

    #Test
    model = ChatGroq(model="openai/gpt-oss-120b", temperature= 0)
    chain = final_prompt | model

    response = chain.invoke({"word":"bright"})
    print(f"Fewshot results : {response.content}")

def demo_prompt_composition():
    """Compose prompts from reusable parts."""

    #reusable sysytem promt
    persona = ChatPromptTemplate.from_messages(
        [
        ("system", "You are a {role}, your tone is {tone}.")
        ])

    #Reusable task prompt
    task = ChatPromptTemplate.from_messages([("human", '{task}')])

    #combine
    full_prompt = persona + task

    #Test different combinations
    model = ChatGroq(model="openai/gpt-oss-120b", temperature = 0)
    chain = full_prompt | model

    #As a pirate
    response = chain.invoke(
        {
            "role": "pirate captain",
            "tone": "adventurous",
            "task" : "Tellme about your ship"
        }
    )
    print(f"Pirate: {response.content[:500]}....")

    #As a scientist
    response = chain.invoke(
        {
            "role": "scientist",
            "tone": "precise and academic",
            "task": "Explain photosynthesis",
        }
    )
    print(f"\nScientist : {response.content[:500]}...")


if __name__=="__main__":
    print("=" * 50)
    print("Demo 1 :Basic Templates")
    print("="* 50)
    demo_basic_templates()

    print("\n" + "=" *50)
    print("Demo 2: Mesage Types")
    print("=" * 50)
    demo_message_types()

    print("\n" + "="* 50)
    print("Demo 3: MessagesPlaceholder")
    print("=" * 50)
    demo_messages_placeholder()

    print("\n" + "=" * 50)
    print("Demo 4: Demo few shot")
    print("=" * 50)
    demo_few_shot()

    print("\n" + "=" * 50)
    print("Demo 5 : Demo prompt composition")
    print("=" * 50)
    demo_prompt_composition()