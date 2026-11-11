from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ChatMessage, ToolMessage

load_dotenv()

# chatprompttemplate
# prompt = ChatPromptTemplate.from_template("Tell me a {adjective} joke abput {topic}")

# # format and inspect 
# messages = prompt.format_messages(adjective="funny", topic ="chickens")

#1, multi-message template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
        ("human", "translate the following text : {text}")
    ]
)
messages = prompt.format_messages(
    input_language = "English", 
    output_language = "kannada", 
    text="I love programming."
)

#2.fewshot prompt template
# messages = [
#     HumanMessage(content="translate the following text {text}"),
#     AIMessage(content="Hi there!, How can i assist you today?"),
#     SystemMessage(content = "You are a helpful assistant that translates {input_language} to {output_language}."),
#     ToolMessage(content="I can help you with the following tasks: {tasks}."),
#     ChatMessage(content="I can help you with the following tasks: {tasks}"),
# ]

examples = [
    {"input":"sad", "output":"happy"},
    {"input":"tall", "output":"short"},
    {"input":"inside", "output":"outside"}
]

example_prompt = ChatPromptTemplate.from_messages(
    [("human" ,"{input}"),
    ("ai", "{output}")]
)

fewshot_prompt = FewShotChatMessagePromptTemplate(
    examples = examples,
    example_prompt = example_prompt
)

final_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Give the opposite of each word"),
        fewshot_prompt,
        ("human", "{input}")
    ]
)

model = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq",
    temperature=0,
    reasoning_effort="low",
    max_tokens=1024,
)
messages = model.invoke(final_prompt.format_messages(input="black"))
print(f"Content: {messages.content}")