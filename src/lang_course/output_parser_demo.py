from dotenv.main import _load_dotenv_disabled
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate, MessagesPlaceholder

from langchain_groq import ChatGroq
from dotenv import load_dotenv

from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

load_dotenv()

parser = StrOutputParser()

prompt = ChatPromptTemplate.from_template("Write a short poeem about {topic}")
llm = init_chat_model(model="openai/gpt-oss-120b", temperature=0)
chain = llm | prompt | parser

response = chain.invoke({"topic":"nature"})
print(type(response))

#JSON Output parser example 
from langchain_core.output_parsers import JsonOutputParser
parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_template(
    "Return a JSON object with 'name' and 'age' for: {description}"
)

chain = prompt | llm | parser

response = chain.invoke({"description": "A 25 year old developer names Alex"})

print(response)

#Pydantic Outputparser example
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Person(BaseModel):
    name : str = Field(description="The person's name")
    age : int = Field(description="The person's age")
    occupation : str = Field(desription="The person's occupation")

parser = PydanticOutputParser(pydantic_object=Person)

prompt = ChatPromptTemplate.from_template(
    "Return a JSON object with 'name', 'age', and 'occupation' for: {description}"
).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
result = chain.invoke({"description": "A 30-year-old artist named Maria"})
print(result)

#structured output
class MovieReview(BaseModel):
    title : str = Field(description="The title of the movie")
    review : str = Field(description="A brief review of the movie")
    rating : int = Field(description="The rating of the movie out of 10")

#bind the schema to the model
structured_model = llm.with_structured_output(MovieReview)

result = structured_model.invoke("Review: Inception is a mind-bending thriller. 9/10 ")
print(result)
