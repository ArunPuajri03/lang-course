
"""
Production-ready question-answering bot with structured output.
"""

import os
import logging
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langsmith import traceable


# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Load environment variables
load_dotenv()


# LangSmith configuration
if os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ.setdefault(
        "LANGSMITH_PROJECT",
        "Smart Q&A Bot Project"
    )
    logger.info(
        "LangSmith configured: %s",
        os.getenv("LANGSMITH_PROJECT")
    )


# Structured output
class QAResponse(BaseModel):

    answer: str = Field(
        description="The answer to the user's question."
    )

    confidence: Literal["High", "Medium", "Low"] = Field(
        description="Confidence level of the answer."
    )

    reasoning: str = Field(
        description="A brief explanation supporting the answer."
    )

    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="Relevant follow-up questions."
    )

    sources_needed: bool = Field(
        default=False,
        description="Whether external sources are needed."
    )

    follow_up_questions: List[str] = Field(
        description="Relevant follow-up questions."
    )

    sources_needed: bool = Field(
        description="Whether external sources are needed."
    )


# Bot implementation
class SmartQABot:

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b",
        temperature: float = 0.3
    ):

        self.model = ChatGroq(
            model_name=model_name,
            temperature=temperature
        ).with_structured_output(QAResponse, method="json_schema", strict=True)

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are a knowledgeable Q&A assistant.

                    Guidelines:
                    - Answer accurately and concisely.
                    - Be honest about uncertainty.
                    - Set confidence to Low when unsure.
                    - Provide a brief explanation supporting your answer.
                    - Suggest relevant follow-up questions.
                    - Indicate whether external sources would help.

                    Always return accurate and helpful information.
                    """
                ),
                ("human", "{question}")
            ]
        )

        self.chain = self.prompt | self.model

    # Ask a single question
    @traceable(name="ask_question", run_type="chain")
    def ask(self, question: str) -> QAResponse:

        try:
            response = self.chain.invoke(
                {"question": question}
            )
            return response

        except Exception:
            logger.exception("Error during bot response")

            return QAResponse(
                answer="Sorry, I couldn't process your question.",
                confidence="Low",
                reasoning="An internal processing error occurred.",
                follow_up_questions=[
                    "Could you please try again later?"
                ],
                sources_needed=True
            )

    # Ask multiple questions
    @traceable(name="ask_batch", run_type="chain")
    def ask_batch(
        self,
        questions: List[str]
    ) -> List[QAResponse]:

        inputs = [
            {"question": question}
            for question in questions
        ]

        return self.chain.batch(
            inputs,
            config={"max_concurrency": 3}
        )


# Demo usage
def demo_qa_bot():

    bot = SmartQABot()

    questions = [
        "What is the capital of France?",
        "Explain the theory of relativity.",
        "How does photosynthesis work?"
    ]

    print("=" * 50)
    print("SMART Q&A BOT DEMO")
    print("=" * 50)

    for question in questions:

        print(f"\nQuestion: {question}")
        print("-" * 40)

        response = bot.ask(question)

        print(f"Answer: {response.answer}")
        print(f"Confidence: {response.confidence}")
        print(f"Reasoning: {response.reasoning}")
        print(
            f"Follow-up questions: "
            f"{response.follow_up_questions}"
        )
        print(f"Sources needed: {response.sources_needed}")

        print("*" * 60)


if __name__ == "__main__":
    demo_qa_bot()
