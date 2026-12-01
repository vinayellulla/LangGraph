from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os


load_dotenv()

#simple one line prompt
prompt = PromptTemplate.from_template("{question}")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


parser = StrOutputParser()


chain = prompt | model | parser

result = chain.invoke({"question":"There is two girsl I like one is Yogi and One is Vinnu, Whom should I marry, just choose one, Don't say I can't reflect"})
print(result)
