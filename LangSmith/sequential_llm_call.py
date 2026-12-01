from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()


os.environ["LANGCHAIN_PROJECT"] = 'sequential llm app'

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(

    template = 'Generate a 5 pointer summary on the following text \n {text}',
    input_variables=['text']
    
    )

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

parser= StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser 

config = {
    'tags' : ['llm_apps' , 'sequential_flow'],
    'meda_data' :['groq_api']
}

result = chain.invoke({'topic' : 'How will AI can effects the jobs in 2027 will increase the jobs or decreses them'},config=config)


print(result)



