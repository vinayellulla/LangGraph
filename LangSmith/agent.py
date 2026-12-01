from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = 'React_agent'


search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city:str) -> str:

    """This function fetches the current weather data for a given city"""
    url = f'https://api.weatherstack.com/current?access_key=856b167e936acdcfc10f7d4129c06e66&query={city}'

    response = requests.get(url)

    return response.json()


llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


# Step 2: Pull the ReAct prompt from LangChain Hub
prompt = hub.pull("hwchase17/react")  # pulls the standard ReAct agent prompt

agent = create_react_agent(
    llm=llm,
    tools=[search_tool,get_weather_data],
    prompt=prompt
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True,
    max_iterations=5
)

response = agent_executor.invoke({"input": "What is the current temp in Bengalore"})
print(response)

print(response['output'])