from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parser import StructuredOutputParser , ResponseSchema 
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)
model = ChatHuggingFcae(llm=llm)
schema = [ 
     ResponseSchema(name='fact_1', description='Fact 1 about the topic'),
    ResponseSchema(name='fact_2', description='Fact 2 about the topic'),
    ResponseSchema(name='fact_3', description='Fact 3 about the topic'),
]
parser = StructuredOutputParser.from_response_schemas(schema)
template = PromptTemplate(
    template = 'Give me 3 facts about {topic} \n {format_instructions}',
    input_variables = ['topic'],
    partial_variables = {'format_instructions':parser.get_format_instructions()}

)
chain = template | model | parser
result = chain.invoke({'topic':'Space Exploration'})
print(result)