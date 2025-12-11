from langchain_huggingface import ChatHuggingFace , HuggingFaceEndPoint
from dotenv import load_dotenv
from langchain_core.prompots import PromotTemplates 
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()
llm = HuggingFaceEndPoint(
        repo_id="google/gemma-2-2b-it",
        task="text-generation"
)
model  = ChatHuggingface(llm=llm)
parser = JsonOutputParser()

template = PromotTemplate(
    template = 'Give me 5 a five fats about {topic} \n {format_instructions}',
    input_variables=['topic'],
    partial_variables={'format_instructions':parser.get_format_instructions()}

)
chain = template | model | parser
result = chain.invoke({'topic':'Space Exploration'})
print(result)
