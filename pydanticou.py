from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# Define Pydantic model
class Person(BaseModel):
    name: str = Field(description="Name of the fictional person")
    age: int = Field(gt=18, description="Age of the person (must be > 18)")
    city: str = Field(description="City the person belongs to")

# Initialize parser
parser = PydanticOutputParser(pydantic_object=Person)

# Initialize HuggingFaceEndpoint LLM
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# Create prompt template
template = PromptTemplate(
    template=(
        "Generate the name, age and city of a fictional {place} person.\n"
        "{format_instructions}"
    ),
    input_variables=["place"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

# Build chain
chain = template | model | parser

# Call chain
final_result = chain.invoke({"place": "Sri Lankan"})

print(final_result)
