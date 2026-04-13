from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()

def main():
    print("🔥 Local AI with Ollama + LangChain")
    print("Type 'exit' to quit\n")

    # Prompt template
    summary_template = """
    Generate:
    1. A short summary (2-3 lines)
    2. Two interesting facts

    About the person: {information}
    """

    prompt = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # LLM (make sure model is installed in Ollama)
    llm = ChatOllama(model="llama3", temperature=0)

    # Chain
    chain = prompt | llm

    while True:
        user_input = input("Enter a person's name: ")

        if user_input.lower() == "exit":
            print("👋 Exiting... nice work bruhh!")
            break

        try:
            response = chain.invoke({"information": user_input})
            print("\n🧠 AI Response:\n")
            print(response.content)
            print("\n" + "-"*50 + "\n")

        except Exception as e:
            print("⚠️ Error:", str(e))


if __name__ == "__main__":
    main()