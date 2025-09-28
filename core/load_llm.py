# from openai import OpenAI
#
# # Connect to LM Studio local server
# client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="")
#
# messages = [
#     {"role": "system", "content": ""}
# ]
# # Example chat request
# response = client.chat.completions.create(
#     model="gemma-3-4b-it",  # replace with your model name
#     messages=[
#         {"role": "system", "content": "You are a helpful assistant."},
#         {"role": "user", "content": "Explain what LM Studio is."}
#     ]
# )
#
# print(response.choices[0].message.content)

from langchain_openai import ChatOpenAI


def load_llm():
    model = ChatOpenAI(
        model="openai/gpt-oss-20b",
        base_url="http://127.0.0.1:1234/v1",  # some servers expect /v1
        temperature=0,
        api_key="not-needed",  # placeholder
    )
    return model


