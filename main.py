import uuid
from src.agent import call_pa
from src.vectorstore import get_vectorstore

thread_id = str(uuid.uuid4())
get_vectorstore()
print("""<----- Mr.HIT is Ready! ----->""")

def main():
    while True:
        user_input = input("User: ")
        if user_input.lower() in ['/bye', '/exit']:
            print("AI: Bye..👋\n")
            break
        if not user_input.strip():
            continue 
        print(f"AI: {call_pa(prompt=user_input, thread_id=thread_id)}\n")


if __name__ == "__main__":
    main()