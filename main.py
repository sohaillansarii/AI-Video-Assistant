from dotenv import load_dotenv
load_dotenv()
import time
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize,generate_title
from core.extractor import extract_action_items,extract_key_decisions,extract_questions
from core.rag_engine import build_rag_chain,ask_question

import time

def run_pipeline(source:str, language :str = "english") -> dict:
    print("Starting AI Video Assistant")
    chunks = process_input(source)
    transcript = transcribe_all(chunks, language)
    print(f"raw transcript (first 300 characters): {transcript[:300]}\n")

    print("→ Generating title...")
    title = generate_title(transcript)
    time.sleep(3) 

    print("→ Generating summary...")
    summary = summarize(transcript)
    time.sleep(3)

    print("→ Extracting action items...")
    action_item = extract_action_items(transcript)
    time.sleep(3)

    print("→ Extracting key decisions...")
    decisions = extract_key_decisions(transcript)
    time.sleep(3)

    print("→ Extracting open questions...")
    questions = extract_questions(transcript)
    time.sleep(3)

    print("→ Building RAG chain...")
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }

if __name__ == "__main__" :

        source = input("Enter Youtube URL or Local File path:").strip()
        language = input("Language (english / hinglish): ").strip()  or "english"
        result = run_pipeline(source,language)

        print("\n" + "=" * 60)
        print(f"📌 Title: {result['title']}")
        print(f"\n📋 Summary:\n{result['summary']}")
        print(f"\n✅ Action Items:\n{result['action_items']}")
        print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
        print(f"\n❓ Open Questions:\n{result['open_questions']}")
        print("=" * 60)



        print("\n Chat with your meeting (type 'exit' to quit) \n")
        rag_chain = result['rag_chain']
        while True:
            question= input("You:").strip()
            if question.lower() in ["exit","quit","q"]:
                print("Program Executed")
                break
            if not question:
                continue
            answer = ask_question(rag_chain,question)
            print(f"\n Assistant: {answer}\n")