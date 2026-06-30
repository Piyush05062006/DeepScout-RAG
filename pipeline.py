# pipeline.py
from agents import run_research_pipeline, run_critic_review

def main():
    print("==================================================")
    print(" Welcome to the Multi-Agent Deep Research Team!")
    print("==================================================")
    
    user_topic = input("\nEnter your research topic: ").strip()
    
    if not user_topic:
        print(" Error: Topic cannot be empty.")
        return
    print(f"\n Step 1: Starting research on '{user_topic}'...")
    generated_report = run_research_pipeline(user_topic)
    
    print("\n ================== RESEARCH REPORT ==================")
    print(generated_report)
    print("========================================================\n")

    print(" Step 2: Passing the report to the Independent Critic...")
    evaluation_review = run_critic_review(generated_report)
    
    print("\n =================== CRITIC REVIEW ===================")
    print(evaluation_review)
    print("========================================================")
if __name__ == "__main__":
    main()