import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq 
from langchain_core.output_parsers import StrOutputParser                 
from tools import web_search,scrape_url
from langchain.agents import create_agent
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain             
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
import streamlit as st

load_dotenv()

groq_api_key = os.environ.get("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")
llm=ChatGroq(groq_api_key=groq_api_key,model="llama-3.1-8b-instant")


# 1st Agent: Purely responsible for searching and gathering lists of resources
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search],  
        system_prompt=(
            "You are a web search assistant. Your sole job is to discover the best "
            "and most relevant raw URLs regarding the user's topic using your web_search tool. "
            "CRITICAL: Output ONLY the raw URLs found as a plain list, one per line. Do not write any conversational text or introductions."
        )
    )

# 2nd Agent: Purely responsible for reading target web links deeply
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],  
        system_prompt=(
            "You are a web scraper assistant. You will be provided a plain list of URLs. "
            "Your sole job is to read each URL line-by-line and immediately execute the scrape_url tool on it. "
            "Extract the raw text from every single link and pass all gathered text forward."
        )
    )
#now agents will give the scraped content and from that content we store in vectorstore and generate the final report
def run_research_pipeline(user_topic: str)->str:
    # 1. Initialize the agents
    search_agent = build_search_agent()
    reader_agent = build_reader_agent()
    print(f" Deploying Search Agent for: '{user_topic}'...")

    search_result = search_agent.invoke({
        "messages": [{"role": "user", "content": f"Find 3 distinct high-quality article URLs about: {user_topic}"}]
    })
    found_links = search_result["messages"][-1].content
    
    print(" Deploying Reader Agent to scrape target data...")
    # Run Agent 2 to scrape all the text from those links
    reader_result = reader_agent.invoke({
        "messages": [{"role": "user", "content": f"Scrape these links:\n{found_links}"}]
    })
    raw_scraped_data = reader_result["messages"][-1].content
    
    #chunk the text data
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs=text_splitter.create_documents(
        texts=[raw_scraped_data],metadatas=[{"source":"Agent Intelligence Web scrape"}]
    )
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_store = FAISS.from_documents(docs, embeddings)

    #prompt for extracting the final report
    writer_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert research writer. Write clear, structured, and insightful reports based ONLY on the provided context.
        
        Format your final report exactly with these sections:
        ##  Structured Report
        
        ###  Key Findings
        * [Insight 1]
        * [Insight 2]
        
        ###  Conclusion
        [Comprehensive summary]
        
        ### Sources
        [List URLs found in context]
        
        <context>
        {context}
        </context>"""),
        ("human", "Generate the finalized report for: {input}")
    ])
    document_chain = create_stuff_documents_chain(llm, writer_prompt)
    retriever=vector_store.as_retriever()
    retriever_chain=create_retrieval_chain(retriever,document_chain)

    print(" Generating final report text...")
    chain_output = retriever_chain.invoke({"input": user_topic})
    report_string = chain_output["answer"]
    return report_string

#this function check the  final report generated and give review
#WE DONT HAVE TO do the embedding or making in a chunk document and store in vectorestore becasue report is going to be a small document
def run_critic_review(report_text:str)->str:
    """Takes a raw report string, passes it through the critic, and returns a clean text evaluation."""
    print(" Deploying Research Critic to evaluate report quality...")
    
    #critic prompt
    critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.
    Report:{report}

    Respond in this exact format:

    Score: X/10

    Strengths:
    - ...
    - ...

    Areas to Improve:
    - ...
    - ...

    One line verdict:
    """),
    ])
    print("🧠 Deploying Research Critic to evaluate report quality...")
    critic_chain = critic_prompt | llm | StrOutputParser()
    critic_evaluation = critic_chain.invoke({"report": report_text})
    return critic_evaluation
    