import fs from "fs"; //used for read/write text file, images or PDFs file from harDrive
import { MemoryVectorStore } from "langchain/vectorstores/memory"; //temporary database which runs in RAM
import {
  GoogleGenerativeAIEmbeddings, //convert hindi/English text into numbers
  ChatGoogleGenerativeAI, //AI MODEL
} from "@langchain/google-genai"; // NAYA: Gemini ko import kiya
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter"; //type of scissors which chunks data from large data
import "dotenv/config"; //take GoogleAPIKey and send to LangChain

// 1. Apne Gemini Model ko initialize karein (Temperature 0 rakha hai taaki wo strictly text par focus kare)
const llm = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash",
  temperature: 0,
});

async function testRAG() {
  console.log("⏳ 1. Document load ho raha hai...");
  const text = fs.readFileSync("data/Push_notification.txt", "utf-8"); //read data from shop_info.txt file and

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 300, //text cut after every  300 characters
    chunkOverlap: 50, //overlap 50 wcharacters from previous cut
  });
  const docs = await splitter.createDocuments([text]); //cut text and convert in into array

  console.log("🧠 2. AI Embeddings ban rahi hain...");
  const embeddings = new GoogleGenerativeAIEmbeddings({
    //embedding text into vector numbers
    model: "gemini-embedding-2",
  });

  console.log("💾 3. Vector Database ban raha hai...");
  const vectorStore = await MemoryVectorStore.fromDocuments(docs, embeddings); //chunks are save in vector database with their embedding vectors numbers

  console.log("🔍 4. Database se text dhoondha ja raha hai...");
  const userQuestion = "Kya mujhe push notification steps batauge?";
  const results = await vectorStore.similaritySearch(userQuestion, 1); //convert query into vectors numbers & cosine match (similaritySearch) query vector number and database vectors number check (1) best one paragraph
  const retrievedContext = results[0].pageContent; //save paragraph in retrievedContext

  console.log(
    "🗣️ 5. AI (Gemini) ab is text ko padh kar jawab bana raha hai...\n",
  );

  // YEH HAI RAG KA MAIN MAGIC (The Prompt)
  // Hum AI ko Context aur Sawal dono ek sath de rahe hain
  const prompt = `
  Aap ek shop ke customer support assistant hain.
  Neeche diye gaye 'Context' ko dhyan se padhein aur uske basis par user ke 'Sawal' ka jawab dein.
  Agar jawab Context mein nahi hai, toh apni taraf se guess mat karna, seedha bolna "Mujhe iski jaankari nahi hai".

  Context:
  ${retrievedContext}

  Sawal:
  ${userQuestion}

  Jawab:
  `;

  // LLM ko prompt bhej kar final answer lena
  const response = await llm.invoke(prompt);

  console.log("====================================");
  console.log("Aapka Sawal:", userQuestion);
  console.log("Bot Ka Jawab:", response.content);
  console.log("====================================");
}

testRAG();
