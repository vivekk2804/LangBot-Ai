import { ChatOllama } from "@langchain/ollama";
import express from "express";
import cors from "cors";
import fs from "fs";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import {
  GoogleGenerativeAIEmbeddings,
  ChatGoogleGenerativeAI,
} from "@langchain/google-genai";
import { ChatGroq } from "@langchain/groq";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import "dotenv/config";

import { TavilySearchResults } from "@langchain/community/tools/tavily_search";
import { createRetrieverTool } from "langchain/tools/retriever";
import { createToolCallingAgent, AgentExecutor } from "langchain/agents";
import {
  ChatPromptTemplate,
  MessagesPlaceholder,
} from "@langchain/core/prompts";
import {
  HumanMessage,
  AIMessage,
  SystemMessage,
} from "@langchain/core/messages";
import { DynamicTool } from "@langchain/core/tools";

const app = express();
app.use(cors());
app.use(express.json());

let vectorStore;

const HISTORY_FILE = "data/history.json";
let chatHistory = [];

if (fs.existsSync(HISTORY_FILE)) {
  try {
    chatHistory = JSON.parse(fs.readFileSync(HISTORY_FILE, "utf-8"));
  } catch (e) {
    chatHistory = [];
  }
}

// 🚀 Naya Local Dimaag - Fast & Strict Tool Calling
const llm = new ChatOllama({
  model: "llama3.1",
  temperature: 0.1,
  maxRetries: 1, // Retries kam kar diye taaki fass na jaye
});

const VECTOR_STORE_FILE = "data/vector_store.json";

async function initializeRAG() {
  console.log("⏳ Checking Database...");
  const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-2",
  });

  if (fs.existsSync(VECTOR_STORE_FILE)) {
    console.log("🔄 Existing Database mil gaya! Loading from JSON...");
    const savedData = JSON.parse(fs.readFileSync(VECTOR_STORE_FILE, "utf-8"));

    vectorStore = new MemoryVectorStore(embeddings);
    vectorStore.memoryVectors = savedData;
    console.log("✅ RAG Database Loaded in milliseconds!");
  } else {
    console.log("⚙️ Naya Database ban raha hai. Isme thoda time lagega...");
    if (fs.existsSync("data/shop_info.txt")) {
      const text = fs.readFileSync("data/Push_notification.txt", "utf-8");
      const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 300,
        chunkOverlap: 50,
      });
      const docs = await splitter.createDocuments([text]);

      vectorStore = await MemoryVectorStore.fromDocuments(docs, embeddings);
      fs.writeFileSync(
        VECTOR_STORE_FILE,
        JSON.stringify(vectorStore.memoryVectors, null, 2),
      );
      console.log("✅ New RAG Database Created and Permanently Saved to JSON!");
    } else {
      console.log("⚠️ Shop data nahi mila!");
    }
  }
}

// ❌ summarizeMemory function hata diya speed ke liye!

app.get("/api/history", (req, res) => {
  try {
    if (fs.existsSync(HISTORY_FILE)) {
      const rawData = fs.readFileSync(HISTORY_FILE, "utf-8");

      if (!rawData.trim()) {
        return res.json({ success: true, history: [] });
      }

      const historyData = JSON.parse(rawData);
      res.json({ success: true, history: historyData });
    } else {
      res.json({ success: true, history: [] });
    }
  } catch (error) {
    console.error("❌ History load karne mein error:", error);
    res.status(500).json({ error: "Failed to load history" });
  }
});

app.post("/api/chat", async (req, res) => {
  try {
    const userQuestion = req.body.question;
    if (!userQuestion)
      return res.status(400).json({ error: "Please provide a question" });

    console.log(`\n🗣️ Sawal: "${userQuestion}"`);
    console.log("⏳ Agent Soch Raha Hai...");

    // 1. Existing Tools
    const tools = [new TavilySearchResults({ maxResults: 2 })];

    if (vectorStore) {
      tools.push(
        createRetrieverTool(vectorStore.asRetriever(), {
          name: "shop_database",
          description:
            "Use this tool to find information about Vivek Supermarket, local shop items, or any shop details.",
        }),
      );
    }

    // 2. Order Tool
    const placeOrderTool = new DynamicTool({
      name: "place_order",
      description:
        "STRICT RULE: Use this tool ONLY when the user explicitly asks to book, buy, or place an order. NEVER use this tool if the user is asking a general question, talking about people, or making small talk. Pass the items and quantities as a string.",
      func: async (orderDetails) => {
        console.log(`📝 Order Note Kiya Ja Raha Hai: ${orderDetails}`);
        const ORDER_FILE = "data/orders.json";
        let orders = [];

        if (fs.existsSync(ORDER_FILE)) {
          orders = JSON.parse(fs.readFileSync(ORDER_FILE, "utf-8"));
        }

        orders.push({
          id: Date.now().toString(),
          details: orderDetails,
          date: new Date().toISOString(),
        });

        fs.writeFileSync(ORDER_FILE, JSON.stringify(orders, null, 2));

        return "Order successfully saved to database. Confirm it politely with the user.";
      },
    });

    tools.push(placeOrderTool);

    // 3. ✨ NAYA TOOL: Photographic Memory
    const memorySearchTool = new DynamicTool({
      name: "search_old_memory",
      description:
        "STRICT RULE: Use this tool ONLY if the user asks about a past conversation, old order, or something you don't remember in your immediate context. Pass a single keyword (like 'order', 'biscuit', or a name) to search.",
      func: async (keyword) => {
        console.log(
          `🔍 Agent Purani Yaadasht mein '${keyword}' dhoondh raha hai...`,
        );
        let history = [];
        if (fs.existsSync(HISTORY_FILE)) {
          history = JSON.parse(fs.readFileSync(HISTORY_FILE, "utf-8"));
        }

        // Keyword ke hisaab se purane messages filter karna
        const results = history.filter((chat) =>
          chat.message.toLowerCase().includes(keyword.toLowerCase()),
        );

        if (results.length > 0) {
          // Sirf aakhri 3 matches bhejo taaki token limit cross na ho
          return JSON.stringify(results.slice(-3));
        }
        return "Sorry, koi aisi purani baat record mein nahi mili.";
      },
    });

    tools.push(memorySearchTool);

    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        `You are a highly capable AI Agent for Vivek Supermarket. Keep your answers concise and human-like. 
        Rules for Tools:
        1. Use 'shop_database' ONLY for checking shop information.
        2. Use 'tavily_search_results_json' ONLY for real-time news, weather, or facts.
        3. Use 'place_order' ONLY for placing orders. 
        4. CRITICAL: If the user asks about their name, preferences, or recent conversation, DO NOT use any tools. Rely EXCLUSIVELY on your 'chat_history'.
        5. IMPORTANT ANTI-CRASH RULE: ALWAYS write a short text thought or response BEFORE invoking any tool. NEVER return an empty text response when calling a tool.
        6. BE EXTREMELY CONCISE. Give answers in 1 or 2 lines maximum. Do not explain unnecessary details. If giving an order confirmation, just say 'Order Confirmed'.
        7. Use 'search_old_memory' ONLY to recall past chats if you don't find them in your current short-term memory.`,
      ],
      new MessagesPlaceholder("chat_history"),
      ["human", "{input}"],
      new MessagesPlaceholder("agent_scratchpad"),
    ]);

    const agent = createToolCallingAgent({ llm, tools, prompt });

    const agentExecutor = new AgentExecutor({
      agent,
      tools,
      maxIterations: 3,
      returnIntermediateSteps: false,
    });

    // ⚡ SPEED FIX: Agent ko sirf aakhri 6 baatein hi do taaki wo fast soche
    const recentChats = chatHistory.slice(-6);

    const formattedHistory = recentChats
      .filter((chat) => chat && chat.message && chat.role)
      .map((chat) => {
        if (chat.role === "User") return new HumanMessage(chat.message);
        if (chat.role === "AI" || chat.role === "System")
          return new AIMessage(chat.message);
        return new HumanMessage(chat.message);
      });

    const response = await agentExecutor.invoke({
      input: userQuestion,
      chat_history: formattedHistory,
    });

    console.log("✅ Agent Ne Faisla Liya!");

    // ✅ DATABASE FIX: Saari baatein JSON DB mein hamesha ke liye save karo, kuch delete mat karo
    chatHistory.push({ role: "User", message: userQuestion });
    chatHistory.push({ role: "AI", message: response.output });

    // Pura lamba array hamesha save hoga!
    fs.writeFileSync(HISTORY_FILE, JSON.stringify(chatHistory, null, 2));

    res.json({ success: true, answer: response.output });
  } catch (error) {
    console.error("❌ Server Error:", error);
    res.status(500).json({ error: "Internal Server Error" });
  }
});

const PORT = 3000;
app.listen(PORT, "0.0.0.0", async () => {
  await initializeRAG();
  console.log(`🚀 Server running on http://0.0.0.0:${PORT}`);
});
